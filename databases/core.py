import asyncio
import contextlib
import functools
import logging
import typing
import weakref
from contextvars import ContextVar
from types import TracebackType
from urllib.parse import SplitResult, parse_qsl, unquote, urlsplit

from sqlalchemy import text
from sqlalchemy.sql import ClauseElement

from databases.importer import import_from_string
from databases.interfaces import DatabaseBackend, Record, TransactionBackend

try:  # pragma: no cover
    import click

    # Extra log info for optional coloured terminal outputs.
    LOG_EXTRA = {
        "color_message": "Query: " + click.style("%s", bold=True) + " Args: %s"
    }
    CONNECT_EXTRA = {
        "color_message": "Connected to database " + click.style("%s", bold=True)
    }
    DISCONNECT_EXTRA = {
        "color_message": "Disconnected from database " + click.style("%s", bold=True)
    }
except ImportError:  # pragma: no cover
    LOG_EXTRA = {}
    CONNECT_EXTRA = {}
    DISCONNECT_EXTRA = {}


logger = logging.getLogger("databases")


_ACTIVE_TRANSACTIONS: ContextVar[
    typing.Optional["weakref.WeakKeyDictionary['Transaction', 'TransactionBackend']"]
] = ContextVar("databases:active_transactions", default=None)

# Per-context lifecycle state, kept in a separate map so the public shape of
# `_ACTIVE_TRANSACTIONS` (Transaction -> backend transaction) is unchanged. A
# single `Transaction` can be shared by concurrent tasks, hence the per-context
# (rather than per-instance) storage.
_TRANSACTION_STATES: ContextVar[
    typing.Optional["weakref.WeakKeyDictionary['Transaction', str]"]
] = ContextVar("databases:transaction_states", default=None)


class Database:
    SUPPORTED_BACKENDS = {
        "postgresql": "databases.backends.postgres:PostgresBackend",
        "postgresql+aiopg": "databases.backends.aiopg:AiopgBackend",
        "postgres": "databases.backends.postgres:PostgresBackend",
        "mysql": "databases.backends.mysql:MySQLBackend",
        "mysql+asyncmy": "databases.backends.asyncmy:AsyncMyBackend",
        "sqlite": "databases.backends.sqlite:SQLiteBackend",
    }

    _connection_map: "weakref.WeakKeyDictionary[asyncio.Task, 'Connection']"

    def __init__(
        self,
        url: typing.Union[str, "DatabaseURL"],
        *,
        force_rollback: bool = False,
        **options: typing.Any,
    ):
        self.url = DatabaseURL(url)
        self.options = options
        self.is_connected = False
        self._connection_map = weakref.WeakKeyDictionary()

        self._force_rollback = force_rollback

        backend_str = self._get_backend()
        backend_cls = import_from_string(backend_str)
        assert issubclass(backend_cls, DatabaseBackend)
        self._backend = backend_cls(self.url, **self.options)

        # When `force_rollback=True` is used, we use a single global
        # connection, within a transaction that always rolls back.
        self._global_connection: typing.Optional[Connection] = None
        self._global_transaction: typing.Optional[Transaction] = None

    @property
    def _current_task(self) -> asyncio.Task:
        task = asyncio.current_task()
        if not task:
            raise RuntimeError("No currently active asyncio.Task found")
        return task

    @property
    def _connection(self) -> typing.Optional["Connection"]:
        return self._connection_map.get(self._current_task)

    @_connection.setter
    def _connection(
        self, connection: typing.Optional["Connection"]
    ) -> typing.Optional["Connection"]:
        task = self._current_task

        if connection is None:
            self._connection_map.pop(task, None)
        else:
            self._connection_map[task] = connection

        return self._connection

    async def connect(self) -> None:
        """
        Establish the connection pool.
        """
        if self.is_connected:
            logger.debug("Already connected, skipping connection")
            return None

        await self._backend.connect()
        logger.info(
            "Connected to database %s", self.url.obscure_password, extra=CONNECT_EXTRA
        )
        self.is_connected = True

        if self._force_rollback:
            assert self._global_connection is None
            assert self._global_transaction is None

            self._global_connection = Connection(self, self._backend)
            self._global_transaction = self._global_connection.transaction(
                force_rollback=True
            )

            await self._global_transaction.__aenter__()

    async def disconnect(self) -> None:
        """
        Close all connections in the connection pool.
        """
        if not self.is_connected:
            logger.debug("Already disconnected, skipping disconnection")
            return None

        if self._force_rollback:
            assert self._global_connection is not None
            assert self._global_transaction is not None

            await self._global_transaction.__aexit__()

            self._global_transaction = None
            self._global_connection = None
        else:
            self._connection = None

        await self._backend.disconnect()
        logger.info(
            "Disconnected from database %s",
            self.url.obscure_password,
            extra=DISCONNECT_EXTRA,
        )
        self.is_connected = False

    async def __aenter__(self) -> "Database":
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: typing.Optional[typing.Type[BaseException]] = None,
        exc_value: typing.Optional[BaseException] = None,
        traceback: typing.Optional[TracebackType] = None,
    ) -> None:
        await self.disconnect()

    async def fetch_all(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.List[Record]:
        async with self.connection() as connection:
            return await connection.fetch_all(query, values)

    async def fetch_one(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.Optional[Record]:
        async with self.connection() as connection:
            return await connection.fetch_one(query, values)

    async def fetch_val(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
        column: typing.Any = 0,
    ) -> typing.Any:
        async with self.connection() as connection:
            return await connection.fetch_val(query, values, column=column)

    async def execute(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.Any:
        async with self.connection() as connection:
            return await connection.execute(query, values)

    async def execute_many(
        self, query: typing.Union[ClauseElement, str], values: list
    ) -> None:
        async with self.connection() as connection:
            return await connection.execute_many(query, values)

    async def iterate(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.AsyncGenerator[typing.Mapping, None]:
        async with self.connection() as connection:
            async for record in connection.iterate(query, values):
                yield record

    def connection(self) -> "Connection":
        if self._global_connection is not None:
            return self._global_connection

        if not self._connection:
            self._connection = Connection(self, self._backend)

        return self._connection

    def transaction(
        self, *, force_rollback: bool = False, **kwargs: typing.Any
    ) -> "Transaction":
        return Transaction(self.connection, force_rollback=force_rollback, **kwargs)

    @contextlib.contextmanager
    def force_rollback(self) -> typing.Iterator[None]:
        initial = self._force_rollback
        self._force_rollback = True
        try:
            yield
        finally:
            self._force_rollback = initial

    def _get_backend(self) -> str:
        return self.SUPPORTED_BACKENDS.get(
            self.url.scheme, self.SUPPORTED_BACKENDS[self.url.dialect]
        )


class Connection:
    def __init__(self, database: Database, backend: DatabaseBackend) -> None:
        self._database = database
        self._backend = backend

        self._connection_lock = asyncio.Lock()
        self._connection = self._backend.connection()
        self._connection_counter = 0
        # Once a transaction cannot be settled cleanly the physical connection
        # is force-closed; this Connection wrapper is then poisoned and must
        # not acquire, release or reuse any connection again.
        self._force_closed = False

        self._transaction_lock = asyncio.Lock()
        self._transaction_stack: typing.List[Transaction] = []

        self._query_lock = asyncio.Lock()

    async def __aenter__(self) -> "Connection":
        async with self._connection_lock:
            if self._force_closed:
                raise RuntimeError(
                    "Cannot reuse a connection whose transaction was aborted"
                )
            self._connection_counter += 1
            try:
                if self._connection_counter == 1:
                    await self._connection.acquire()
            except BaseException as e:
                self._connection_counter -= 1
                raise e
        return self

    async def __aexit__(
        self,
        exc_type: typing.Optional[typing.Type[BaseException]] = None,
        exc_value: typing.Optional[BaseException] = None,
        traceback: typing.Optional[TracebackType] = None,
    ) -> None:
        async with self._connection_lock:
            # The physical connection was already discarded by force_close();
            # there is nothing left to release and the counter stays at zero.
            if self._force_closed:
                return None
            assert self._connection is not None
            self._connection_counter -= 1
            if self._connection_counter == 0:
                await self._connection.release()
                self._database._connection = None

    async def force_close(self) -> None:
        """
        Discard the underlying physical connection instead of returning it
        to the pool. Used when a transaction cannot be settled cleanly, so a
        connection carrying unfinished writes or an aborted transaction can
        never be handed out to another request.
        """
        async with self._connection_lock:
            if self._force_closed:
                return None
            self._force_closed = True
            self._connection_counter = 0
            with contextlib.suppress(Exception):
                await self._connection.force_close()
            self._database._connection = None

    async def fetch_all(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.List[Record]:
        built_query = self._build_query(query, values)
        async with self._query_lock:
            return await self._connection.fetch_all(built_query)

    async def fetch_one(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.Optional[Record]:
        built_query = self._build_query(query, values)
        async with self._query_lock:
            return await self._connection.fetch_one(built_query)

    async def fetch_val(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
        column: typing.Any = 0,
    ) -> typing.Any:
        built_query = self._build_query(query, values)
        async with self._query_lock:
            return await self._connection.fetch_val(built_query, column)

    async def execute(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.Any:
        built_query = self._build_query(query, values)
        async with self._query_lock:
            return await self._connection.execute(built_query)

    async def execute_many(
        self, query: typing.Union[ClauseElement, str], values: list
    ) -> None:
        queries = [self._build_query(query, values_set) for values_set in values]
        async with self._query_lock:
            await self._connection.execute_many(queries)

    async def iterate(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.AsyncGenerator[typing.Any, None]:
        built_query = self._build_query(query, values)
        async with self.transaction():
            async with self._query_lock:
                async for record in self._connection.iterate(built_query):
                    yield record

    def transaction(
        self, *, force_rollback: bool = False, **kwargs: typing.Any
    ) -> "Transaction":
        def connection_callable() -> Connection:
            return self

        return Transaction(connection_callable, force_rollback, **kwargs)

    @property
    def raw_connection(self) -> typing.Any:
        return self._connection.raw_connection

    @staticmethod
    def _build_query(
        query: typing.Union[ClauseElement, str], values: typing.Optional[dict] = None
    ) -> ClauseElement:
        if isinstance(query, str):
            query = text(query)

            return query.bindparams(**values) if values is not None else query
        elif values:
            return query.values(**values)  # type: ignore

        return query


_CallableType = typing.TypeVar("_CallableType", bound=typing.Callable)


class Transaction:
    # Lifecycle states. A transaction settles exactly once per context:
    # every transition into ``COMMITTED`` / ``ROLLED_BACK`` is terminal, and
    # ``FAILED`` means the physical connection had to be quarantined instead
    # of released.
    UNSTARTED = "unstarted"
    STARTED = "started"
    COMMITTED = "committed"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"

    def __init__(
        self,
        connection_callable: typing.Callable[[], Connection],
        force_rollback: bool,
        **kwargs: typing.Any,
    ) -> None:
        self._connection_callable = connection_callable
        self._force_rollback = force_rollback
        self._extra_options = kwargs

    @property
    def _connection(self) -> "Connection":
        # Returns the same connection if called multiple times
        return self._connection_callable()

    @property
    def _state(self) -> str:
        states = _TRANSACTION_STATES.get()
        if states is None:
            return self.UNSTARTED
        return states.get(self, self.UNSTARTED)

    @_state.setter
    def _state(self, state: str) -> None:
        states = _TRANSACTION_STATES.get()
        if states is None:
            states = weakref.WeakKeyDictionary()
            _TRANSACTION_STATES.set(states)
        # Mutate the shared mapping in place: this stays visible even when
        # reached from a shielded task running in a copied context.
        states[self] = state

    @property
    def _transaction(self) -> typing.Optional["TransactionBackend"]:
        transactions = _ACTIVE_TRANSACTIONS.get()
        if transactions is None:
            return None
        return transactions.get(self, None)

    @_transaction.setter
    def _transaction(
        self, transaction: typing.Optional["TransactionBackend"]
    ) -> typing.Optional["TransactionBackend"]:
        transactions = _ACTIVE_TRANSACTIONS.get()
        if transactions is None:
            transactions = weakref.WeakKeyDictionary()
        else:
            # Copy on write so sibling tasks / contexts keep isolated views.
            transactions = transactions.copy()

        if transaction is None:
            transactions.pop(self, None)
        else:
            transactions[self] = transaction

        _ACTIVE_TRANSACTIONS.set(transactions)
        return transaction

    async def __aenter__(self) -> "Transaction":
        """
        Called when entering `async with database.transaction()`
        """
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: typing.Optional[typing.Type[BaseException]] = None,
        exc_value: typing.Optional[BaseException] = None,
        traceback: typing.Optional[TracebackType] = None,
    ) -> None:
        """
        Called when exiting `async with database.transaction()`
        """
        # If this context's entry is already gone it was settled explicitly
        # (e.g. an `await transaction.commit()` before the context exit), so
        # the exit is a no-op. Checking the per-context backend -- rather than
        # the shared `_state` -- keeps concurrent tasks reusing one
        # Transaction (the decorator form) independent.
        if self._transaction is None:
            return None
        if exc_type is not None or self._force_rollback:
            await self.rollback()
        else:
            await self.commit()

    def __await__(self) -> typing.Generator[None, None, "Transaction"]:
        """
        Called if using the low-level `transaction = await database.transaction()`
        """
        return self.start().__await__()

    def __call__(self, func: _CallableType) -> _CallableType:
        """
        Called if using `@database.transaction()` as a decorator.
        """

        @functools.wraps(func)
        async def wrapper(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            async with self:
                return await func(*args, **kwargs)

        return wrapper  # type: ignore

    async def start(self) -> "Transaction":
        # Re-entry in a context that already holds a backend entry is a
        # harmless no-op. A different concurrent task reusing this same
        # Transaction object has no entry in its own context and therefore
        # starts its own backend transaction.
        if self._transaction is not None:
            return self

        backend_transaction = self._connection._connection.transaction()
        # Register the per-context backend entry and lifecycle state before
        # any await, so cancellation always observes a well-defined entry.
        self._transaction = backend_transaction
        self._state = self.STARTED

        async with self._connection._transaction_lock:
            is_root = not self._connection._transaction_stack
            try:
                await self._connection.__aenter__()
                await backend_transaction.start(
                    is_root=is_root, extra_options=self._extra_options
                )
            except BaseException:
                # The backend transaction never became active; undo any
                # partial acquisition before propagating (including
                # cancellation) so the connection cannot leak.
                await self._abort_start()
                raise
            self._connection._transaction_stack.append(self)
        return self

    async def _abort_start(self) -> None:
        """Clean up a transaction whose `start()` did not complete."""
        # Drop the per-context tracking so the contextvar stops referencing
        # this entry, and mark it failed so it cannot be settled again.
        self._state = self.FAILED
        self._transaction = None
        if self._connection._connection_counter > 0:
            try:
                await self._connection.__aexit__()
            except BaseException:
                # Releasing the connection itself failed: do not let the
                # quarantine error mask the original exception.
                with contextlib.suppress(Exception):
                    await self._connection.force_close()

    async def commit(self) -> None:
        # Idempotence is keyed on this context's backend entry: once it is
        # gone the transaction has been settled here.
        if self._transaction is None:
            return None
        await self._settle(self.COMMITTED)

    async def rollback(self) -> None:
        if self._transaction is None:
            return None
        await self._settle(self.ROLLED_BACK)

    async def _settle(self, target_state: str) -> None:
        # Resolve this context's backend transaction and both mutable maps up
        # front, in the caller's context. They are held by reference, so
        # mutating them below stays visible to the caller even though the
        # driver call runs inside a shield (which executes in a copied
        # context). Only the driver / pool calls are shielded.
        backend_transaction = self._transaction
        states = _TRANSACTION_STATES.get()
        active = _ACTIVE_TRANSACTIONS.get()
        connection = self._connection
        assert backend_transaction is not None

        async with connection._transaction_lock:
            # Pop this entry (and any nested ones) off the stack first.
            await self._unwind_from_stack()

            if connection._force_closed:
                # The physical connection was already discarded while a
                # nested transaction was failing; there is no driver object
                # left to talk to.
                self._mark_failed()
                return None

            if target_state == self.COMMITTED:
                driver_coro = backend_transaction.commit()
            else:
                driver_coro = backend_transaction.rollback()

            # Run the driver operation as a named task. If the outer task is
            # cancelled while it runs, the task itself is left untouched; we
            # await it to completion (still protected) before finishing the
            # bookkeeping and re-raising.
            driver_task = asyncio.ensure_future(driver_coro)
            try:
                await asyncio.shield(driver_task)
            except asyncio.CancelledError:
                with contextlib.suppress(BaseException):
                    await driver_task
                self._finish_settlement(
                    states, active, backend_transaction, target_state
                )
                await self._release_connection()
                raise
            except BaseException:
                driver_task.cancel()
                await self._quarantine()
                raise

            self._finish_settlement(states, active, backend_transaction, target_state)
            await self._release_connection()

    def _finish_settlement(
        self,
        states: typing.Optional["weakref.WeakKeyDictionary['Transaction', str]"],
        active: typing.Optional[
            "weakref.WeakKeyDictionary['Transaction', TransactionBackend]"
        ],
        backend_transaction: "TransactionBackend",
        target_state: str,
    ) -> None:
        # Mutate the shared mappings in place. Copy-on-write rebinding would
        # be invisible to the caller when this runs in a shield's copied
        # context; in-place mutation of the same mapping objects propagates.
        if states is not None:
            states[self] = target_state
        if active is not None and active.get(self) is backend_transaction:
            active.pop(self, None)

    async def _unwind_from_stack(self) -> None:
        """Pop this transaction off the connection's stack.

        Transactions nested above it are rolled back at the backend level
        first, so no open savepoint is left behind. Only the shared stack and
        driver objects are touched here: a nested entry may belong to another
        task/context (the reusable decorator pattern), so its own per-context
        record must not be mutated from here.
        """
        stack = self._connection._transaction_stack
        if self not in stack:
            return

        index = stack.index(self)
        nested = stack[index + 1 :]
        del stack[index:]

        for current in reversed(nested):
            backend_transaction = current._transaction
            if backend_transaction is None:
                continue
            try:
                await asyncio.shield(backend_transaction.rollback())
            except BaseException:
                with contextlib.suppress(Exception):
                    await self._connection.force_close()
                raise

    async def _release_connection(self) -> None:
        """Return the connection to the pool once a transaction settles."""
        try:
            # Shield the hand-back: a cancellation must not stop the
            # connection reaching the pool again.
            await asyncio.shield(self._connection.__aexit__())
        except BaseException:
            with contextlib.suppress(Exception):
                await self._connection.force_close()

    def _mark_failed(self) -> None:
        """Settle this entry without a usable driver connection."""
        states = _TRANSACTION_STATES.get()
        if states is not None:
            states[self] = self.FAILED
        active = _ACTIVE_TRANSACTIONS.get()
        if active is not None:
            active.pop(self, None)

    async def _quarantine(self) -> None:
        """Mark the transaction failed and keep the poisoned connection out
        of the pool, so later requests cannot observe its unfinished writes.
        """
        self._mark_failed()
        with contextlib.suppress(Exception):
            await self._connection.force_close()


class _EmptyNetloc(str):
    def __bool__(self) -> bool:
        return True


class DatabaseURL:
    def __init__(self, url: typing.Union[str, "DatabaseURL"]):
        if isinstance(url, DatabaseURL):
            self._url: str = url._url
        elif isinstance(url, str):
            self._url = url
        else:
            raise TypeError(
                f"Invalid type for DatabaseURL. Expected str or DatabaseURL, got {type(url)}"
            )

    @property
    def components(self) -> SplitResult:
        if not hasattr(self, "_components"):
            self._components = urlsplit(self._url)
        return self._components

    @property
    def scheme(self) -> str:
        return self.components.scheme

    @property
    def dialect(self) -> str:
        return self.components.scheme.split("+")[0]

    @property
    def driver(self) -> str:
        if "+" not in self.components.scheme:
            return ""
        return self.components.scheme.split("+", 1)[1]

    @property
    def userinfo(self) -> typing.Optional[bytes]:
        if self.components.username:
            info = self.components.username
            if self.components.password:
                info += ":" + self.components.password
            return info.encode("utf-8")
        return None

    @property
    def username(self) -> typing.Optional[str]:
        if self.components.username is None:
            return None
        return unquote(self.components.username)

    @property
    def password(self) -> typing.Optional[str]:
        if self.components.password is None:
            return None
        return unquote(self.components.password)

    @property
    def hostname(self) -> typing.Optional[str]:
        return (
            self.components.hostname
            or self.options.get("host")
            or self.options.get("unix_sock")
        )

    @property
    def port(self) -> typing.Optional[int]:
        return self.components.port

    @property
    def netloc(self) -> typing.Optional[str]:
        return self.components.netloc

    @property
    def database(self) -> str:
        path = self.components.path
        if path.startswith("/"):
            path = path[1:]
        return unquote(path)

    @property
    def options(self) -> dict:
        if not hasattr(self, "_options"):
            self._options = dict(parse_qsl(self.components.query))
        return self._options

    def replace(self, **kwargs: typing.Any) -> "DatabaseURL":
        if (
            "username" in kwargs
            or "password" in kwargs
            or "hostname" in kwargs
            or "port" in kwargs
        ):
            hostname = kwargs.pop("hostname", self.hostname)
            port = kwargs.pop("port", self.port)
            username = kwargs.pop("username", self.components.username)
            password = kwargs.pop("password", self.components.password)

            netloc = hostname
            if port is not None:
                netloc += f":{port}"
            if username is not None:
                userpass = username
                if password is not None:
                    userpass += f":{password}"
                netloc = f"{userpass}@{netloc}"

            kwargs["netloc"] = netloc

        if "database" in kwargs:
            kwargs["path"] = "/" + kwargs.pop("database")

        if "dialect" in kwargs or "driver" in kwargs:
            dialect = kwargs.pop("dialect", self.dialect)
            driver = kwargs.pop("driver", self.driver)
            kwargs["scheme"] = f"{dialect}+{driver}" if driver else dialect

        if not kwargs.get("netloc", self.netloc):
            # Using an empty string that evaluates as True means we end up
            # with URLs like `sqlite:///database` instead of `sqlite:/database`
            kwargs["netloc"] = _EmptyNetloc()

        components = self.components._replace(**kwargs)
        return self.__class__(components.geturl())

    @property
    def obscure_password(self) -> str:
        if self.password:
            return self.replace(password="********")._url
        return self._url

    def __str__(self) -> str:
        return self._url

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({repr(self.obscure_password)})"

    def __eq__(self, other: typing.Any) -> bool:
        return str(self) == str(other)
