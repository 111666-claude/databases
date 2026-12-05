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
from databases.pool import OwnershipPool, OwnershipTicket, TicketState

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
        pool_size: typing.Optional[int] = None,
        acquire_timeout: typing.Optional[float] = None,
        **options: typing.Any,
    ):
        self.url = DatabaseURL(url)
        self.options = options
        self.is_connected = False
        self._connection_map = weakref.WeakKeyDictionary()

        self._force_rollback = force_rollback

        # Ownership-ticket coordinator for every physical acquire.  Core-level
        # limits are explicit keyword arguments (or matching URL query keys)
        # and are never forwarded to the driver backend constructor.
        self._ownership = OwnershipPool(
            max_connections=self._core_pool_size(pool_size),
            acquire_timeout=self._core_acquire_timeout(acquire_timeout),
        )

        backend_str = self._get_backend()
        backend_cls = import_from_string(backend_str)
        assert issubclass(backend_cls, DatabaseBackend)
        self._backend = backend_cls(self.url, **self.options)

        # When `force_rollback=True` is used, we use a single global
        # connection, within a transaction that always rolls back.
        self._global_connection: typing.Optional[Connection] = None
        self._global_transaction: typing.Optional[Transaction] = None

    @staticmethod
    def _coerce_optional_int(value: typing.Any) -> typing.Optional[int]:
        if value is None:
            return None
        return int(value)

    @staticmethod
    def _coerce_optional_float(value: typing.Any) -> typing.Optional[float]:
        if value is None:
            return None
        return float(value)

    def _core_pool_size(self, explicit: typing.Optional[int]) -> typing.Optional[int]:
        if explicit is not None:
            return self._coerce_optional_int(explicit)
        # URL query keys are read-only configuration hints; DatabaseURL and
        # backend URL behaviour are unchanged.
        for key in ("pool_size", "max_connections"):
            raw = self.url.options.get(key)
            if raw is not None:
                try:
                    return self._coerce_optional_int(raw)
                except (TypeError, ValueError):
                    logger.debug("Ignoring invalid pool_size %r in database URL", raw)
        return None

    def _core_acquire_timeout(
        self, explicit: typing.Optional[float]
    ) -> typing.Optional[float]:
        if explicit is not None:
            return self._coerce_optional_float(explicit)
        for key in ("acquire_timeout", "acquire_timeout_seconds"):
            raw = self.url.options.get(key)
            if raw is not None:
                try:
                    return self._coerce_optional_float(raw)
                except (TypeError, ValueError):
                    logger.debug(
                        "Ignoring invalid acquire_timeout %r in database URL", raw
                    )
        return None

    @property
    def ownership(self) -> OwnershipPool:
        """The ownership-ticket coordinator for this Database."""

        return self._ownership

    @property
    def pool(self) -> OwnershipPool:
        """Alias for :attr:`ownership` (the ticketed acquisition pool)."""

        return self._ownership

    @property
    def ticket_pool(self) -> OwnershipPool:
        return self._ownership

    @property
    def acquire_timeout(self) -> typing.Optional[float]:
        return self._ownership.acquire_timeout

    @acquire_timeout.setter
    def acquire_timeout(self, value: typing.Optional[float]) -> None:
        self._ownership.acquire_timeout = (
            self._coerce_optional_float(value) if value is not None else None
        )

    @property
    def pool_size(self) -> typing.Optional[int]:
        return self._ownership.max_connections

    @pool_size.setter
    def pool_size(self, value: typing.Optional[int]) -> None:
        self._ownership.max_connections = (
            self._coerce_optional_int(value) if value is not None else None
        )
        # The limiter is created lazily on the first acquire; drop any stale
        # primitive so the new bound takes effect.
        self._ownership._semaphore = None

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

        # Ownership ticket for the current physical checkout (counter 0->1).
        # Each acquire mints a fresh ticket; the ticket is the single record
        # of backend/event-loop ownership and terminal state.
        self._ticket: typing.Optional[OwnershipTicket] = None
        # Set when a query or release indicates the physical connection is
        # disconnected; the checkout is then evicted instead of recycled.
        self._broken = False
        # Once a connection has been discarded through force_close() this
        # wrapper must not acquire any driver connection again.
        self._quarantined = False

        self._transaction_lock = asyncio.Lock()
        self._transaction_stack: typing.List[Transaction] = []

        self._query_lock = asyncio.Lock()

    async def __aenter__(self) -> "Connection":
        async with self._connection_lock:
            if self._quarantined:
                raise RuntimeError(
                    "Cannot reuse a Connection whose physical connection was "
                    "discarded after a disconnect"
                )
            self._connection_counter += 1
            try:
                if self._connection_counter == 1:
                    # The ownership pool takes the concurrency permit, mints
                    # the ticket (recording backend + event loop) and performs
                    # the driver acquire with cancellation-safe settlement.
                    self._ticket = await self._database._ownership.acquire(
                        self._connection,
                        owner_backend=self._backend,
                        timeout=self._database.acquire_timeout,
                    )
            except BaseException as exc:
                self._connection_counter -= 1
                ticket = getattr(exc, "ownership_ticket", None)
                if isinstance(ticket, OwnershipTicket):
                    self._ticket = ticket
                raise
        return self

    async def __aexit__(
        self,
        exc_type: typing.Optional[typing.Type[BaseException]] = None,
        exc_value: typing.Optional[BaseException] = None,
        traceback: typing.Optional[TracebackType] = None,
    ) -> None:
        async with self._connection_lock:
            if self._connection_counter > 0:
                self._connection_counter -= 1

            if self._connection_counter != 0:
                return None

            ticket = self._ticket
            self._ticket = None
            try:
                # Idempotent ticket settlement: a ticket already evicted via
                # force_close() is a no-op, so a disconnected connection is
                # never released a second time.
                await self._database._ownership.release(
                    ticket,
                    self._connection,
                    owner_backend=self._backend,
                    broken=self._broken or self._quarantined,
                )
            except BaseException:
                # When the with-block already failed (e.g. the query raised a
                # driver error), cleanup errors must not replace that original
                # exception -- the public error stays stable.  When __aexit__
                # is driven directly by Transaction settlement there is no
                # active exception and the settlement error propagates as
                # before.
                if exc_type is None:
                    raise
                logger.exception("Error while returning connection to pool")
            finally:
                self._broken = False
                self._database._connection = None
            return None

    async def force_close(self) -> None:
        """
        Discard the underlying physical connection instead of returning it to
        the pool.

        Used when the connection is known to be disconnected or carrying an
        aborted state.  Settlement runs through the ownership ticket exactly
        once; a later ``__aexit__`` is a harmless no-op.
        """

        async with self._connection_lock:
            if self._quarantined:
                return None
            self._quarantined = True
            self._broken = True
            ticket = self._ticket
            self._ticket = None
            if ticket is not None and not ticket.settled:
                with contextlib.suppress(BaseException):
                    await self._database._ownership.release(
                        ticket,
                        self._connection,
                        owner_backend=self._backend,
                        broken=True,
                    )
            self._connection_counter = 0
            self._database._connection = None
            return None

    def mark_broken(self, error: typing.Optional[BaseException] = None) -> None:
        """Mark the checked-out connection as disconnected/unusable."""

        self._broken = True
        if self._ticket is not None:
            self._ticket.mark_broken(error)

    @staticmethod
    def _is_disconnect_error(exc: BaseException) -> bool:
        """
        Conservative classification of driver errors that mean the physical
        connection (rather than the statement) is unusable.

        Only connection-level failures are matched; ordinary SQL errors (even
        sqlite ``OperationalError`` such as "no such table") are not flagged.
        """

        if isinstance(exc, (ConnectionError,)):
            return True
        if isinstance(exc, (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt)):
            return False

        type_name = type(exc).__name__
        disconnect_types = (
            "ConnectionDoesNotExistError",
            "ConnectionFailureError",
            "ConnectionClosedError",
            "ConnectionResetError",
            "InterfaceError",
            "OperationalError",
        )
        if type_name in disconnect_types:
            # sqlite's OperationalError covers statement-level mistakes too;
            # only trust the type for non-sqlite driver families.
            module = type(exc).__module__ or ""
            if not module.startswith("sqlite3"):
                return True

        message = str(exc).lower()
        markers = (
            "connection is closed",
            "connection already closed",
            "connection closed",
            "server closed the connection",
            "server closed connection",
            "connection reset",
            "connection reset by peer",
            "broken pipe",
            "lost connection",
            "connection refused",
            "could not connect",
            "failed to connect",
            "cannot connect",
            "bad connection",
            "terminating connection",
            "eof",
            "network error",
            "connection does not exist",
            "connection was closed",
        )
        return any(marker in message for marker in markers)

    def _note_query_error(self, exc: BaseException) -> None:
        if self._ticket is not None and self._is_disconnect_error(exc):
            self.mark_broken(exc)

    async def _run_backend_query(
        self, factory: typing.Callable[[], typing.Awaitable[typing.Any]]
    ) -> typing.Any:
        try:
            return await factory()
        except BaseException as exc:
            self._note_query_error(exc)
            raise

    async def fetch_all(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.List[Record]:
        built_query = self._build_query(query, values)
        async with self._query_lock:
            return await self._run_backend_query(
                lambda: self._connection.fetch_all(built_query)
            )

    async def fetch_one(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.Optional[Record]:
        built_query = self._build_query(query, values)
        async with self._query_lock:
            return await self._run_backend_query(
                lambda: self._connection.fetch_one(built_query)
            )

    async def fetch_val(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
        column: typing.Any = 0,
    ) -> typing.Any:
        built_query = self._build_query(query, values)
        async with self._query_lock:
            return await self._run_backend_query(
                lambda: self._connection.fetch_val(built_query, column)
            )

    async def execute(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.Any:
        built_query = self._build_query(query, values)
        async with self._query_lock:
            return await self._run_backend_query(
                lambda: self._connection.execute(built_query)
            )

    async def execute_many(
        self, query: typing.Union[ClauseElement, str], values: list
    ) -> None:
        queries = [self._build_query(query, values_set) for values_set in values]
        async with self._query_lock:
            await self._run_backend_query(
                lambda: self._connection.execute_many(queries)
            )

    async def iterate(
        self,
        query: typing.Union[ClauseElement, str],
        values: typing.Optional[dict] = None,
    ) -> typing.AsyncGenerator[typing.Any, None]:
        built_query = self._build_query(query, values)
        async with self.transaction():
            async with self._query_lock:
                try:
                    async for record in self._connection.iterate(built_query):
                        yield record
                except BaseException as exc:
                    self._note_query_error(exc)
                    raise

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
            transactions = transactions.copy()

        if transaction is None:
            transactions.pop(self, None)
        else:
            transactions[self] = transaction

        _ACTIVE_TRANSACTIONS.set(transactions)
        return transactions.get(self, None)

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
        # Re-entry with a live per-context backend entry is a no-op.
        if self._transaction is not None:
            return self

        backend_transaction = self._connection._connection.transaction()
        # Register the backend entry before any await so cancellation always
        # observes a well-defined tracking state.
        self._transaction = backend_transaction

        async with self._connection._transaction_lock:
            is_root = not self._connection._transaction_stack
            try:
                await self._connection.__aenter__()
                await backend_transaction.start(
                    is_root=is_root, extra_options=self._extra_options
                )
            except BaseException:
                # The backend transaction never became active.  Undo any
                # partial checkout (including cancellation) so the ownership
                # ticket / concurrency permit cannot leak.  If __aenter__
                # itself failed it already restored the counter.
                self._transaction = None
                if self._connection._connection_counter > 0:
                    with contextlib.suppress(BaseException):
                        await self._connection.__aexit__()
                raise
            self._connection._transaction_stack.append(self)
        return self

    async def commit(self) -> None:
        async with self._connection._transaction_lock:
            assert self._connection._transaction_stack[-1] is self
            self._connection._transaction_stack.pop()
            assert self._transaction is not None
            await self._transaction.commit()
            await self._connection.__aexit__()
            self._transaction = None

    async def rollback(self) -> None:
        async with self._connection._transaction_lock:
            assert self._connection._transaction_stack[-1] is self
            self._connection._transaction_stack.pop()
            assert self._transaction is not None
            await self._transaction.rollback()
            await self._connection.__aexit__()
            self._transaction = None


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
