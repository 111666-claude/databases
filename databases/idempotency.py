import datetime
import enum
import json
import logging
import typing

from sqlalchemy import (
    Column,
    DateTime,
    MetaData,
    String,
    Table,
    Text,
    func,
    select,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateTable

from databases.core import LOG_EXTRA, Database
from databases.interfaces import Record

logger = logging.getLogger("databases")

__all__ = [
    "IdempotencyManager",
    "IdempotentOperation",
    "OperationStatus",
    "IdempotencyError",
    "IdempotentOperationCancelled",
    "IdempotentOperationPending",
]


class OperationStatus(str, enum.Enum):
    """
    The lifecycle states of an idempotent operation.

    * ``PENDING``  - the operation was submitted and is in flight (or its
      worker died before finishing);
    * ``SUCCESS``  - the operation completed and its result is stored;
    * ``CANCELLED`` - the operation was interrupted by an error or a
      cancellation and can be retried/recovered.
    """

    PENDING = "PENDING"
    SUCCESS = "SUCCESS"
    CANCELLED = "CANCELLED"


class IdempotencyError(Exception):
    """Base class for idempotency related errors."""


class IdempotentOperationCancelled(IdempotencyError):
    """
    Raised when an operation key refers to an operation that was cancelled
    or failed before completing. The operation is recoverable: callers may
    reclaim it and run the work again with the same key.
    """

    def __init__(self, operation_key: str, detail: typing.Optional[str] = None):
        self.operation_key = operation_key
        self.detail = detail
        message = f"Idempotent operation {operation_key!r} was cancelled"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)


class IdempotentOperationPending(IdempotencyError):
    """
    Raised when an operation key is already submitted and still in flight.

    This turns a duplicate submission into a distinguishable, recoverable
    outcome: the original operation keeps ownership of the work and the
    caller can wait for it or retry later.
    """

    def __init__(self, operation_key: str):
        self.operation_key = operation_key
        super().__init__(
            f"Idempotent operation {operation_key!r} is already in progress"
        )


def _is_unique_violation(error: BaseException) -> bool:
    """
    Detect a duplicate-key / unique-constraint error across drivers.

    Backends raise either SQLAlchemy's ``IntegrityError`` or the raw DBAPI
    exception (e.g. ``sqlite3.IntegrityError``), so match on the exception
    type name and the standard SQLSTATE class 23 (integrity constraint
    violation) rather than importing every optional driver.
    """
    if isinstance(error, IntegrityError):
        return True
    name = type(error).__name__.lower()
    if "integrity" in name or "unique" in name or "duplicate" in name:
        return True
    sqlstate = getattr(error, "sqlstate", None)
    return isinstance(sqlstate, str) and sqlstate.startswith("23")


def _serialize(result: typing.Any) -> str:
    # JSON text is portable across every supported backend (unlike native
    # JSON columns, which MySQL/SQLite handle differently) and keeps the
    # stored data readable by older versions during an upgrade window.
    return json.dumps(result)


def _deserialize(payload: typing.Optional[str]) -> typing.Any:
    if payload is None:
        return None
    return json.loads(payload)


class IdempotentOperation:
    """
    A single idempotent unit of work, addressed by a caller-supplied
    ``operation_key``.

    Use it as an async context manager; the body runs at most once per key::

        async with database.idempotency.operation("order-123") as op:
            if not op.is_duplicate:
                result = await do_the_work()
                await op.commit(result)

    Entering with a key that already finished raises
    :class:`IdempotentOperationCancelled` or exposes the stored result via
    :attr:`result`; an in-flight duplicate raises
    :class:`IdempotentOperationPending`. The underlying work is therefore
    never submitted twice.
    """

    def __init__(
        self,
        manager: "IdempotencyManager",
        operation_key: str,
        *,
        stale_after: typing.Optional[float] = None,
        retry_cancelled: bool = True,
    ) -> None:
        self._manager = manager
        self.operation_key = operation_key
        self._stale_after = stale_after
        self._retry_cancelled = retry_cancelled
        self._is_duplicate = False
        self._status = OperationStatus.PENDING
        self._result: typing.Any = None
        self._finished = False

    @property
    def status(self) -> OperationStatus:
        return self._status

    @property
    def is_duplicate(self) -> bool:
        """``True`` when the key was already registered by an earlier call."""
        return self._is_duplicate

    @property
    def succeeded(self) -> bool:
        return self._status is OperationStatus.SUCCESS

    @property
    def cancelled(self) -> bool:
        return self._status is OperationStatus.CANCELLED

    @property
    def result(self) -> typing.Any:
        """The stored result of a successful operation (may itself be ``None``)."""
        return self._result

    async def __aenter__(self) -> "IdempotentOperation":
        await self._manager._ensure_table()
        record = await self._manager._fetch(self.operation_key)

        if record is not None:
            self._is_duplicate = True
            status = OperationStatus(record["status"])
            self._status = status
            self._result = _deserialize(record["result"])
            if status is OperationStatus.SUCCESS:
                # Distinguishable, immediately recoverable success: the body
                # does not run, the stored result is available.
                return self
            if status is OperationStatus.CANCELLED:
                if self._retry_cancelled:
                    # A cancelled operation is recoverable: reset the row to
                    # PENDING and let this caller own a fresh attempt under
                    # the same key (the work is therefore not duplicated).
                    await self._manager._reopen_pending(self.operation_key)
                    self._is_duplicate = False
                    self._status = OperationStatus.PENDING
                    self._result = None
                    return self
                raise IdempotentOperationCancelled(self.operation_key, record["detail"])
            # PENDING: optionally take over a stale owner, otherwise refuse
            # the duplicate submission.
            if self._stale_after is not None and await self._manager._reclaim(
                self.operation_key, self._stale_after
            ):
                self._is_duplicate = False
                return self
            raise IdempotentOperationPending(self.operation_key)

        await self._manager._insert_pending(self.operation_key)
        return self

    async def __aexit__(
        self,
        exc_type: typing.Optional[typing.Type[BaseException]] = None,
        exc_value: typing.Optional[BaseException] = None,
        traceback: typing.Any = None,
    ) -> None:
        if exc_type is not None and not self._is_duplicate and not self._finished:
            # Any exception, including asyncio.CancelledError, marks the
            # operation as cancelled so a later retry can recover it. The
            # marking is best-effort: a failure here must not mask the
            # original exception that is already propagating.
            try:
                detail = f"{exc_type.__name__}: {exc_value}"
                await self.rollback(detail=detail)
            except Exception:  # pragma: no cover - defensive
                logger.exception(
                    "Failed to mark idempotent operation %r as cancelled",
                    self.operation_key,
                )
        return None

    async def commit(self, result: typing.Any = None) -> None:
        """Store ``result`` and mark the operation as successfully finished."""
        await self._manager._set_state(
            self.operation_key,
            OperationStatus.SUCCESS,
            result=_serialize(result),
            detail=None,
        )
        self._status = OperationStatus.SUCCESS
        self._result = result
        self._finished = True

    async def rollback(self, detail: typing.Optional[str] = None) -> None:
        """Mark the operation as cancelled, keeping the key recoverable."""
        await self._manager._set_state(
            self.operation_key,
            OperationStatus.CANCELLED,
            result=None,
            detail=detail,
        )
        self._status = OperationStatus.CANCELLED
        self._finished = True


class IdempotencyManager:
    """
    Database-backed registry of idempotent operations.

    State lives in a single additive table (created lazily), so requests
    issued against an older deployment keep working while the upgrade is
    rolled out, and results survive process restarts.
    """

    def __init__(
        self,
        database: Database,
        *,
        table_name: str = "databases_idempotent_operations",
    ) -> None:
        self._database = database
        self._table_name = table_name
        self._metadata = MetaData()
        self._table = Table(
            table_name,
            self._metadata,
            Column("operation_key", String(length=255), primary_key=True),
            Column("status", String(length=32), nullable=False),
            # Text is portable across SQLite/MySQL/Postgres and avoids the
            # MySQL requirement that VARCHAR declare a length.
            Column("result", Text, nullable=True),
            Column("detail", Text, nullable=True),
            Column(
                "created_at",
                DateTime,
                nullable=False,
                server_default=func.current_timestamp(),
            ),
            Column(
                "updated_at",
                DateTime,
                nullable=False,
                server_default=func.current_timestamp(),
            ),
        )
        self._table_ready = False

    @property
    def table(self) -> Table:
        return self._table

    async def _ensure_table(self) -> None:
        if self._table_ready:
            return
        # IF NOT EXISTS makes this a no-op for old data and for concurrent
        # workers racing on first use. Nothing about the existing requests
        # changes while the upgrade is rolled out.
        query = str(
            CreateTable(self._table, if_not_exists=True).compile(
                dialect=self._database._backend._dialect
            )
        )
        await self._database.execute(query)
        self._table_ready = True

    async def _fetch(self, operation_key: str) -> typing.Optional[Record]:
        query = select(self._table).where(self._table.c.operation_key == operation_key)
        return await self._database.fetch_one(query)

    async def _insert_pending(self, operation_key: str) -> None:
        query = self._table.insert().values(
            operation_key=operation_key,
            status=OperationStatus.PENDING.value,
        )
        try:
            await self._database.execute(query)
        except Exception as error:
            if not _is_unique_violation(error):
                raise
            # A concurrent worker won the race for this key. Treat this as
            # an ordinary duplicate rather than a failed submission.
            logger.debug(
                "Idempotent operation %r already registered by a concurrent "
                "submission",
                operation_key,
                extra=LOG_EXTRA,
            )
            raise IdempotentOperationPending(operation_key) from error

    async def _reopen_pending(self, operation_key: str) -> None:
        """Reset a CANCELLED row back to PENDING for a recovery attempt."""
        query = (
            self._table.update()
            .where(self._table.c.operation_key == operation_key)
            .where(self._table.c.status == OperationStatus.CANCELLED.value)
            .values(
                status=OperationStatus.PENDING.value,
                result=None,
                detail=None,
                updated_at=func.current_timestamp(),
            )
        )
        await self._database.execute(query)

    async def _reclaim(self, operation_key: str, stale_after: float) -> bool:
        """
        Take ownership of a PENDING row whose owner has been silent for
        longer than ``stale_after`` seconds. Returns ``True`` on success.

        The age comparison is done in Python so the same code works on
        SQLite, MySQL and PostgreSQL.
        """
        record = await self._fetch(operation_key)
        if record is None or record["status"] != OperationStatus.PENDING.value:
            return False
        updated_at = record["updated_at"]
        if updated_at is None:
            return False
        # Normalize to aware UTC so the comparison works for naive columns
        # (SQLite) and timezone-aware ones (Postgres) alike.
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=datetime.timezone.utc)
        age = (
            datetime.datetime.now(datetime.timezone.utc) - updated_at
        ).total_seconds()
        if age < stale_after:
            return False
        query = (
            self._table.update()
            .where(self._table.c.operation_key == operation_key)
            .where(self._table.c.status == OperationStatus.PENDING.value)
            .values(updated_at=func.current_timestamp())
        )
        rowcount = await self._database.execute(query)
        return bool(rowcount)

    async def _set_state(
        self,
        operation_key: str,
        status: OperationStatus,
        *,
        result: typing.Optional[str],
        detail: typing.Optional[str],
    ) -> None:
        query = (
            self._table.update()
            .where(self._table.c.operation_key == operation_key)
            .values(
                status=status.value,
                result=result,
                detail=detail,
                updated_at=func.current_timestamp(),
            )
        )
        await self._database.execute(query)

    def operation(
        self,
        operation_key: str,
        *,
        stale_after: typing.Optional[float] = None,
        retry_cancelled: bool = True,
    ) -> IdempotentOperation:
        """Return an :class:`IdempotentOperation` bound to ``operation_key``."""
        return IdempotentOperation(
            self,
            operation_key,
            stale_after=stale_after,
            retry_cancelled=retry_cancelled,
        )

    async def get_status(self, operation_key: str) -> typing.Optional[OperationStatus]:
        """Return the current status of a key, or ``None`` if never seen."""
        await self._ensure_table()
        record = await self._fetch(operation_key)
        if record is None:
            return None
        return OperationStatus(record["status"])

    async def get_result(self, operation_key: str) -> typing.Any:
        """Return the stored result of a successful operation."""
        await self._ensure_table()
        record = await self._fetch(operation_key)
        if record is None:
            raise IdempotencyError(f"Unknown idempotent operation {operation_key!r}")
        return _deserialize(record["result"])

    async def run(
        self,
        operation_key: str,
        func: typing.Callable[..., typing.Awaitable[typing.Any]],
        *args: typing.Any,
        stale_after: typing.Optional[float] = None,
        retry_cancelled: bool = True,
        **kwargs: typing.Any,
    ) -> IdempotentOperation:
        """
        Run ``func`` at most once per ``operation_key``.

        Successful duplicate submissions return the finished operation with
        its stored result; in-flight duplicates raise
        :class:`IdempotentOperationPending`; cancelled ones are retried once
        by default (pass ``retry_cancelled=False`` to surface them as
        :class:`IdempotentOperationCancelled` instead).
        """
        async with self.operation(
            operation_key,
            stale_after=stale_after,
            retry_cancelled=retry_cancelled,
        ) as op:
            if not op.is_duplicate:
                result = await func(*args, **kwargs)
                await op.commit(result)
        return op
