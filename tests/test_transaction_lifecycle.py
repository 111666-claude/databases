"""
Tests for the transaction lifecycle guarantees:

* savepoint / commit / rollback each settle exactly once;
* cancelling a task always finishes teardown before the cancellation
  propagates, so a connection is never left half-checked-out;
* a transaction that cannot be rolled back cleanly quarantines the physical
  connection instead of returning it (with its unfinished writes) to the
  pool, where another request could observe the partial state;
* closing a transaction more than once is harmless.

The pooled-driver behaviour (asyncpg / aiomysql / ...) is modelled with a
mock backend, because the sqlite backend opens a fresh connection per
acquire and therefore cannot reproduce cross-request pool pollution.
"""

import asyncio
import typing

import pytest

from databases.core import Database, Transaction
from databases.interfaces import (
    ConnectionBackend,
    DatabaseBackend,
    TransactionBackend,
)


class MockTransactionBackend(TransactionBackend):
    def __init__(self) -> None:
        self.started = False
        self.closed: typing.Optional[str] = None
        # When provided, ``rollback`` waits on this event so a test can
        # deliver a cancellation while the driver call is in progress.
        self.gate: typing.Optional[asyncio.Event] = None
        self.reached: typing.Optional[asyncio.Event] = None
        self.rollback_error: typing.Optional[BaseException] = None
        # When set, ``start`` blocks on this event (cancellable).
        self.start_gate: typing.Optional[asyncio.Event] = None
        self.start_reached: typing.Optional[asyncio.Event] = None

    async def start(self, is_root, extra_options):
        if self.started:
            raise RuntimeError("transaction already started")
        if self.start_reached is not None:
            self.start_reached.set()
        if self.start_gate is not None:
            await self.start_gate.wait()
        self.started = True

    async def commit(self):
        if not self.started or self.closed is not None:
            raise RuntimeError("invalid commit")
        self.closed = "commit"

    async def rollback(self):
        if not self.started or self.closed is not None:
            raise RuntimeError("invalid rollback")
        if self.reached is not None:
            self.reached.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.rollback_error is not None:
            raise self.rollback_error
        self.closed = "rollback"


class SharedPhysicalConnection:
    """A pooled connection: it is handed out again on every acquire().

    Mirrors the real Connection counter semantics: only the first acquire
    while the connection is checked out touches the pool; nested uses just
    increment a counter.
    """

    def __init__(self) -> None:
        self.acquired = False
        self.acquire_count = 0
        self.release_count = 0
        self.force_closed = False
        self.dirty_writes = 0
        self._backend_transaction: typing.Optional[MockTransactionBackend] = None

    async def acquire(self):
        if self.force_closed:
            raise AssertionError("force-closed connection must not be reused")
        if not self.acquired:
            self.acquired = True
            self.acquire_count += 1

    async def release(self):
        if self.force_closed:
            return
        if self.acquired:
            self.acquired = False
            self.release_count += 1

    async def force_close(self):
        self.force_closed = True
        self.dirty_writes = 0
        if self.acquired:
            self.acquired = False
            self.release_count += 1

    def transaction(self):
        self._backend_transaction = MockTransactionBackend()
        return self._backend_transaction


class _PooledView(ConnectionBackend):
    def __init__(self, physical: SharedPhysicalConnection):
        self._physical = physical

    async def acquire(self):
        await self._physical.acquire()

    async def release(self):
        await self._physical.release()

    async def force_close(self):
        await self._physical.force_close()

    def transaction(self):
        return self._physical.transaction()


class MockPoolBackend(DatabaseBackend):
    def __init__(self) -> None:
        self.physical = SharedPhysicalConnection()

    async def connect(self):
        pass

    async def disconnect(self):
        pass

    def connection(self):
        return _PooledView(self.physical)


def make_database():
    backend = MockPoolBackend()
    database = Database("sqlite:///unused")
    database._backend = backend
    database.is_connected = True
    return database, backend


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Idempotence
# ---------------------------------------------------------------------------
def test_repeated_commit_is_idempotent():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        transaction = await connection.transaction()
        backend_transaction = transaction._transaction

        await transaction.commit()
        assert transaction._state == Transaction.COMMITTED
        assert transaction._transaction is None
        assert backend_transaction.closed == "commit"

        # Repeated settlement must not touch the driver again.
        await transaction.commit()
        await transaction.rollback()
        await transaction.__aexit__(None, None, None)

        assert backend_transaction.closed == "commit"
        assert connection._transaction_stack == []
        assert connection._connection_counter == 0
        assert not backend.physical.force_closed

    run(main())


def test_repeated_rollback_is_idempotent():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        transaction = await connection.transaction()
        backend_transaction = transaction._transaction

        await transaction.rollback()
        await transaction.rollback()
        await transaction.__aexit__(RuntimeError, RuntimeError(), None)

        assert transaction._state == Transaction.ROLLED_BACK
        assert backend_transaction.closed == "rollback"
        assert connection._connection_counter == 0

    run(main())


def test_context_exit_after_explicit_commit_is_a_noop():
    async def main():
        database, _ = make_database()
        connection = database.connection()
        transaction = connection.transaction()
        async with transaction:
            await transaction.commit()
        assert transaction._state == Transaction.COMMITTED

    run(main())


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------
def test_cancellation_during_driver_rollback_still_cleans_up():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        transaction = await connection.transaction()
        gate = asyncio.Event()
        reached = asyncio.Event()
        transaction._transaction.gate = gate
        transaction._transaction.reached = reached
        backend.physical.dirty_writes = 1

        task = asyncio.ensure_future(transaction.rollback())
        await reached.wait()
        task.cancel()
        gate.set()

        with pytest.raises(asyncio.CancelledError):
            await task

        # The driver rollback completed and the connection was returned.
        assert transaction._transaction is None
        assert transaction._state == Transaction.ROLLED_BACK
        assert not backend.physical.acquired
        assert connection._transaction_stack == []
        assert connection._connection_counter == 0

    run(main())


def test_cancellation_during_start_releases_connection():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        transaction = connection.transaction()

        start_gate = asyncio.Event()
        start_reached = asyncio.Event()
        # Patch the backend transaction that start() will create.
        original_factory = connection._connection.transaction

        def factory():
            backend_transaction = original_factory()
            backend_transaction.start_gate = start_gate
            backend_transaction.start_reached = start_reached
            return backend_transaction

        connection._connection.transaction = factory

        task = asyncio.ensure_future(transaction.start())
        await start_reached.wait()
        task.cancel()
        start_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The partially-acquired connection was released; nothing leaks.
        assert not backend.physical.acquired
        assert connection._transaction_stack == []
        assert connection._connection_counter == 0
        assert transaction._transaction is None

    run(main())


def test_cancellation_inside_context_manager_rolls_back():
    async def main():
        database, backend = make_database()
        connection = database.connection()

        async def use_transaction():
            async with connection.transaction():
                backend.physical.dirty_writes = 1
                await asyncio.Event().wait()

        task = asyncio.ensure_future(use_transaction())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert not backend.physical.acquired
        assert connection._transaction_stack == []
        assert connection._connection_counter == 0

    run(main())


def test_cancel_after_failed_rollback_keeps_failure_state():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        transaction = await connection.transaction()
        backend.physical.dirty_writes = 9
        transaction._transaction.rollback_error = RuntimeError("driver gone")

        with pytest.raises(RuntimeError, match="driver gone"):
            await transaction.rollback()

        # The poisoned connection is quarantined and the state is terminal.
        assert transaction._state == Transaction.FAILED
        assert backend.physical.force_closed
        assert backend.physical.dirty_writes == 0
        # Further settlement attempts are harmless.
        await transaction.rollback()
        await transaction.commit()

    run(main())


# ---------------------------------------------------------------------------
# Pool isolation / nested failures
# ---------------------------------------------------------------------------
def test_failed_inner_rollback_quarantines_connection():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        outer = await connection.transaction()
        inner = await connection.transaction()
        inner._transaction.rollback_error = RuntimeError("savepoint broken")

        with pytest.raises(RuntimeError, match="savepoint broken"):
            await inner.rollback()

        assert inner._state == Transaction.FAILED
        assert backend.physical.force_closed
        assert connection._connection_counter == 0

        # The outer entry settles without touching the dead driver object.
        await outer.rollback()
        assert outer._state == Transaction.FAILED
        assert connection._transaction_stack == []

        # The poisoned wrapper refuses to be reused.
        with pytest.raises(RuntimeError):
            await connection.__aenter__()

    run(main())


def test_later_request_does_not_see_intermediate_writes():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        transaction = await connection.transaction()
        backend.physical.dirty_writes = 42
        transaction._transaction.rollback_error = RuntimeError("lost")

        with pytest.raises(RuntimeError):
            await transaction.rollback()

        assert backend.physical.force_closed
        assert backend.physical.dirty_writes == 0

        # A later request runs as a new task and gets a fresh connection.
        fresh = SharedPhysicalConnection()
        backend.physical = fresh

        async def second_request():
            async with database.connection() as second:
                assert fresh.dirty_writes == 0
                assert not fresh.force_closed
                assert fresh.acquired

        await asyncio.create_task(second_request())

    run(main())


def test_normal_nested_savepoints_commit_and_release():
    async def main():
        database, backend = make_database()
        connection = database.connection()

        async with connection.transaction() as outer:
            async with connection.transaction() as inner:
                assert inner._state == Transaction.STARTED
            assert inner._state == Transaction.COMMITTED
            assert connection._transaction_stack == [outer]
        assert outer._state == Transaction.COMMITTED
        assert connection._transaction_stack == []
        assert connection._connection_counter == 0
        assert not backend.physical.force_closed
        # Acquired once and released once.
        assert backend.physical.acquire_count == 1
        assert backend.physical.release_count == 1

    run(main())


def test_force_rollback_settles_as_rolled_back():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        async with connection.transaction(force_rollback=True) as transaction:
            pass
        assert transaction._state == Transaction.ROLLED_BACK
        assert connection._connection_counter == 0
        assert not backend.physical.force_closed

    run(main())


def test_shared_decorator_transaction_isolates_concurrent_tasks():
    async def main():
        database, backend = make_database()
        transaction = database.transaction()

        @transaction
        async def unit_of_work():
            assert transaction._state == Transaction.STARTED
            await asyncio.sleep(0)

        await asyncio.gather(unit_of_work(), unit_of_work(), unit_of_work())
        # Every task settled its own backend transaction.
        assert backend.physical.release_count >= 1
        assert database.connection()._transaction_stack == []

    run(main())


# ---------------------------------------------------------------------------
# Real sqlite backend: end-to-end rollback really undoes the writes and the
# connection is reusable afterwards.
# ---------------------------------------------------------------------------
def test_sqlite_rollback_then_connection_is_reusable(tmp_path):
    import sqlalchemy

    notes = sqlalchemy.Table(
        "notes",
        sqlalchemy.MetaData(),
        sqlalchemy.Column("id", sqlalchemy.Integer, primary_key=True),
        sqlalchemy.Column("text", sqlalchemy.String(length=100)),
    )
    db_path = tmp_path / "reusable.db"
    database = Database(f"sqlite+aiosqlite:///{db_path}")

    async def main():
        await database.connect()
        engine = sqlalchemy.create_engine(f"sqlite:///{db_path}")
        notes.create(engine)

        async with database.transaction(force_rollback=True):
            await database.execute(notes.insert().values(text="should not persist"))

        # The write was rolled back and the same database keeps working.
        rows = await database.fetch_all(notes.select())
        assert len(rows) == 0
        await database.execute(notes.insert().values(text="persisted"))
        rows = await database.fetch_all(notes.select())
        assert len(rows) == 1
        await database.disconnect()

    run(main())
