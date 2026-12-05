"""
Contract tests for the per-acquire ownership ticket pool.

These tests pin the guarantees from the pool hardening brief:

* every ``acquire`` mints an :class:`~databases.pool.OwnershipTicket` bound to
  the owning backend and event loop;
* the three terminal outcomes -- success / failure / cancellation -- are
  observable on the tickets and in the pool ledger;
* an acquire timeout settles only the waiting ticket and never steals permits
  from other waiters;
* a disconnected connection is evicted (``force_close``) exactly once and a
  settled ticket is never released a second time;
* cancelling a waiter (queued or mid-driver-acquire) returns the concurrency
  permit and settles any driver checkout, leaving no pending tasks;
* concurrency is bounded by ``pool_size``; repeated runs do not accumulate
  connections, permits, map entries, tickets beyond the bounded ledger or
  background tasks;
* normal queries, explicit transactions, ``force_rollback`` and database URL
  selection keep working on real sqlite.

The pooled-driver behaviour is modelled with a mock backend (the sqlite
backend opens a fresh connection per acquire and cannot reproduce pool
contention / disconnect accounting).  Tests are sync functions driving
``asyncio.run`` exactly like the rest of the hardening suite in this repo.
"""

import asyncio
import gc
import pathlib
import sys
import typing
from unittest.mock import patch

import pytest
import sqlalchemy as sa

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # console-script pytest / shared editable
    sys.path.insert(0, str(_REPO_ROOT))

from databases import Database, DatabaseURL  # noqa: E402
from databases.backends.sqlite import SQLiteConnection  # noqa: E402
from databases.interfaces import (  # noqa: E402
    ConnectionBackend,
    DatabaseBackend,
)
from databases.pool import (  # noqa: E402
    OwnershipAffinityError,
    OwnershipPool,
    TicketState,
)


def _run(coro):
    return asyncio.run(coro)


def _pending_tasks() -> typing.List[asyncio.Task]:
    """Pending tasks in the current loop; [] when called outside a loop."""

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return []
    current = asyncio.current_task(loop)
    return [
        task
        for task in asyncio.all_tasks(loop)
        if not task.done() and task is not current
    ]


def _waiter_count(semaphore: typing.Optional[asyncio.Semaphore]) -> int:
    if semaphore is None or semaphore._waiters is None:  # type: ignore[attr-defined]
        return 0
    return len(semaphore._waiters)  # type: ignore[attr-defined]


async def _wait_until(predicate, timeout: float = 2.0, interval: float = 0.01):
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("condition not reached before timeout")


# ---------------------------------------------------------------------------
# Mock pool harness.  The physical object is counter-based so a shared mock
# can model several overlapping checkouts (like a real driver pool).
# ---------------------------------------------------------------------------


class MockPhysicalConnection:
    def __init__(self) -> None:
        self.acquire_count = 0
        self.release_count = 0
        self.close_count = 0
        self.active = 0
        self.max_active = 0
        self.closed = False

        self.acquire_error: typing.Optional[BaseException] = None
        self.release_error: typing.Optional[BaseException] = None

        # Gates let a test park the driver call at a precise point.
        self.acquire_gate: typing.Optional[asyncio.Event] = None
        self.acquire_reached: typing.Optional[asyncio.Event] = None

    async def acquire(self) -> None:
        # Count the checkout as active as soon as the driver call starts so a
        # parked acquire still contributes to concurrency observation.
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.acquire_reached is not None:
            self.acquire_reached.set()
        try:
            if self.acquire_gate is not None:
                await self.acquire_gate.wait()
            if self.acquire_error is not None:
                raise self.acquire_error
            if self.closed:
                raise AssertionError("a force-closed physical connection was reused")
        except BaseException:
            self.active -= 1
            raise
        self.acquire_count += 1

    async def release(self) -> None:
        # Count the attempt even if the driver rejects the return (a dead
        # connection); the eviction hook then performs the actual removal.
        self.release_count += 1
        if self.release_error is not None:
            raise self.release_error
        self.active -= 1

    async def force_close(self) -> None:
        self.close_count += 1
        self.closed = True
        # Eviction removes one checked-out slot if this mock still counts it.
        self.active = max(0, self.active - 1)


class MockConnectionBackend(ConnectionBackend):
    def __init__(self, physical: MockPhysicalConnection) -> None:
        self._physical = physical

    async def acquire(self) -> None:
        await self._physical.acquire()

    async def release(self) -> None:
        await self._physical.release()

    async def force_close(self) -> None:
        await self._physical.force_close()

    async def fetch_val(self, query, column=0):
        return 42

    async def fetch_all(self, query):
        return [{"value": 42}]

    async def fetch_one(self, query):
        return {"value": 42}

    async def execute(self, query):
        return 1

    async def execute_many(self, queries):
        return None

    def transaction(self):
        raise NotImplementedError


class MockPoolBackend(DatabaseBackend):
    def __init__(
        self, physical: typing.Optional[MockPhysicalConnection] = None
    ) -> None:
        self.physical = physical or MockPhysicalConnection()
        self.connect_count = 0
        self.disconnect_count = 0

    async def connect(self) -> None:
        self.connect_count += 1

    async def disconnect(self) -> None:
        self.disconnect_count += 1

    def connection(self) -> MockConnectionBackend:
        return MockConnectionBackend(self.physical)


def make_database(
    *,
    pool_size: typing.Optional[int] = None,
    acquire_timeout: typing.Optional[float] = None,
) -> typing.Tuple[Database, MockPoolBackend]:
    # The URL only selects the (real, unused) backend class; the mock is
    # installed before any Connection is created, mirroring the lifecycle
    # tests of the sibling hardening suites.
    database = Database(
        "sqlite:///ownership-unused",
        pool_size=pool_size,
        acquire_timeout=acquire_timeout,
    )
    backend = MockPoolBackend()
    database._backend = backend
    database.is_connected = True
    return database, backend


# ---------------------------------------------------------------------------
# Success terminal state + identity + no accumulation
# ---------------------------------------------------------------------------


def test_success_ticket_binds_backend_and_loop_and_settles_once():
    async def main():
        database, backend = make_database()
        connection = database.connection()

        async with connection as entered:
            ticket = entered._ticket
            assert ticket is not None
            assert ticket.state == TicketState.SUCCESS
            assert ticket.is_success
            assert ticket.backend is database._backend
            assert ticket.loop is asyncio.get_running_loop()
            assert ticket.connection is connection._connection
            assert backend.physical.acquire_count == 1
            assert backend.physical.release_count == 0

        assert ticket.settled and ticket.released
        assert backend.physical.release_count == 1
        assert connection._connection_counter == 0
        assert database.ownership.success_count == 1
        assert database.ownership.active_count == 0
        assert database.ownership.terminal_states()[TicketState.SUCCESS] == [1]
        assert _pending_tasks() == []
        return database, ticket

    database, ticket = _run(main())
    # The ticket remains inspectable after the run (verifiable terminal state).
    assert ticket.is_success and ticket.released
    assert database.ownership.last_ticket is ticket


def test_repeated_operations_do_not_accumulate():
    async def main():
        database, backend = make_database(pool_size=4)
        for i in range(25):
            value = await database.fetch_val("SELECT %d" % i)
            assert value == 42
            assert len(database._connection_map) == 0
            assert database.ownership.active_count == 0
            assert _pending_tasks() == []

        assert backend.physical.acquire_count == 25
        assert backend.physical.release_count == 25
        assert backend.physical.close_count == 0
        assert backend.physical.active == 0
        assert database.ownership.success_count == 25
        assert database.ownership.failure_count == 0
        assert database.ownership.cancelled_count == 0
        # Bounded ledger keeps every ticket here (under the 512 window) but
        # the active set and task set are empty.
        assert len(database.ownership.history) == 25
        assert len(database.ownership._active) == 0
        assert _pending_tasks() == []

    _run(main())


def test_repeated_database_runs_release_everything():
    # Each asyncio.run is a fresh event loop; three consecutive runs sharing
    # one Database must not accumulate connections, permits or tasks.
    database, backend = make_database(pool_size=2)

    async def run_once():
        async with database.connection() as connection:
            assert connection._ticket.is_success
            await connection.fetch_all("SELECT 1")
        assert database.ownership.active_count == 0
        assert _pending_tasks() == []

    for _ in range(3):
        _run(run_once())
        gc.collect()

    assert backend.physical.acquire_count == 3
    assert backend.physical.release_count == 3
    assert backend.physical.active == 0
    assert database.ownership.counts["success"] == 3
    assert _pending_tasks() == []


# ---------------------------------------------------------------------------
# Failure terminal state
# ---------------------------------------------------------------------------


def test_acquire_failure_is_terminal_and_permit_is_returned():
    async def main():
        database, backend = make_database(pool_size=1)
        backend.physical.acquire_error = RuntimeError("driver disconnected")
        connection = database.connection()

        with pytest.raises(RuntimeError, match="driver disconnected"):
            await connection.__aenter__()

        ticket = connection._ticket
        assert ticket is not None
        assert ticket.state == TicketState.FAILED
        assert ticket.is_failed
        assert isinstance(ticket.error, RuntimeError)
        assert database.ownership.failure_count == 1
        assert database.ownership.success_count == 0
        # No physical checkout completed and no release is attempted.
        assert backend.physical.acquire_count == 0
        assert backend.physical.release_count == 0
        assert backend.physical.active == 0
        assert connection._connection_counter == 0
        assert database.ownership.active_count == 0
        assert _pending_tasks() == []

        # The pool is usable again after the failure (permit balanced).
        backend.physical.acquire_error = None
        async with database.connection() as fresh:
            assert fresh._ticket.is_success
        assert backend.physical.acquire_count == 1
        assert backend.physical.release_count == 1
        assert backend.physical.active == 0

    _run(main())


@pytest.mark.parametrize("exc", [Exception, asyncio.CancelledError])
def test_failed_acquire_matches_upstream_patch_contract(exc):
    """Mirror tests/test_databases.py::test_queries_after_error."""

    async def main():
        database, backend = make_database()
        connection = database.connection()

        async def failing_acquire():
            raise exc() if isinstance(exc, type) else exc

        with patch.object(connection._connection, "acquire", new=failing_acquire):
            with pytest.raises(exc):
                await database.fetch_all("SELECT 1")

        # Patch removed; the cached Connection is usable again.
        result = await database.fetch_all("SELECT 1")
        assert result == [{"value": 42}]
        assert backend.physical.acquire_count == 1
        assert backend.physical.release_count == 1
        assert _pending_tasks() == []

    _run(main())


# ---------------------------------------------------------------------------
# Cancellation terminal state
# ---------------------------------------------------------------------------


def test_cancel_queued_waiter_returns_permit_and_keeps_holder():
    async def main():
        database, backend = make_database(pool_size=1)

        # Holder checks out the single permit and stays inside its context
        # until the test releases it.
        holder_ready = asyncio.Event()
        release_holder = asyncio.Event()

        async def holder_work():
            async with database.connection() as holder_conn:
                ticket = holder_conn._ticket
                holder_ready.set()
                await release_holder.wait()
                return ticket

        holder_task = asyncio.ensure_future(holder_work())
        await holder_ready.wait()
        assert backend.physical.acquire_count == 1
        semaphore = database.ownership._semaphore
        assert semaphore is not None and semaphore._value == 0

        # Second waiter queues for the single permit.
        async def queued_acquire():
            conn = database.connection()
            return await conn.__aenter__()

        waiter = asyncio.ensure_future(queued_acquire())
        await _wait_until(lambda: _waiter_count(semaphore) >= 1)

        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        cancelled_ids = database.ownership.terminal_states()[TicketState.CANCELLED]
        assert len(cancelled_ids) == 1
        cancelled_ticket = database.ownership.last_ticket
        assert cancelled_ticket is not None
        assert cancelled_ticket.state == TicketState.CANCELLED
        assert database.ownership.cancelled_count == 1
        # The holder is untouched and still owns the permit.
        assert not holder_task.done()
        assert semaphore._value == 0
        assert _waiter_count(semaphore) == 0

        release_holder.set()
        holder_ticket = await holder_task
        assert holder_ticket.is_success

        assert backend.physical.release_count == 1
        assert database.ownership.active_count == 0
        assert _pending_tasks() == []

        # A later acquire succeeds: the permit was returned.
        async with database.connection() as conn:
            assert conn._ticket.is_success
        assert backend.physical.acquire_count == 2
        assert backend.physical.release_count == 2

    _run(main())


def test_cancel_during_driver_acquire_settles_connection_once():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        reached = asyncio.Event()
        gate = asyncio.Event()
        backend.physical.acquire_reached = reached
        backend.physical.acquire_gate = gate

        task = asyncio.ensure_future(connection.__aenter__())
        await reached.wait()
        # The driver call has started but is parked before counting completion.
        assert backend.physical.active == 1
        assert backend.physical.acquire_count == 0

        task.cancel()
        gate.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        ticket = connection._ticket
        assert ticket is not None
        assert ticket.state == TicketState.CANCELLED
        assert ticket.cancelled
        # The driver acquire completed despite cancellation; the pool layer
        # handed that connection back exactly once.
        assert backend.physical.acquire_count == 1
        assert backend.physical.release_count == 1
        assert backend.physical.close_count == 0
        assert backend.physical.active == 0
        assert connection._connection_counter == 0
        assert database.ownership.cancelled_count == 1
        assert database.ownership.active_count == 0
        assert _pending_tasks() == []

    _run(main())


def test_cancel_inside_query_context_releases_and_clears_map(tmp_path):
    db_path = tmp_path / "cancel.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocked_fetch_all(self, query):
        started.set()
        await release.wait()
        return []

    async def main():
        with patch.object(SQLiteConnection, "fetch_all", blocked_fetch_all):
            async with Database(url) as database:
                task = asyncio.create_task(database.fetch_all("SELECT 1"))
                await started.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                release.set()
                assert _pending_tasks() == []
                assert len(database._connection_map) == 0

        # The database is fully usable after the cancellation.
        async with Database(url) as database:
            assert await database.fetch_val("SELECT 42") == 42
        assert _pending_tasks() == []

    _run(main())


def test_cancel_inside_transaction_rolls_back_and_releases(tmp_path):
    db_path = tmp_path / "txn_cancel.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    engine = sa.create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT)"))
    engine.dispose()

    started = asyncio.Event()
    release = asyncio.Event()

    async def main():
        async with Database(url) as database:

            async def work():
                async with database.transaction():
                    await database.execute(
                        "INSERT INTO notes (text) VALUES (:t)", {"t": "pending"}
                    )
                    started.set()
                    await release.wait()

            task = asyncio.create_task(work())
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()

            assert _pending_tasks() == []
            assert len(database._connection_map) == 0
            # The cancelled transaction was rolled back and the database works.
            assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 0

    _run(main())


# ---------------------------------------------------------------------------
# Timeout isolation
# ---------------------------------------------------------------------------


def test_acquire_timeout_only_affects_current_waiter():
    async def main():
        database, backend = make_database(pool_size=1, acquire_timeout=0.05)

        # Fast holder that keeps the single permit checked out while parked in
        # its body (the mock driver acquire itself returns immediately).
        holder_ready = asyncio.Event()
        release_holder = asyncio.Event()

        async def holder_work():
            async with database.connection() as holder_conn:
                ticket = holder_conn._ticket
                holder_ready.set()
                await release_holder.wait()
                return ticket

        holder_task = asyncio.ensure_future(holder_work())
        await holder_ready.wait()
        assert backend.physical.acquire_count == 1
        semaphore = database.ownership._semaphore
        assert semaphore is not None and semaphore._value == 0

        async def timed_out_waiter():
            conn = database.connection()
            return await conn.__aenter__()

        waiter = asyncio.ensure_future(timed_out_waiter())
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(waiter, timeout=5)

        timeout_ticket = database.ownership.last_ticket
        assert timeout_ticket is not None
        assert timeout_ticket.state == TicketState.FAILED
        assert timeout_ticket.timed_out
        assert database.ownership.timeout_count == 1
        assert database.ownership.failure_count == 1
        # The saturated holder is unaffected and still in flight.
        assert not holder_task.done()
        assert backend.physical.acquire_count == 1

        release_holder.set()
        holder_ticket = await holder_task
        assert holder_ticket.is_success

        # The permit balance is restored: a new waiter acquires immediately.
        async with database.connection() as conn:
            assert conn._ticket.is_success
        states = database.ownership.terminal_states()
        assert len(states[TicketState.SUCCESS]) == 2
        assert len(states[TicketState.FAILED]) == 1
        assert states[TicketState.CANCELLED] == []
        assert backend.physical.acquire_count == 2
        assert backend.physical.release_count == 2
        assert _pending_tasks() == []

    _run(main())


def test_pool_standalone_timeout_does_not_disturb_other_tickets():
    async def main():
        backend = MockPoolBackend()
        pool = OwnershipPool(max_connections=1, acquire_timeout=0.05)

        first_conn = backend.connection()
        first_ticket = await pool.acquire(first_conn, backend=backend)
        assert first_ticket.is_success

        second_conn = backend.connection()
        with pytest.raises(TimeoutError):
            await pool.acquire(second_conn, backend=backend, timeout=0.05)

        assert pool.last_ticket.timed_out
        assert pool.timeout_count == 1
        await pool.release(first_ticket)

        third_conn = backend.connection()
        third_ticket = await pool.acquire(third_conn, backend=backend)
        assert third_ticket.is_success
        await pool.release(third_ticket)
        assert pool.success_count == 2
        assert pool.failure_count == 1

    _run(main())


# ---------------------------------------------------------------------------
# Disconnect eviction + idempotent release
# ---------------------------------------------------------------------------


def test_release_failure_evicts_connection_exactly_once():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        await connection.__aenter__()
        ticket = connection._ticket
        assert ticket.is_success

        backend.physical.release_error = ConnectionError("server closed connection")
        with pytest.raises(ConnectionError, match="server closed"):
            await connection.__aexit__(None, None, None)

        assert ticket.evicted and ticket.settled
        assert ticket.release_actions == 1
        assert backend.physical.release_count == 1  # the failed return attempt
        assert backend.physical.close_count == 1  # the eviction hook
        assert backend.physical.active == 0
        assert database.ownership.active_count == 0

        # Repeated settlement -- from the ticket pool or the wrapper -- is a
        # no-op and never releases/evicts again.
        await database.ownership.release(ticket, connection._connection)
        await connection.__aexit__(None, None, None)
        assert backend.physical.release_count == 1
        assert backend.physical.close_count == 1
        assert ticket.release_actions == 1

    _run(main())


def test_explicit_force_close_then_exit_is_noop_and_refuses_reuse():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        await connection.__aenter__()
        ticket = connection._ticket

        await connection.force_close()
        assert ticket.evicted
        assert backend.physical.close_count == 1
        assert backend.physical.release_count == 0
        assert backend.physical.active == 0
        assert connection._quarantined
        assert database.ownership.active_count == 0

        await connection.__aexit__(None, None, None)
        assert backend.physical.close_count == 1
        assert backend.physical.release_count == 0

        with pytest.raises(RuntimeError, match="discarded after a disconnect"):
            await connection.__aenter__()

    _run(main())


def test_query_disconnect_marks_ticket_broken_for_eviction():
    async def main():
        database, backend = make_database()
        connection = database.connection()
        await connection.__aenter__()

        async def boom(query):
            raise ConnectionError("connection reset by peer")

        connection._connection.fetch_all = boom  # type: ignore[method-assign]
        with pytest.raises(ConnectionError, match="reset by peer"):
            await connection.fetch_all("SELECT 1")

        assert connection._broken
        assert connection._ticket is not None and connection._ticket.broken
        # Context exit evicts instead of recycling the dead connection.
        await connection.__aexit__(None, None, None)
        assert backend.physical.close_count == 1
        assert backend.physical.release_count == 0

    _run(main())


# ---------------------------------------------------------------------------
# Backend / event-loop affinity
# ---------------------------------------------------------------------------


def test_ticket_affinity_validation_rejects_foreign_backend_and_loop():
    database, backend = make_database()
    other_backend = MockPoolBackend()
    loop_a = asyncio.new_event_loop()
    loop_b = asyncio.new_event_loop()
    try:

        async def acquire_in():
            return await database.ownership.acquire(
                backend.connection(), backend=backend
            )

        ticket_a = loop_a.run_until_complete(acquire_in())
        assert ticket_a.backend is backend
        assert ticket_a.loop is loop_a

        with pytest.raises(OwnershipAffinityError):
            ticket_a.validate_affinity(backend=other_backend, loop=loop_a)

        async def check_in_b():
            current = asyncio.get_running_loop()
            assert current is loop_b
            with pytest.raises(OwnershipAffinityError):
                ticket_a.validate_affinity(backend=backend, loop=current)

        loop_b.run_until_complete(check_in_b())

        # The ticket remains an inspectable terminal success from any loop.
        assert ticket_a.is_success
        loop_a.run_until_complete(database.ownership.release(ticket_a))
    finally:
        loop_a.close()
        loop_b.close()


def test_database_reused_across_event_loops_stays_consistent():
    database, backend = make_database(pool_size=2)

    async def scenario():
        async with database.connection() as connection:
            ticket = connection._ticket
            assert ticket.loop is asyncio.get_running_loop()
            assert ticket.backend is database._backend
            await connection.fetch_val("SELECT 1")
        assert database.ownership.active_count == 0
        assert len(database._connection_map) == 0
        assert _pending_tasks() == []
        return ticket

    ticket_a = _run(scenario())
    loop_b = asyncio.new_event_loop()
    try:
        ticket_b = loop_b.run_until_complete(scenario())
    finally:
        loop_b.close()

    assert ticket_a.loop is not ticket_b.loop
    assert backend.physical.acquire_count == 2
    assert backend.physical.release_count == 2
    assert backend.physical.active == 0
    assert database.ownership.success_count == 2
    assert _pending_tasks() == []


# ---------------------------------------------------------------------------
# Concurrency bound
# ---------------------------------------------------------------------------


def test_concurrency_is_bounded_by_pool_size():
    async def main():
        database, backend = make_database(pool_size=2)
        gate = asyncio.Event()
        backend.physical.acquire_gate = gate

        async def one_request():
            async with database.connection() as connection:
                return await connection.fetch_val("SELECT 1")

        tasks = [asyncio.create_task(one_request()) for _ in range(10)]

        # Wait until exactly the two permitted checkouts are parked in acquire.
        await _wait_until(lambda: backend.physical.active == 2)
        assert backend.physical.active == 2
        assert backend.physical.max_active == 2
        semaphore = database.ownership._semaphore
        assert semaphore is not None and _waiter_count(semaphore) == 8

        gate.set()
        results = await asyncio.gather(*tasks)
        assert results == [42] * 10

        assert backend.physical.max_active == 2
        assert backend.physical.acquire_count == 10
        assert backend.physical.release_count == 10
        assert backend.physical.active == 0
        assert database.ownership.active_count == 0
        assert database.ownership.success_count == 10
        assert semaphore._value == 2
        assert _pending_tasks() == []

    _run(main())


def test_invalid_pool_config_rejected():
    with pytest.raises(ValueError):
        OwnershipPool(max_connections=0)
    with pytest.raises(ValueError):
        OwnershipPool(acquire_timeout=-1)


def test_core_limits_are_not_forwarded_to_backend():
    database = Database("sqlite:///ownership-config", pool_size=3, acquire_timeout=0.25)
    assert database.options == {}
    assert database.pool_size == 3
    assert database.acquire_timeout == 0.25
    # The real sqlite backend was constructed with only the URL/options.
    assert database._backend._options == {}
    assert database.ownership.max_connections == 3


def test_core_limits_read_from_url_options():
    database = Database("sqlite:///ownership-url?pool_size=4&acquire_timeout=0.5")
    assert database.pool_size == 4
    assert database.acquire_timeout == 0.5
    # URL parsing/behavior is untouched.
    assert database.url.options == {"pool_size": "4", "acquire_timeout": "0.5"}


# ---------------------------------------------------------------------------
# Real sqlite end-to-end compatibility
# ---------------------------------------------------------------------------


def test_sqlite_queries_transactions_and_url_compatibility(tmp_path):
    db_path = tmp_path / "ownership.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    metadata = sa.MetaData()
    notes = sa.Table(
        "notes",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("text", sa.String(100)),
    )
    engine = sa.create_engine(f"sqlite:///{db_path}")
    metadata.create_all(engine)
    engine.dispose()

    async def main():
        database = Database(url)
        await database.connect()
        try:
            await database.execute(notes.insert().values(text="one"))
            rows = await database.fetch_all(notes.select())
            assert len(rows) == 1 and rows[0]["text"] == "one"
            assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 1

            # Explicit commit.
            async with database.transaction():
                await database.execute(notes.insert().values(text="two"))
            assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 2

            # Explicit rollback of a failing transaction.
            with pytest.raises(RuntimeError, match="rollback-me"):
                async with database.transaction():
                    await database.execute(notes.insert().values(text="three"))
                    raise RuntimeError("rollback-me")
            assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 2

            # Nested savepoints keep working.
            async with database.transaction():
                await database.execute(notes.insert().values(text="outer"))
                async with database.transaction():
                    await database.execute(notes.insert().values(text="inner"))
            assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 4

            states = database.ownership.terminal_states()
            assert states[TicketState.FAILED] == []
            assert states[TicketState.CANCELLED] == []
            assert len(states[TicketState.SUCCESS]) > 0
            assert database.ownership.active_count == 0
            assert len(database._connection_map) == 0
            assert _pending_tasks() == []
        finally:
            await database.disconnect()

        # A second connection cycle on the same file works and leaves no tasks.
        async with Database(url) as second:
            assert await second.fetch_val("SELECT COUNT(*) FROM notes") == 4
        assert _pending_tasks() == []

    _run(main())


def test_sqlite_force_rollback_global_connection(tmp_path):
    db_path = tmp_path / "force_rollback.db"
    url = f"sqlite+aiosqlite:///{db_path}"
    engine = sa.create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT)"))
    engine.dispose()

    async def main():
        async with Database(url, force_rollback=True) as database:
            await database.execute(
                "INSERT INTO notes (text) VALUES (:t)", {"t": "should-rollback"}
            )
            assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 1
        # The global force-rollback transaction was settled and the file is
        # empty again after disconnect.
        async with Database(url) as database:
            assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 0
        assert _pending_tasks() == []

    _run(main())


def test_database_url_schemes_still_select_legacy_backends():
    # The legacy scheme -> import-string table is the compatibility contract;
    # verify it is untouched and that URL parsing still routes every scheme.
    expected = {
        "postgresql": "databases.backends.postgres:PostgresBackend",
        "postgresql+aiopg": "databases.backends.aiopg:AiopgBackend",
        "postgres": "databases.backends.postgres:PostgresBackend",
        "mysql": "databases.backends.mysql:MySQLBackend",
        "mysql+asyncmy": "databases.backends.asyncmy:AsyncMyBackend",
        "sqlite": "databases.backends.sqlite:SQLiteBackend",
    }
    assert Database.SUPPORTED_BACKENDS == expected
    for scheme, import_string in expected.items():
        parsed = DatabaseURL(f"{scheme}://localhost/db")
        expected_driver = scheme.split("+", 1)[1] if "+" in scheme else ""
        assert parsed.scheme == scheme
        assert parsed.dialect == scheme.split("+")[0]
        assert parsed.driver == expected_driver
        # ``_get_backend`` prefers the exact scheme key of this table.
        assert Database.SUPPORTED_BACKENDS[parsed.scheme] == import_string

    # The sqlite route is fully constructible and usable without a server.
    database = Database("sqlite:///ownership-scheme")
    assert database._get_backend() == expected["sqlite"]
    assert type(database._backend).__name__ == "SQLiteBackend"
