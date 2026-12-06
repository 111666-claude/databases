import asyncio
import functools
import os
import tempfile

import pytest
import sqlalchemy

from databases import (
    Database,
    IdempotencyError,
    IdempotentOperationCancelled,
    IdempotentOperationPending,
    OperationStatus,
)


def async_adapter(wrapped_func):
    @functools.wraps(wrapped_func)
    def run_sync(*args, **kwargs):
        loop = asyncio.new_event_loop()
        task = wrapped_func(*args, **kwargs)
        try:
            return loop.run_until_complete(task)
        finally:
            loop.close()

    return run_sync


@pytest.fixture
def database_url():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    url = f"sqlite+aiosqlite:///{path}"
    yield url
    os.unlink(path)


@async_adapter
async def test_successful_operation_runs_once_and_dedupes(database_url):
    async with Database(database_url) as database:
        calls = 0

        async def work():
            nonlocal calls
            calls += 1
            return {"order": 42}

        first = await database.idempotency.run("key-1", work)
        second = await database.idempotency.run("key-1", work)

        assert calls == 1
        assert first.succeeded and second.succeeded
        assert second.is_duplicate is True
        assert second.result == {"order": 42}
        assert await database.idempotency.get_status("key-1") is OperationStatus.SUCCESS
        assert await database.idempotency.get_result("key-1") == {"order": 42}


@async_adapter
async def test_distinct_keys_run_independently(database_url):
    async with Database(database_url) as database:

        async def work():
            return "ok"

        a = await database.idempotency.run("a", work)
        b = await database.idempotency.run("b", work)
        assert a.is_duplicate is False
        assert b.is_duplicate is False


@async_adapter
async def test_in_flight_duplicate_is_refused(database_url):
    async with Database(database_url) as database:
        async with database.idempotency.operation("key-2") as operation:
            assert operation.is_duplicate is False
            assert operation.status is OperationStatus.PENDING
            with pytest.raises(IdempotentOperationPending) as excinfo:
                async with database.idempotency.operation("key-2"):
                    pass
            assert excinfo.value.operation_key == "key-2"
            await operation.commit("done")

        async def already_done():
            raise AssertionError("duplicate submission must not re-run work")

        duplicate = await database.idempotency.run("key-2", already_done)
        assert duplicate.is_duplicate is True
        assert duplicate.result == "done"


@async_adapter
async def test_concurrent_first_submission_does_not_duplicate(database_url):
    # Two workers racing to insert the same brand-new key: exactly one wins
    # and the other gets a recoverable pending error rather than a crash.
    async with Database(database_url) as database:
        await database.idempotency._ensure_table()
        results = await asyncio.gather(
            database.idempotency._insert_pending("race-key"),
            database.idempotency._insert_pending("race-key"),
            return_exceptions=True,
        )
        successes = sum(r is None for r in results)
        pending = sum(isinstance(r, IdempotentOperationPending) for r in results)
        assert successes == 1
        assert pending == 1
        assert (
            await database.idempotency.get_status("race-key") is OperationStatus.PENDING
        )
        # The connection remains usable after the constraint error.
        assert await database.fetch_val("SELECT 1") == 1


@async_adapter
async def test_failure_marks_operation_cancelled(database_url):
    async with Database(database_url) as database:

        class Boom(Exception):
            pass

        async def failing():
            raise Boom("kaboom")

        with pytest.raises(Boom):
            await database.idempotency.run("key-3", failing)

        assert (
            await database.idempotency.get_status("key-3") is OperationStatus.CANCELLED
        )


@async_adapter
async def test_cancelled_operation_is_recoverable(database_url):
    async with Database(database_url) as database:

        class Boom(Exception):
            pass

        async def failing():
            raise Boom()

        with pytest.raises(Boom):
            await database.idempotency.run("key-4", failing)

        # Strict mode surfaces the cancelled outcome distinctly.
        with pytest.raises(IdempotentOperationCancelled):
            async with database.idempotency.operation("key-4", retry_cancelled=False):
                pass

        # Default mode re-opens the key for a single recovery attempt.
        retries = 0

        async def recovery():
            nonlocal retries
            retries += 1
            return "recovered"

        operation = await database.idempotency.run("key-4", recovery)
        assert retries == 1
        assert operation.succeeded
        assert await database.idempotency.get_result("key-4") == "recovered"


@async_adapter
async def test_explicit_rollback_then_retry(database_url):
    async with Database(database_url) as database:
        async with database.idempotency.operation("key-5") as operation:
            await operation.rollback(detail="not ready")
        assert operation.cancelled is True

        async with database.idempotency.operation("key-5") as retry:
            assert retry.is_duplicate is False
            await retry.commit("now ready")
        assert await database.idempotency.get_result("key-5") == "now ready"


@async_adapter
async def test_stale_pending_can_be_reclaimed(database_url):
    async with Database(database_url) as database:
        async with database.idempotency.operation("key-6"):
            # Simulate a worker that died leaving the row PENDING.
            pass
        await database.execute(
            "UPDATE databases_idempotent_operations SET updated_at = :t "
            "WHERE operation_key = :k",
            {"t": "2000-01-01 00:00:00", "k": "key-6"},
        )

        # Without a stale window the duplicate is refused.
        with pytest.raises(IdempotentOperationPending):
            async with database.idempotency.operation("key-6"):
                pass

        # With a stale window the new owner takes over exactly once.
        async with database.idempotency.operation("key-6", stale_after=60) as reclaimed:
            assert reclaimed.is_duplicate is False
            await reclaimed.commit("reclaimed")
        assert await database.idempotency.get_result("key-6") == "reclaimed"


@async_adapter
async def test_recent_pending_is_not_reclaimed(database_url):
    async with Database(database_url) as database:
        async with database.idempotency.operation("key-7"):
            pass
        with pytest.raises(IdempotentOperationPending):
            async with database.idempotency.operation("key-7", stale_after=3600):
                pass


@async_adapter
async def test_unknown_key_status_and_result(database_url):
    async with Database(database_url) as database:
        assert await database.idempotency.get_status("never") is None
        with pytest.raises(IdempotencyError):
            await database.idempotency.get_result("never")


@async_adapter
async def test_none_result_is_distinguishable(database_url):
    async with Database(database_url) as database:

        async def returns_none():
            return None

        operation = await database.idempotency.run("key-8", returns_none)
        assert operation.succeeded
        assert operation.result is None
        # A duplicate still reports success and does not re-run.
        duplicate = await database.idempotency.run("key-8", returns_none)
        assert duplicate.succeeded and duplicate.is_duplicate


@async_adapter
async def test_state_survives_new_database_instance(database_url):
    async with Database(database_url) as database:

        async def persisted():
            return "persisted"

        await database.idempotency.run("key-9", persisted)

    # A fresh process/instance over the same database sees the stored state.
    async with Database(database_url) as database:
        assert await database.idempotency.get_status("key-9") is OperationStatus.SUCCESS
        assert await database.idempotency.get_result("key-9") == "persisted"
