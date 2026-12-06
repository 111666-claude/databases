import asyncio
import functools
import os
import tempfile

import pytest
import sqlalchemy

from databases import Database, RecordStream, RecordStreamError, RowLimitExceeded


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


metadata = sqlalchemy.MetaData()
notes = sqlalchemy.Table(
    "notes",
    metadata,
    sqlalchemy.Column("id", sqlalchemy.Integer, primary_key=True),
    sqlalchemy.Column("text", sqlalchemy.String(length=100)),
)


@pytest.fixture
def database_url():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    url = f"sqlite+aiosqlite:///{path}"
    engine = sqlalchemy.create_engine(f"sqlite:///{path}")
    metadata.create_all(engine)
    engine.dispose()
    yield url
    os.unlink(path)


async def _seed(database, count):
    for i in range(count):
        await database.execute(
            notes.insert(), values={"id": i + 1, "text": f"n{i + 1}"}
        )


@async_adapter
async def test_iterate_returns_record_stream(database_url):
    async with Database(database_url) as database:
        stream = database.iterate(notes.select())
        assert isinstance(stream, RecordStream)
        await stream.aclose()


@async_adapter
async def test_iterate_backward_compatible_async_for(database_url):
    async with Database(database_url) as database:
        await _seed(database, 3)
        rows = [row["text"] async for row in database.iterate(notes.select())]
        assert rows == ["n1", "n2", "n3"]


@async_adapter
async def test_iterate_empty_result(database_url):
    async with Database(database_url) as database:
        rows = [row async for row in database.iterate(notes.select())]
        assert rows == []
        rows = [row async for row in database.iterate(notes.select(), max_rows=5)]
        assert rows == []


@async_adapter
async def test_async_with_closes_on_early_break(database_url):
    async with Database(database_url) as database:
        await _seed(database, 10)
        connection = database.connection()
        async with database.iterate(notes.select()) as stream:
            async for row in stream:
                if row["id"] == 3:
                    break
        assert stream.closed is True
        # Cursor/lock/transaction are released: a follow-up query works and
        # no transaction is left on the stack.
        assert connection._transaction_stack == []
        result = await database.fetch_one(notes.select())
        assert result["id"] == 1


@async_adapter
async def test_aclose_is_idempotent_and_safe_unstarted(database_url):
    async with Database(database_url) as database:
        await _seed(database, 2)
        stream = database.iterate(notes.select())
        await stream.aclose()  # never started
        await stream.aclose()  # idempotent
        assert stream.closed is True

        stream = database.iterate(notes.select())
        await stream.__anext__()
        await stream.aclose()
        await stream.aclose()
        assert stream.closed is True


@async_adapter
async def test_stream_has_single_iteration_ownership(database_url):
    async with Database(database_url) as database:
        await _seed(database, 3)
        stream = database.iterate(notes.select())
        first = stream.__aiter__()
        assert first is stream
        with pytest.raises(RecordStreamError):
            stream.__aiter__()
        await stream.aclose()


@async_adapter
async def test_max_rows_raises_instead_of_silent_truncation(database_url):
    async with Database(database_url) as database:
        await _seed(database, 10)
        seen = []
        with pytest.raises(RowLimitExceeded) as excinfo:
            async for row in database.iterate(notes.select(), max_rows=5):
                seen.append(row["id"])
        assert seen == [1, 2, 3, 4, 5]
        assert excinfo.value.max_rows == 5
        # The connection stays usable after the failure.
        assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 10


@async_adapter
async def test_max_rows_equal_to_row_count_succeeds(database_url):
    async with Database(database_url) as database:
        await _seed(database, 5)
        rows = [row async for row in database.iterate(notes.select(), max_rows=5)]
        assert len(rows) == 5


@async_adapter
async def test_max_rows_zero(database_url):
    async with Database(database_url) as database:
        await _seed(database, 2)
        with pytest.raises(RowLimitExceeded):
            async for _ in database.iterate(notes.select(), max_rows=0):
                pass


def test_max_rows_must_be_non_negative():
    with pytest.raises(ValueError):
        RecordStream(iter(()), max_rows=-1)


@async_adapter
async def test_error_preserves_database_exception(database_url):
    async with Database(database_url) as database:
        stream = database.iterate("SELECT * FROM does_not_exist")
        with pytest.raises(Exception) as excinfo:
            async for _ in stream:
                pass
        assert "does_not_exist" in str(excinfo.value)
        assert stream.closed is True
        # The connection remains usable after the error.
        assert await database.fetch_val("SELECT 1") == 1


@async_adapter
async def test_cancellation_releases_resources(database_url):
    async with Database(database_url) as database:
        await _seed(database, 5)
        connection = database.connection()
        ready = asyncio.Event()

        async def consume():
            async with database.iterate(notes.select()) as stream:
                async for _ in stream:
                    ready.set()
                    await asyncio.sleep(3600)

        task = asyncio.create_task(consume())
        await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)
        assert connection._transaction_stack == []
        assert await database.fetch_val("SELECT 1") == 1


@async_adapter
async def test_repeated_iterations_do_not_leak(database_url):
    async with Database(database_url) as database:
        await _seed(database, 10)
        connection = database.connection()
        for _ in range(5):
            with pytest.raises(RowLimitExceeded):
                async for _ in database.iterate(notes.select(), max_rows=2):
                    pass
            assert connection._transaction_stack == []
            assert connection._connection_counter == 0


@async_adapter
async def test_fetch_all_fetch_one_remain_compatible(database_url):
    async with Database(database_url) as database:
        await _seed(database, 3)
        all_rows = await database.fetch_all(notes.select())
        assert len(all_rows) == 3
        one = await database.fetch_one(notes.select())
        assert one["text"] == "n1"
        assert await database.fetch_val("SELECT COUNT(*) FROM notes") == 3
