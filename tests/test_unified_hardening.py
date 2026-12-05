"""
Regression tests for the unified statement binding / result conversion layer.

These tests are SQLite-only and self-contained (each uses its own temporary
database), so they run without the multi-database ``TEST_DATABASE_URLS``
matrix used by ``tests/test_databases.py``.

They cover the hardening guarantees from the task brief:

* NULL / boolean / date / time values come back as stable Python types;
* a row conversion failure fails the whole ``fetch_all`` / ``fetch_one`` call
  instead of leaking a partially converted batch;
* parameter values are always bound (a value containing SQL or ``%`` is data);
* dynamic identifiers are quoted through the dialect boundary;
* duplicate columns and empty results keep a stable shape;
* bound secrets never reach the debug query log;
* success / failure / cancellation all release the per-task connection and
  leave no background tasks behind.
"""

import asyncio
import datetime as dt
import logging
import pathlib
import sys
from unittest.mock import patch

import pytest
import sqlalchemy as sa

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # allow running via the pytest console script
    sys.path.insert(0, str(_REPO_ROOT))

from databases import Database  # noqa: E402
from databases.backends.common.statement import quote_identifier  # noqa: E402
from databases.backends.sqlite import SQLiteConnection  # noqa: E402


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "hardening.db"


@pytest.fixture
def schema(db_path):
    metadata = sa.MetaData()
    notes = sa.Table(
        "notes",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("text", sa.String(100)),
        sa.Column("completed", sa.Boolean),
        sa.Column("secret", sa.String(100)),
    )
    articles = sa.Table(
        "articles",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("published", sa.DateTime),
    )
    events = sa.Table(
        "events",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("day", sa.Date),
    )
    schedule = sa.Table(
        "schedule",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("moment", sa.Time),
    )

    class _BoomType(sa.types.TypeDecorator):
        impl = sa.String
        cache_ok = True

        def process_result_value(self, value, dialect):
            if value == "BOOM_ROW":
                raise ValueError("conversion failed for sentinel row")
            return value

    bad = sa.Table(
        "badconv",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("payload", _BoomType),
    )

    engine = sa.create_engine(f"sqlite:///{db_path}")
    metadata.create_all(engine)
    engine.dispose()
    return {
        "notes": notes,
        "articles": articles,
        "events": events,
        "schedule": schedule,
        "bad": bad,
    }


async def _test_native_types(db_path, schema):
    url = f"sqlite+aiosqlite:///{db_path}"
    async with Database(url) as database:
        await database.execute(
            schema["notes"].insert(),
            {"text": "a", "completed": True, "secret": None},
        )
        await database.execute(
            schema["notes"].insert(),
            {"text": "b", "completed": False, "secret": "x"},
        )
        await database.execute(
            schema["notes"].insert(),
            {"text": "c", "completed": None, "secret": "y"},
        )
        await database.execute(
            schema["articles"].insert(),
            {"published": dt.datetime(2026, 1, 2, 3, 4, 5)},
        )
        await database.execute(schema["events"].insert(), {"day": dt.date(2026, 1, 2)})
        await database.execute(
            schema["schedule"].insert(), {"moment": dt.time(3, 4, 5)}
        )

        rows = await database.fetch_all(schema["notes"].select().order_by(schema["notes"].c.id))
        assert rows[0]["completed"] is True
        assert rows[1]["completed"] is False
        assert rows[2]["completed"] is None
        assert rows[0]["secret"] is None

        article = await database.fetch_one(schema["articles"].select())
        assert article["published"] == dt.datetime(2026, 1, 2, 3, 4, 5)
        assert isinstance(article["published"], dt.datetime)

        event = await database.fetch_one(schema["events"].select())
        assert event["day"] == dt.date(2026, 1, 2)
        assert isinstance(event["day"], dt.date)

        moment = await database.fetch_one(schema["schedule"].select())
        assert moment["moment"] == dt.time(3, 4, 5)
        assert isinstance(moment["moment"], dt.time)


def test_native_null_bool_temporal_types(db_path, schema):
    _run(_test_native_types(db_path, schema))


async def _test_atomic_failure(db_path, schema):
    engine = sa.create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(sa.text("INSERT INTO badconv (id, payload) VALUES (1, 'ok-1')"))
        conn.execute(sa.text("INSERT INTO badconv (id, payload) VALUES (2, 'BOOM_ROW')"))
        conn.execute(sa.text("INSERT INTO badconv (id, payload) VALUES (3, 'ok-3')"))
        conn.execute(sa.text("INSERT INTO articles (published) VALUES ('garbage-date')"))
    engine.dispose()

    async with Database(f"sqlite+aiosqlite:///{db_path}") as database:
        # The batch call itself must raise - the caller never gets a list.
        with pytest.raises(ValueError, match="conversion failed"):
            await database.fetch_all(schema["bad"].select().order_by(schema["bad"].c.id))

        # The connection stays usable after a row failure.
        good = await database.fetch_all(
            schema["bad"].select().where(schema["bad"].c.payload == "ok-1")
        )
        assert len(good) == 1
        assert good[0]["payload"] == "ok-1"

        with pytest.raises(ValueError):
            await database.fetch_one(
                schema["bad"].select().where(schema["bad"].c.payload == "BOOM_ROW")
            )

        with pytest.raises(ValueError):
            await database.fetch_all(schema["articles"].select())

        # A batch without a bad row converts and returns every row.
        good_rows = await database.fetch_all(
            schema["bad"].select().where(schema["bad"].c.payload != "BOOM_ROW")
        )
        assert [row["payload"] for row in good_rows] == ["ok-1", "ok-3"]


def test_conversion_failure_is_batch_atomic(db_path, schema):
    _run(_test_atomic_failure(db_path, schema))


async def _test_boundary(db_path, schema):
    async with Database(f"sqlite+aiosqlite:///{db_path}") as database:
        # A literal percent in the SQL text must not break compilation
        # (the old logging-only ``string % mapping`` rewrite could raise).
        rows = await database.fetch_all("SELECT text FROM notes WHERE text LIKE 'a%'")
        assert rows == []  # table is empty in this scenario

        value_with_percent = "50%off"
        row = await database.fetch_one("SELECT :p AS x", {"p": value_with_percent})
        assert row["x"] == value_with_percent

        # A value that looks like SQL / identifiers is bound as data.
        injection = "'); DROP TABLE notes;--"
        await database.execute(
            "INSERT INTO notes(text, completed) VALUES (:text, :completed)",
            {"text": injection, "completed": True},
        )
        fetched = await database.fetch_one(
            "SELECT text FROM notes WHERE text = :t", {"t": injection}
        )
        assert fetched["text"] == injection
        count = await database.fetch_val("SELECT count(*) FROM notes")
        assert count == 1  # the notes table still exists with the row


def test_identifier_value_boundary_and_percent_safety(db_path, schema):
    _run(_test_boundary(db_path, schema))


def test_quote_identifier_boundary():
    from sqlalchemy.dialects.mysql import pymysql
    from sqlalchemy.dialects.sqlite import pysqlite
    from databases.backends.dialects.psycopg import PGDialect_psycopg

    sqlite_dialect = pysqlite.dialect()
    mysql_dialect = pymysql.dialect()
    pg_dialect = PGDialect_psycopg()

    # Plain lowercase identifiers need no quoting.
    assert quote_identifier("abc", sqlite_dialect) == "abc"
    assert quote_identifier("abc", mysql_dialect) == "abc"

    # The generated savepoint names are uppercase, so the preparer quotes
    # them (quoting preserves case) using each dialect's quote character.
    savepoint = "STARLETTE_SAVEPOINT_abc123"
    assert quote_identifier(savepoint, sqlite_dialect) == f'"{savepoint}"'
    assert quote_identifier(savepoint, pg_dialect) == f'"{savepoint}"'
    assert quote_identifier(savepoint, mysql_dialect) == f"`{savepoint}`"

    # Names containing quote characters are quoted and escaped so they cannot
    # break out of the identifier boundary.
    assert quote_identifier('a"b', sqlite_dialect) == '"a""b"'
    assert quote_identifier('a`b', mysql_dialect) == "`a``b`"
    assert quote_identifier('a"b', pg_dialect) == '"a""b"'
    with pytest.raises(ValueError):
        quote_identifier("", sqlite_dialect)


async def _test_duplicates_and_empty(db_path):
    async with Database(f"sqlite+aiosqlite:///{db_path}") as database:
        row = await database.fetch_one("SELECT 1 AS id, 2 AS id")
        # Duplicate column names keep their multiplicity and order.
        assert list(row._mapping.keys()) == ["id", "id"]
        assert list(row._mapping.values()) == [1, 2]
        assert row[0] == 1
        assert row[1] == 2
        # Name access remains the existing last-wins mapping behavior.
        assert row["id"] == 2

        assert await database.fetch_all("SELECT * FROM notes WHERE text = 'missing'") == []
        assert await database.fetch_one("SELECT * FROM notes WHERE text = 'missing'") is None
        assert (
            await database.fetch_val("SELECT text FROM notes WHERE text = 'missing'") is None
        )


def test_duplicate_columns_and_empty_shape(db_path, schema):
    _run(_test_duplicates_and_empty(db_path))


async def _test_log_redaction(db_path, caplog):
    secret = "SUPERSECRET_TOKEN_abc123"
    caplog.set_level(logging.DEBUG, logger="databases")
    async with Database(f"sqlite+aiosqlite:///{db_path}") as database:
        await database.execute(
            "INSERT INTO notes(text, secret) VALUES (:text, :secret)",
            {"text": "log-me", "secret": secret},
        )
        await database.fetch_all("SELECT * FROM notes WHERE secret = :s", {"s": secret})

    assert secret not in caplog.text
    assert "Query:" in caplog.text


def test_secrets_never_reach_logs(db_path, schema, caplog):
    _run(_test_log_redaction(db_path, caplog))


async def _test_cancellation_cleanup(db_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocked_fetch_all(self, query):
        started.set()
        await release.wait()
        return []

    url = f"sqlite+aiosqlite:///{db_path}"
    with patch.object(SQLiteConnection, "fetch_all", blocked_fetch_all):
        async with Database(url) as database:
            task = asyncio.create_task(database.fetch_all("SELECT 1"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()

            # No task created by the operation lingers.
            pending = [
                t
                for t in asyncio.all_tasks()
                if not t.done() and t is not asyncio.current_task()
            ]
            assert pending == []
            # The per-task connection map is cleaned up by the context exit.
            assert len(database._connection_map) == 0

    # The real implementation is restored; a fresh database works normally.
    async with Database(url) as database:
        assert await database.fetch_val("SELECT 42") == 42


def test_cancellation_releases_connection_and_tasks(db_path, schema):
    _run(_test_cancellation_cleanup(db_path))


async def _test_repeated_success_no_accumulation(db_path):
    async with Database(f"sqlite+aiosqlite:///{db_path}") as database:
        for i in range(25):
            result = await database.fetch_one("SELECT :i AS value", {"i": i})
            assert result["value"] == i
        assert len(database._connection_map) == 0
        pending = [t for t in asyncio.all_tasks() if not t.done() and t is not asyncio.current_task()]
        assert pending == []


def test_repeated_operations_do_not_accumulate_state(db_path, schema):
    _run(_test_repeated_success_no_accumulation(db_path))
