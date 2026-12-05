# Databases

<p>
<a href="https://github.com/encode/databases/actions">
    <img src="https://github.com/encode/databases/workflows/Test%20Suite/badge.svg" alt="Test Suite">
</a>
<a href="https://pypi.org/project/databases/">
    <img src="https://badge.fury.io/py/databases.svg" alt="Package version">
</a>
</p>

Databases gives you simple asyncio support for a range of databases.

It allows you to make queries using the powerful [SQLAlchemy Core][sqlalchemy-core]
expression language, and provides support for PostgreSQL, MySQL, and SQLite.

Databases is suitable for integrating against any async Web framework, such as [Starlette][starlette],
[Sanic][sanic], [Responder][responder], [Quart][quart], [aiohttp][aiohttp], [Tornado][tornado], or [FastAPI][fastapi].

**Documentation**: [https://www.encode.io/databases/](https://www.encode.io/databases/)

**Requirements**: Python 3.8+

---

## Installation

```shell
$ pip install databases
```

Database drivers supported are:

* [asyncpg][asyncpg]
* [aiopg][aiopg]
* [aiomysql][aiomysql]
* [asyncmy][asyncmy]
* [aiosqlite][aiosqlite]

You can install the required database drivers with:

```shell
$ pip install databases[asyncpg]
$ pip install databases[aiopg]
$ pip install databases[aiomysql]
$ pip install databases[asyncmy]
$ pip install databases[aiosqlite]
```

Note that if you are using any synchronous SQLAlchemy functions such as `engine.create_all()` or [alembic][alembic] migrations then you still have to install a synchronous DB driver: [psycopg2][psycopg2] for PostgreSQL and [pymysql][pymysql] for MySQL.

## Backend URLs and name migration

URL schemes name the backend and its driver. The canonical form is `dialect+driver`:

| URL scheme | Backend class | Driver module |
| --- | --- | --- |
| `postgresql+asyncpg://` | `PostgresBackend` | `asyncpg` |
| `postgresql+aiopg://` | `AiopgBackend` | `aiopg` |
| `mysql+aiomysql://` | `MySQLBackend` | `aiomysql` |
| `mysql+asyncmy://` | `AsyncMyBackend` | `asyncmy` |
| `sqlite+aiosqlite://` | `SQLiteBackend` | `aiosqlite` |

For compatibility with earlier releases the bare schemes keep working and resolve to the same backends they always did: `postgresql://` and the historical `postgres://` alias both select `PostgresBackend` (asyncpg), `mysql://` selects `MySQLBackend` (aiomysql), and `sqlite://` selects `SQLiteBackend` (aiosqlite).

Resolution runs as one transaction: the URL is normalized, the driver module is probed, and the backend class is imported and validated before the `Database` is constructed. A scheme that names a driver with no registered backend (for example `postgresql+psycopg://`) or a driver package that is not installed raises `UnknownBackendError` or `DriverUnavailableError`, and the error message carries the driver name. The resolver never redirects to a different driver behind the URL.

Pass `backend=` to choose the backend explicitly. It overrides the scheme-derived alias and accepts a registry name, a `module:Attribute` import string, or a `DatabaseBackend` subclass:

```python
database = Database("postgres://localhost/app", backend="postgresql+aiopg")
```

Old and new clients coexist during the migration window. A client generation can be announced with `backend_version` (a keyword argument or a `?backend_version=` query parameter): `1`, `v1` or `legacy` is the legacy naming generation, and `2`, `v2` or `new` is the canonical one. The marker is recorded on the resolved plan; both generations' scheme names are always accepted. An unrecognized generation (such as `backend_version=99`) triggers explicit degradation: resolution continues on the known legacy path, `database.degraded` is `True`, the reason is available as `database.resolution.degradation_reason`, and a warning is logged. Migration control parameters are stripped from the URL handed to the backend.

The process-wide `backend_migration` coordinator validates the whole catalog and switches the active default generation only after validation succeeds. `rollback()` restores the previous generation in-process, so the default path can be reverted without a restart and legacy URLs keep resolving:

```python
from databases import backend_migration

report = backend_migration.commit(2)  # raises BackendMigrationError if validation fails
backend_migration.rollback()
```

The full behavior is covered by `tests/test_backend_registry.py`.

---

## Quickstart

For this example we'll create a very simple SQLite database to run some
queries against.

```shell
$ pip install databases[aiosqlite]
$ pip install ipython
```

We can now run a simple example from the console.

Note that we want to use `ipython` here, because it supports using `await`
expressions directly from the console.

```python
# Create a database instance, and connect to it.
from databases import Database
database = Database('sqlite+aiosqlite:///example.db')
await database.connect()

# Create a table.
query = """CREATE TABLE HighScores (id INTEGER PRIMARY KEY, name VARCHAR(100), score INTEGER)"""
await database.execute(query=query)

# Insert some data.
query = "INSERT INTO HighScores(name, score) VALUES (:name, :score)"
values = [
    {"name": "Daisy", "score": 92},
    {"name": "Neil", "score": 87},
    {"name": "Carol", "score": 43},
]
await database.execute_many(query=query, values=values)

# Run a database query.
query = "SELECT * FROM HighScores"
rows = await database.fetch_all(query=query)
print('High Scores:', rows)
```

Check out the documentation on [making database queries](https://www.encode.io/databases/database_queries/)
for examples of how to start using databases together with SQLAlchemy core expressions.


<p align="center">&mdash; ⭐️ &mdash;</p>
<p align="center"><i>Databases is <a href="https://github.com/encode/databases/blob/master/LICENSE.md">BSD licensed</a> code. Designed & built in Brighton, England.</i></p>

[sqlalchemy-core]: https://docs.sqlalchemy.org/en/latest/core/
[sqlalchemy-core-tutorial]: https://docs.sqlalchemy.org/en/latest/core/tutorial.html
[alembic]: https://alembic.sqlalchemy.org/en/latest/
[psycopg2]: https://www.psycopg.org/
[pymysql]: https://github.com/PyMySQL/PyMySQL
[asyncpg]: https://github.com/MagicStack/asyncpg
[aiopg]: https://github.com/aio-libs/aiopg
[aiomysql]: https://github.com/aio-libs/aiomysql
[asyncmy]: https://github.com/long2ice/asyncmy
[aiosqlite]: https://github.com/omnilib/aiosqlite

[starlette]: https://github.com/encode/starlette
[sanic]: https://github.com/huge-success/sanic
[responder]: https://github.com/kennethreitz/responder
[quart]: https://gitlab.com/pgjones/quart
[aiohttp]: https://github.com/aio-libs/aiohttp
[tornado]: https://github.com/tornadoweb/tornado
[fastapi]: https://github.com/tiangolo/fastapi
