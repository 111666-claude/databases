# Database Queries

Databases supports either raw SQL, or queries build using SQLAlchemy core.

## Table declarations

If you want to make queries using SQLAlchemy core, then you'll need to declare
your tables in code. This is generally good practice in any case as makes it
far easier to keep your database schema in sync with the code that's accessing
it. It also allows you to use database migration tools to manage schema changes.

```python
import sqlalchemy


metadata = sqlalchemy.MetaData()

notes = sqlalchemy.Table(
    "notes",
    metadata,
    sqlalchemy.Column("id", sqlalchemy.Integer, primary_key=True),
    sqlalchemy.Column("text", sqlalchemy.String(length=100)),
    sqlalchemy.Column("completed", sqlalchemy.Boolean),
)
```

You can use any of the SQLAlchemy column types such as `sqlalchemy.JSON`, or
custom column types.

## Creating tables

Databases doesn't use SQLAlchemy's engine for database access internally. [The usual SQLAlchemy core way to create tables with `create_all`](https://docs.sqlalchemy.org/en/20/core/metadata.html#sqlalchemy.schema.MetaData.create_all) is therefore not available. To work around this you can use SQLAlchemy to [compile the query to SQL](https://docs.sqlalchemy.org/en/20/faq/sqlexpressions.html#how-do-i-render-sql-expressions-as-strings-possibly-with-bound-parameters-inlined) and then execute it with databases:

```python
from databases import Database
import sqlalchemy

database = Database("postgresql+asyncpg://localhost/example")

# Establish the connection pool
await database.connect()

metadata = sqlalchemy.MetaData()
dialect = sqlalchemy.dialects.postgresql.dialect()

# Define your table(s)
notes = sqlalchemy.Table(
    "notes",
    metadata,
    sqlalchemy.Column("id", sqlalchemy.Integer, primary_key=True),
    sqlalchemy.Column("text", sqlalchemy.String(length=100)),
    sqlalchemy.Column("completed", sqlalchemy.Boolean),
)

# Create tables
for table in metadata.tables.values():
    # Set `if_not_exists=False` if you want the query to throw an
    # exception when the table already exists
    schema = sqlalchemy.schema.CreateTable(table, if_not_exists=True)
    query = str(schema.compile(dialect=dialect))
    await database.execute(query=query)

# Close all connections in the connection pool
await database.disconnect()
```

Note that this way of creating tables is only useful for local experimentation. For serious projects, we recommend using a proper database schema migrations solution like [Alembic](https://alembic.sqlalchemy.org/en/latest/).

## Queries

You can now use any [SQLAlchemy core][sqlalchemy-core] queries ([official tutorial][sqlalchemy-core-tutorial]).

```python
from databases import Database

database = Database('postgresql+asyncpg://localhost/example')


# Establish the connection pool
await database.connect()

# Execute
query = notes.insert()
values = {"text": "example1", "completed": True}
await database.execute(query=query, values=values)

# Execute many
query = notes.insert()
values = [
    {"text": "example2", "completed": False},
    {"text": "example3", "completed": True},
]
await database.execute_many(query=query, values=values)

# Fetch multiple rows
query = notes.select()
rows = await database.fetch_all(query=query)

# Fetch single row
query = notes.select()
row = await database.fetch_one(query=query)

# Fetch single value, defaults to `column=0`.
query = notes.select()
value = await database.fetch_val(query=query)

# Fetch multiple rows without loading them all into memory at once
query = notes.select()
async for row in database.iterate(query=query):
    ...

# Close all connections in the connection pool
await database.disconnect()
```

## Record streams

`database.iterate()` returns a `RecordStream`: an owned, single-consumer
asynchronous iterator. The stream owns the underlying cursor for its whole
lifetime, so the cursor and connection are always released — when the stream is
fully consumed, when iteration raises, when the consuming task is cancelled, or
when you close it explicitly. This prevents a half-consumed query from leaking
a cursor and having the next query read stale results.

A stream can only be iterated once. Use it as an async context manager for
deterministic cleanup:

```python
async with database.iterate(query) as stream:
    async for row in stream:
        process(row)
```

You can also call `await stream.aclose()` directly (it is idempotent and safe
on a stream that was never started). Errors raised by the database driver are
propagated unchanged, and the connection remains usable afterwards.

### Bounding the number of rows

Pass `max_rows` to cap how many records a stream will hand out. Unlike silently
ignoring extra rows, the limit fails loudly with `RowLimitExceeded` the moment
the result set would be truncated, so an over-large query can never be mistaken
for a complete one:

```python
from databases import RowLimitExceeded

try:
    async for row in database.iterate(query, max_rows=1000):
        process(row)
except RowLimitExceeded as exc:
    # exc.max_rows is the configured limit; the cursor is already closed.
    ...
```

`max_rows` only raises when *more* rows exist; a result set whose size equals
the limit completes normally, as does an empty result.

## Idempotent operations

For operations that must not be submitted twice (for example across client
retries or an upgrade window), `database.idempotency` provides a database-backed
registry addressed by a caller-supplied operation key. State is stored in a
single table (`databases_idempotent_operations`) that is created lazily with
`CREATE TABLE IF NOT EXISTS`, so existing requests and data keep working while
the change is rolled out, and results survive process restarts.

The simplest entry point is `run()`, which executes an async function at most
once per key. Re-submitting the same key never re-runs the work:

```python
operation = await database.idempotency.run("order-123", create_order, order)

# A repeated submission with the same key returns the stored result.
operation = await database.idempotency.run("order-123", create_order, order)
assert operation.succeeded
assert operation.is_duplicate  # the work was not executed again
result = operation.result
```

The three outcomes are distinguishable and recoverable:

* **success** — a duplicate returns the finished operation with its stored
  result and `is_duplicate=True`;
* **in flight** — a duplicate of a key that is still `PENDING` raises
  `IdempotentOperationPending`, so the original owner keeps the work;
* **cancelled / failed** — an operation whose body raised (including
  cancellation) is marked `CANCELLED`; entering the same key again re-opens it
  for a single recovery attempt by default, or raises
  `IdempotentOperationCancelled` when called with `retry_cancelled=False`.

For finer control, use the operation as an async context manager:

```python
from databases import IdempotentOperationPending

try:
    async with database.idempotency.operation("order-123") as operation:
        if not operation.is_duplicate:
            result = await create_order(order)
            await operation.commit(result)
except IdempotentOperationPending:
    # Another worker already owns this key.
    ...
```

A `PENDING` operation whose worker has died can be taken over by passing
`stale_after` (a number of seconds); the takeover only succeeds once the row has
been silent for longer than that window.

Connections are managed as a task-local state, with driver implementations
transparently using connection pooling behind the scenes.

## Raw queries

In addition to SQLAlchemy core queries, you can also perform raw SQL queries:

```python
# Execute
query = "INSERT INTO notes(text, completed) VALUES (:text, :completed)"
values = {"text": "example1", "completed": True}
await database.execute(query=query, values=values)

# Execute many
query = "INSERT INTO notes(text, completed) VALUES (:text, :completed)"
values = [
    {"text": "example2", "completed": False},
    {"text": "example3", "completed": True},
]
await database.execute_many(query=query, values=values)

# Fetch multiple rows
query = "SELECT * FROM notes WHERE completed = :completed"
rows = await database.fetch_all(query=query, values={"completed": True})

# Fetch single row
query = "SELECT * FROM notes WHERE id = :id"
result = await database.fetch_one(query=query, values={"id": 1})
```

Note that query arguments should follow the `:query_arg` style.

[sqlalchemy-core]: https://docs.sqlalchemy.org/en/latest/core/
[sqlalchemy-core-tutorial]: https://docs.sqlalchemy.org/en/14/core/tutorial.html

## Query result

To keep in line with [SQLAlchemy 1.4 changes][sqlalchemy-mapping-changes]
query result object no longer implements a mapping interface.
To access query result as a mapping you should use the `_mapping` property.
That way you can process both SQLAlchemy Rows and databases Records from raw queries
with the same function without any instance checks.

```python
query = "SELECT * FROM notes WHERE id = :id"
result = await database.fetch_one(query=query, values={"id": 1})
result.id  # Access field via attribute
result._mapping['id']  # Access field via mapping
```

[sqlalchemy-mapping-changes]: https://docs.sqlalchemy.org/en/14/changelog/migration_14.html#rowproxy-is-no-longer-a-proxy-is-now-called-row-and-behaves-like-an-enhanced-named-tuple
