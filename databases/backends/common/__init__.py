"""
Shared helpers for the database backends.

``records`` provides the :class:`~databases.interfaces.Record` implementation,
the column-map construction and eager batch materialization used by every
backend.  ``statement`` provides the single statement-compilation, parameter
binding and identifier-quoting boundary shared by the SQLite and MySQL (and
PostgreSQL) backends.
"""

from databases.backends.common.records import (
    Record,
    Row,
    create_column_maps,
    materialize_record,
    materialize_records,
)
from databases.backends.common.statement import (
    NUMERIC,
    PYFORMAT,
    QMARK,
    CompilationContext,
    CompiledStatement,
    compile_statement,
    log_compiled_statement,
    quote_identifier,
    redact_parameters,
    render_numeric_sql,
)

__all__ = [
    "Record",
    "Row",
    "create_column_maps",
    "materialize_record",
    "materialize_records",
    "CompilationContext",
    "CompiledStatement",
    "compile_statement",
    "log_compiled_statement",
    "quote_identifier",
    "redact_parameters",
    "render_numeric_sql",
    "QMARK",
    "PYFORMAT",
    "NUMERIC",
]
