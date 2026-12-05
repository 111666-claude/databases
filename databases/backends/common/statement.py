"""
Shared statement compilation and parameter binding for the database backends.

This module is the single boundary between *SQL structure* (the statement text
and its identifiers) and *values* (the bound parameters):

* The SQL text is produced by SQLAlchemy's dialect compiler and always uses the
  placeholder style of the target driver.  Parameter values are handed to the
  driver separately - they are never formatted or interpolated into the SQL.
* Identifiers that have to be emitted dynamically (for example savepoint
  names) are quoted through the dialect's identifier preparer via
  :func:`quote_identifier`, so an identifier containing quotes or other
  special characters cannot escape into SQL syntax.
* Logged statements contain placeholders only; parameter *values* are replaced
  by their type names through :func:`redact_parameters`, so secrets can never
  reach the ordinary debug log through this path.

The result-side counterpart is :func:`databases.backends.common.records.materialize_records`,
which converts every cell of a complete batch eagerly so that a conversion
failure is raised by ``fetch_all`` instead of surfacing after earlier rows
have already been handed to the caller.
"""

from __future__ import annotations

import logging
import re
import typing
from dataclasses import dataclass

from sqlalchemy.engine.interfaces import Dialect, ExecutionContext
from sqlalchemy.sql import ClauseElement
from sqlalchemy.sql.ddl import DDLElement

logger = logging.getLogger("databases")

#: Positional ``?`` placeholders with a sequence of parameters (aiosqlite).
QMARK = "qmark"

#: Named ``%(name)s`` placeholders with a mapping of parameters
#: (aiomysql / asyncmy / aiopg / the psycopg based PostgreSQL dialect).
PYFORMAT = "pyformat"

#: Positional ``$1`` style placeholders with a sequence of parameters
#: (asyncpg).  The pyformat compiled string is rewritten safely.
NUMERIC = "numeric"

_PYFORMAT_PLACEHOLDER_RE = re.compile(r"%\(([A-Za-z_][A-Za-z0-9_]*)\)s")
_WHITESPACE_RE = re.compile(r"\s+")


class CompilationContext:
    """
    Minimal wrapper around a SQLAlchemy execution context.

    ``CursorResultMetaData`` reads ``parent.context``; the backends pass this
    wrapper as the ``parent`` so the compiled result-column structure is used
    when building result metadata.
    """

    __slots__ = ("context",)

    def __init__(self, context: ExecutionContext) -> None:
        self.context = context


@dataclass(frozen=True)
class CompiledStatement:
    """
    A compiled statement ready to be handed to a driver.

    ``sql`` is the exact text to execute (with driver-native placeholders),
    ``parameters`` is the matching sequence or mapping of bound values (after
    SQLAlchemy bind processors have run), and ``context`` carries the
    result-column structure used to build the result metadata.
    """

    sql: str
    parameters: typing.Any
    result_columns: typing.Optional[tuple]
    context: CompilationContext
    log_sql: str
    style: str


def one_line(sql: str) -> str:
    """Collapse a compiled statement to a single log-safe line."""
    return _WHITESPACE_RE.sub(" ", sql.replace(" \n", " ").replace("\n", " ")).strip()


def quote_identifier(name: str, dialect: Dialect) -> str:
    """
    Quote a SQL identifier using the quoting rules of ``dialect``.

    Identifier names are SQL structure, not values: they must never be
    concatenated with user data.  The dialect preparer doubles embedded quote
    characters, so a name such as ``weird"table`` is rendered as a single
    quoted identifier instead of breaking out of the identifier.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("An identifier must be a non-empty string")
    return dialect.identifier_preparer.quote(name)


def redact_parameters(parameters: typing.Any) -> typing.Any:
    """
    Return a log-safe representation of bound parameters.

    Values are never copied; each parameter is described by its Python type.
    ``None`` is preserved because it carries no sensitive value and keeps the
    shape of the parameter list/mapping stable.
    """
    if parameters is None:
        return None
    if isinstance(parameters, typing.Mapping):
        return {key: _redact_value(value) for key, value in parameters.items()}
    if isinstance(parameters, (list, tuple)):
        return [_redact_value(value) for value in parameters]
    return _redact_value(parameters)


def _redact_value(value: typing.Any) -> typing.Union[str, None]:
    if value is None:
        return None
    return f"<{type(value).__name__}>"


def render_numeric_sql(
    compiled_string: str, parameter_index: typing.Mapping[str, int]
) -> str:
    """
    Rewrite a pyformat compiled string (``%(name)s``) to asyncpg ``$n``.

    The numbering is per distinct bind key and must match the positional
    ``parameters`` list produced by :func:`compile_statement` with
    :data:`NUMERIC` style.

    This is a token replacement, not ``compiled.string % mapping``: the SQL
    text is never interpreted as a printf format string, so literal ``%``
    characters (which the pyformat compiler doubles as ``%%``) are handled
    correctly.
    """

    def _replace(match: "re.Match[str]") -> str:
        key = match.group(1)
        index = parameter_index.get(key)
        if index is None:  # pragma: no cover - defensive, compiled keys always map
            return match.group(0)
        return f"${index}"

    rendered = _PYFORMAT_PLACEHOLDER_RE.sub(_replace, compiled_string)
    # The pyformat compiler escapes literal percent signs as ``%%``.
    return rendered.replace("%%", "%")


def _bind_processor(
    key: str, value: typing.Any, bind_processors: typing.Mapping[str, typing.Any]
) -> typing.Any:
    processor = bind_processors.get(key)
    if processor is not None:
        return processor(value)
    return value


def compile_statement(
    dialect: Dialect, query: ClauseElement, *, style: str
) -> CompiledStatement:
    """
    Compile ``query`` against ``dialect`` and produce driver-ready SQL and
    bound parameters.

    The same implementation backs every backend; only the placeholder style
    and parameter container differ, matching what each driver expects:

    * :data:`QMARK` - ``compiled.string`` with ``?`` placeholders and a list
      ordered by ``compiled.positiontup`` (aiosqlite).
    * :data:`PYFORMAT` - ``compiled.string`` with ``%(name)s`` placeholders
      and a mapping of processed parameters (aiomysql/asyncmy/aiopg).
    * :data:`NUMERIC` - the pyformat string rewritten to ``$1, $2, ...`` and
      a list ordered by the stable per-key numbering (asyncpg).

    DDL elements have no bound parameters and are returned untouched.
    """
    compiled = query.compile(
        dialect=dialect, compile_kwargs={"render_postcompile": True}
    )

    execution_context = dialect.execution_ctx_cls()
    execution_context.dialect = dialect

    if isinstance(query, DDLElement):
        # DDL carries no bind parameters and no result columns; the empty
        # container shape matches what each driver's execute() expects.
        empty_parameters: typing.Any = {} if style == PYFORMAT else []
        sql = compiled.string
        return CompiledStatement(
            sql=sql,
            parameters=empty_parameters,
            result_columns=None,
            context=CompilationContext(execution_context),
            log_sql=one_line(sql),
            style=style,
        )

    # Required by SQLAlchemy's CursorResultMetaData to attach the result
    # column types/processors to the driver cursor description.
    execution_context.result_column_struct = (
        compiled._result_columns,
        compiled._ordered_columns,
        compiled._textual_ordered_columns,
        compiled._ad_hoc_textual,
        compiled._loose_column_name_matching,
    )

    params = compiled.construct_params()
    bind_processors = compiled._bind_processors

    if style == QMARK:
        parameters: typing.Any = []
        for key in compiled.positiontup:
            parameters.append(
                _bind_processor(key, params[key], bind_processors)
            )
        sql = compiled.string

    elif style == PYFORMAT:
        parameters = {
            key: _bind_processor(key, value, bind_processors)
            for key, value in params.items()
        }
        sql = compiled.string

    elif style == NUMERIC:
        ordered_keys = sorted(compiled.params.keys())
        parameter_index = {key: index for index, key in enumerate(ordered_keys, start=1)}
        parameters = [
            _bind_processor(key, params[key], bind_processors) for key in ordered_keys
        ]
        sql = render_numeric_sql(compiled.string, parameter_index)

    else:  # pragma: no cover - guarded by backend configuration
        raise ValueError(f"Unsupported parameter binding style: {style!r}")

    return CompiledStatement(
        sql=sql,
        parameters=parameters,
        result_columns=compiled._result_columns,
        context=CompilationContext(execution_context),
        log_sql=one_line(sql),
        style=style,
    )


def log_compiled_statement(
    statement: CompiledStatement, extra: typing.Optional[dict] = None
) -> None:
    """
    Emit the standard debug query log.

    Only the placeholder-bearing SQL is logged; bound values are redacted to
    their types so sensitive parameters cannot end up in ordinary logs.
    """
    logger.debug(
        "Query: %s Args: %r",
        statement.log_sql,
        redact_parameters(statement.parameters),
        extra=extra or {},
    )
