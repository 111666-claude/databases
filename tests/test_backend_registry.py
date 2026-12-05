"""
Tests for the backend-name migration resolution layer.

Covers the migration contract:

* legacy schemes/aliases keep selecting the exact 0.9.0 backends;
* URL normalization, driver probing and backend loading are one
  all-or-nothing transaction; failures name the locatable driver;
* an explicit ``backend=`` overrides the scheme alias and never silently
  switches drivers;
* old/new client generations coexist; an unknown generation degrades
  explicitly;
* the default naming generation switches only after validation and can be
  rolled back in-process without a restart.
"""

import asyncio
import logging

import pytest

import databases
from databases import (
    BackendMigration,
    BackendMigrationError,
    BackendSpec,
    Database,
    DriverUnavailableError,
    UnknownBackendError,
    backend_migration,
    resolve_database_backend,
)
from databases.backends.registry import (
    DEFAULT_BACKEND_SPECS,
    driver_module_available,
    normalize_database_url,
    parse_generation,
)
from databases.interfaces import DatabaseBackend

LEGACY_BACKEND_STRINGS = {
    "postgresql": "databases.backends.postgres:PostgresBackend",
    "postgresql+aiopg": "databases.backends.aiopg:AiopgBackend",
    "postgres": "databases.backends.postgres:PostgresBackend",
    "mysql": "databases.backends.mysql:MySQLBackend",
    "mysql+asyncmy": "databases.backends.asyncmy:AsyncMyBackend",
    "sqlite": "databases.backends.sqlite:SQLiteBackend",
}


def _stub_spec(
    name: str = "stub+db",
    *,
    aliases=("stub",),
    driver: str = "os",
    import_path: str = "databases.interfaces:DatabaseBackend",
) -> BackendSpec:
    return BackendSpec(
        name=name,
        import_path=import_path,
        driver=driver,
        extra="",
        dialect=name.split("+", 1)[0],
        aliases=tuple(aliases),
    )


# ---------------------------------------------------------------------------
# Catalog compatibility
# ---------------------------------------------------------------------------


def test_legacy_supported_backends_table_is_unchanged():
    for scheme, import_string in LEGACY_BACKEND_STRINGS.items():
        assert Database.SUPPORTED_BACKENDS[scheme] == import_string


def test_canonical_names_are_first_class_and_share_legacy_backends():
    assert (
        Database.SUPPORTED_BACKENDS["postgresql+asyncpg"]
        == LEGACY_BACKEND_STRINGS["postgresql"]
    )
    assert (
        Database.SUPPORTED_BACKENDS["mysql+aiomysql"] == LEGACY_BACKEND_STRINGS["mysql"]
    )
    assert (
        Database.SUPPORTED_BACKENDS["sqlite+aiosqlite"]
        == LEGACY_BACKEND_STRINGS["sqlite"]
    )


def test_public_api_exports_migration_surface():
    for name in (
        "Database",
        "DatabaseURL",
        "BackendMigration",
        "BackendSpec",
        "BackendResolutionError",
        "DriverUnavailableError",
        "UnknownBackendError",
        "BackendMigrationError",
        "ResolvedBackend",
        "backend_migration",
        "resolve_database_backend",
        "probe_driver",
    ):
        assert hasattr(databases, name), name


@pytest.mark.parametrize(
    "value,generation,unknown",
    [
        (None, None, None),
        (1, 1, None),
        (2, 2, None),
        ("1", 1, None),
        ("v1", 1, None),
        ("legacy", 1, None),
        ("2", 2, None),
        ("v2", 2, None),
        ("new", 2, None),
        (99, None, "99"),
        ("v9", None, "v9"),
        ("future", None, "future"),
        ("", None, None),
    ],
)
def test_parse_generation(value, generation, unknown):
    assert parse_generation(value) == (generation, unknown)


def test_normalize_url_canonical_scheme_and_strips_version_keys():
    url = normalize_database_url(
        "postgres://user:secret@db.example:5432/app?ssl=true&backend_version=2",
        "postgresql+asyncpg",
    )
    assert url.scheme == "postgresql+asyncpg"
    assert url.username == "user"
    assert url.password == "secret"
    assert url.hostname == "db.example"
    assert url.port == 5432
    assert url.database == "app"
    assert url.options == {"ssl": "true"}


def test_normalize_url_without_migration_keys_keeps_query():
    url = normalize_database_url("sqlite:///data.db?cache=shared", "sqlite+aiosqlite")
    assert url.scheme == "sqlite+aiosqlite"
    assert url.options == {"cache": "shared"}


# ---------------------------------------------------------------------------
# Real catalog: ordinary PostgreSQL / MySQL / SQLite URLs stay compatible
# ---------------------------------------------------------------------------


def test_postgres_legacy_and_canonical_urls_select_postgres_backend():
    pytest.importorskip("asyncpg")
    from databases.backends.postgres import PostgresBackend

    for url in (
        "postgresql://user:pass@localhost:5432/app",
        "postgres://user:pass@localhost:5432/app",
        "postgresql+asyncpg://user:pass@localhost:5432/app",
    ):
        resolved = resolve_database_backend(url)
        assert resolved.backend_cls is PostgresBackend
        assert resolved.driver == "asyncpg"
        assert resolved.canonical_name == "postgresql+asyncpg"

    legacy = resolve_database_backend("postgres://localhost/app")
    assert legacy.via_alias is True
    canonical = resolve_database_backend("postgresql+asyncpg://localhost/app")
    assert canonical.via_alias is False


def test_postgres_aiopg_scheme_selects_aiopg_backend():
    pytest.importorskip("aiopg")
    from databases.backends.aiopg import AiopgBackend

    resolved = resolve_database_backend("postgresql+aiopg://localhost/app")
    assert resolved.backend_cls is AiopgBackend
    assert resolved.driver == "aiopg"


def test_mysql_legacy_aiomysql_and_asyncmy_schemes():
    pytest.importorskip("aiomysql")
    from databases.backends.mysql import MySQLBackend

    for url in (
        "mysql://user:pass@localhost:3306/app",
        "mysql+aiomysql://localhost/app",
    ):
        resolved = resolve_database_backend(url)
        assert resolved.backend_cls is MySQLBackend
        assert resolved.driver == "aiomysql"

    pytest.importorskip("asyncmy")
    from databases.backends.asyncmy import AsyncMyBackend

    resolved = resolve_database_backend("mysql+asyncmy://localhost/app")
    assert resolved.backend_cls is AsyncMyBackend
    assert resolved.driver == "asyncmy"


def test_sqlite_legacy_and_canonical_urls_construct_database():
    pytest.importorskip("aiosqlite")
    from databases.backends.sqlite import SQLiteBackend

    for url in (
        "sqlite:///migration_compat.db",
        "sqlite+aiosqlite:///migration_compat2.db",
    ):
        database = Database(url)
        assert isinstance(database._backend, SQLiteBackend)
        assert database.backend_name == "sqlite+aiosqlite"
        # The original URL is retained verbatim for logging/equality; the
        # backend receives the normalized canonical URL.
        assert database.url.scheme in ("sqlite", "sqlite+aiosqlite")
        assert database._backend._database_url.scheme == "sqlite+aiosqlite"


# ---------------------------------------------------------------------------
# Atomic resolution transaction and locatable driver failures
# ---------------------------------------------------------------------------


def test_missing_driver_fails_with_driver_name_and_no_plan():
    registry = BackendMigration(
        [
            BackendSpec(
                name="demo+ghost",
                import_path="databases.interfaces:DatabaseBackend",
                driver="ghost_driver_not_installed",
                extra="",
                dialect="demo",
                aliases=("demo",),
            )
        ]
    )
    with pytest.raises(DriverUnavailableError) as exc_info:
        registry.resolve("demo://localhost/app")

    error = exc_info.value
    assert error.driver == "ghost_driver_not_installed"
    assert error.stage == "probe"
    assert "ghost_driver_not_installed" in str(error)
    assert "pip install databases" in str(error)


def test_import_stage_missing_dependency_driver_is_named(monkeypatch):
    spec = BackendSpec(
        name="x+ghost",
        import_path="databases.backends.sqlite:SQLiteBackend",
        driver="aiosqlite",
        extra="aiosqlite",
        dialect="x",
    )
    registry = BackendMigration([spec])

    def fake_import(_import_string):
        raise ModuleNotFoundError(
            "No module named 'ghost_dependency'", name="ghost_dependency"
        )

    monkeypatch.setattr("databases.backends.registry.import_from_string", fake_import)

    with pytest.raises(DriverUnavailableError) as exc_info:
        registry.resolve("x+ghost://localhost/app", probe=False)
    assert exc_info.value.driver == "ghost_dependency"
    assert exc_info.value.stage == "import"


def test_unknown_driver_suffix_does_not_silently_fall_back():
    with pytest.raises(UnknownBackendError) as exc_info:
        resolve_database_backend("postgresql+psycopg://localhost/app")
    assert exc_info.value.driver == "psycopg"
    assert "psycopg" in str(exc_info.value)
    assert "postgresql+asyncpg" in str(exc_info.value)


def test_unknown_bare_scheme_is_rejected_with_supported_list():
    with pytest.raises(UnknownBackendError, match="oracle"):
        resolve_database_backend("oracle://localhost/app")


def test_database_construction_fails_atomically_on_missing_driver(monkeypatch):
    broken = BackendMigration(
        [
            BackendSpec(
                name="broken+ghost",
                import_path="databases.interfaces:DatabaseBackend",
                driver="ghost_driver_not_installed",
                extra="",
                dialect="broken",
                aliases=("broken",),
            )
        ]
    )
    monkeypatch.setattr("databases.core.backend_migration", broken)

    with pytest.raises(DriverUnavailableError, match="ghost_driver_not_installed"):
        Database("broken://localhost/app")

    # The failed transaction must not move the registry generation state.
    assert broken.active_generation == 1


# ---------------------------------------------------------------------------
# Explicit backend overrides the alias
# ---------------------------------------------------------------------------


def test_explicit_backend_name_overrides_url_alias():
    alias_spec = _stub_spec(name="old+driver_a", aliases=("oldalias",), driver="os")
    new_spec = _stub_spec(name="new+driver_b", aliases=("new-name",), driver="sys")
    registry = BackendMigration([alias_spec, new_spec])

    resolved = registry.resolve(
        "oldalias://localhost/app", backend="new-name", probe=False
    )
    assert resolved.explicit is True
    assert resolved.name == "new-name"
    assert resolved.spec is new_spec
    assert resolved.canonical_name == "new+driver_b"


def test_explicit_backend_missing_driver_is_not_redirected_to_url_driver():
    alias_spec = _stub_spec(name="old+driver_a", aliases=("oldalias",), driver="os")
    new_spec = _stub_spec(
        name="new+ghost_b", aliases=("new-name",), driver="ghost_driver_b_missing"
    )
    registry = BackendMigration([alias_spec, new_spec])

    # The URL alias alone is resolvable (its driver "os" exists).
    url_plan = registry.resolve("oldalias://localhost/app")
    assert url_plan.spec is alias_spec

    # But the explicit choice's missing driver must surface, not fall back.
    with pytest.raises(DriverUnavailableError) as exc_info:
        registry.resolve("oldalias://localhost/app", backend="new-name")
    assert exc_info.value.driver == "ghost_driver_b_missing"
    assert exc_info.value.backend == "new+ghost_b"


def test_database_explicit_backend_class_wins():
    pytest.importorskip("aiosqlite")
    from databases.backends.sqlite import SQLiteBackend

    database = Database("sqlite:///alias.db", backend=SQLiteBackend)
    assert isinstance(database._backend, SQLiteBackend)
    assert database.resolution.explicit is True
    assert database.resolution.backend_cls is SQLiteBackend


def test_database_explicit_backend_import_string_wins():
    pytest.importorskip("aiosqlite")
    from databases.backends.sqlite import SQLiteBackend

    database = Database(
        "sqlite:///alias.db",
        backend="databases.backends.sqlite:SQLiteBackend",
    )
    assert isinstance(database._backend, SQLiteBackend)


def test_database_explicit_registry_backend_overrides_postgres_alias():
    pytest.importorskip("aiopg")
    from databases.backends.aiopg import AiopgBackend

    # The URL alias `postgres` means asyncpg/PostgresBackend; the explicit
    # backend must win and select aiopg instead of silently keeping asyncpg.
    database = Database("postgres://localhost/app", backend="postgresql+aiopg")
    assert isinstance(database._backend, AiopgBackend)
    assert database.backend_name == "postgresql+aiopg"
    assert database.resolution.explicit is True


def test_unsupported_explicit_backend_selector_raises():
    with pytest.raises(UnknownBackendError):
        Database("sqlite:///x.db", backend="totally-made-up-backend")

    with pytest.raises(Exception, match="Unsupported backend selector"):
        resolve_database_backend("sqlite:///x.db", backend=12345)


# ---------------------------------------------------------------------------
# Generation coexistence, unknown version degradation
# ---------------------------------------------------------------------------


def test_unknown_version_in_query_degrades_explicitly_with_warning(caplog):
    pytest.importorskip("aiosqlite")
    caplog.set_level(logging.WARNING, logger="databases")

    database = Database("sqlite:///degrade_query.db?backend_version=99")

    assert database.degraded is True
    assert database.resolution.degradation_reason == "unknown_client_version:99"
    assert database.resolution.client_version == backend_migration.active_generation
    assert any(
        "Unknown backend generation" in record.message for record in caplog.records
    )

    # Migration control parameters must not reach the backend connection.
    assert database._backend._database_url.options == {}
    assert database._backend._pool._database == "degrade_query.db"


def test_unknown_version_keyword_degrades():
    pytest.importorskip("aiosqlite")
    database = Database("sqlite:///degrade_kw.db", backend_version="v17")
    assert database.degraded is True
    assert database.resolution.degradation_reason == "unknown_client_version:v17"


@pytest.mark.parametrize("version", [1, 2, "1", "v2", "legacy", "new"])
def test_known_versions_do_not_degrade(version):
    pytest.importorskip("aiosqlite")
    database = Database("sqlite:///known_version.db", backend_version=version)
    assert database.degraded is False
    assert database.resolution.degradation_reason is None


def test_old_and_new_clients_coexist_on_postgres_aliases():
    pytest.importorskip("asyncpg")
    from databases.backends.postgres import PostgresBackend

    old_client = Database("postgres://localhost/app", backend_version=1)
    new_client = Database("postgresql+asyncpg://localhost/app", backend_version=2)
    assert isinstance(old_client._backend, PostgresBackend)
    assert isinstance(new_client._backend, PostgresBackend)
    assert old_client.degraded is False
    assert new_client.degraded is False


# ---------------------------------------------------------------------------
# Migration coordinator: validate -> commit -> rollback, no restart
# ---------------------------------------------------------------------------


def test_fresh_registry_defaults_to_legacy_generation():
    registry = BackendMigration()
    assert registry.active_generation == 1
    assert registry.active_name == "legacy"
    assert registry.default_scheme("postgresql") == "postgresql"
    assert registry.default_scheme("mysql") == "mysql"
    assert registry.default_scheme("sqlite") == "sqlite"


def test_commit_new_generation_switches_default_and_keeps_aliases():
    registry = BackendMigration()
    report = registry.commit(2, import_classes=False, probe_drivers=False)
    assert report.ok is True
    assert report.committed is True
    assert registry.active_generation == 2
    assert registry.default_scheme("postgresql") == "postgresql+asyncpg"
    assert registry.default_scheme("mysql") == "mysql+aiomysql"
    assert registry.default_scheme("sqlite") == "sqlite+aiosqlite"

    # Legacy names remain catalog keys: old clients keep working.
    assert "postgres" in registry.keys()
    assert "postgresql" in registry.keys()
    assert "mysql" in registry.keys()
    assert "sqlite" in registry.keys()


def test_failed_validation_blocks_commit_and_keeps_default():
    bad = BackendMigration(
        [
            BackendSpec(
                name="bad+broken",
                import_path="no_such_backend_module_xyz:BrokenBackend",
                driver="ghost_driver_zzz",
                extra="",
                dialect="bad",
                aliases=("bad",),
            )
        ]
    )
    with pytest.raises(BackendMigrationError) as exc_info:
        bad.commit(2)
    assert exc_info.value.report is not None
    assert exc_info.value.report.ok is False
    # Full validation reports every problem it can: missing driver and
    # unimportable backend class.
    messages = " | ".join(issue.message for issue in exc_info.value.report.errors)
    assert "ghost_driver_zzz" in messages
    assert "no_such_backend_module_xyz" in messages
    assert bad.active_generation == 1
    assert bad.default_scheme("sqlite", generation=1) == "sqlite"


def test_rollback_restores_legacy_path_and_alias_still_resolves():
    registry = BackendMigration([_stub_spec()])
    registry.commit(2, import_classes=False, probe_drivers=False)
    assert registry.active_generation == 2

    report = registry.rollback()
    assert report.action == "rollback"
    assert report.committed is True
    assert registry.active_generation == 1
    assert registry.default_scheme("sqlite") == "sqlite"

    plan = registry.resolve("stub://localhost/app", probe=False)
    assert plan.canonical_name == "stub+db"
    assert plan.backend_cls is DatabaseBackend


@pytest.fixture
def isolated_singleton():
    saved_active = backend_migration._active_generation
    saved_previous = backend_migration._previous_generation
    try:
        yield backend_migration
    finally:
        backend_migration._active_generation = saved_active
        backend_migration._previous_generation = saved_previous


def test_singleton_cutover_and_rollback_keep_legacy_drivers(isolated_singleton):
    pytest.importorskip("asyncpg")
    from databases.backends.postgres import PostgresBackend

    assert isolated_singleton.active_generation == 1

    isolated_singleton.commit(2, import_classes=False, probe_drivers=False)
    switched = Database("postgres://localhost/app")
    assert isinstance(switched._backend, PostgresBackend)

    isolated_singleton.rollback()
    assert isolated_singleton.active_generation == 1
    rolled_back = Database("postgres://localhost/app")
    assert isinstance(rolled_back._backend, PostgresBackend)
    # Rollback is in-process state; the same process keeps serving the
    # old alias behavior without any restart.
    assert rolled_back.backend_name == "postgresql+asyncpg"


def test_shipped_catalog_passes_full_validation_when_drivers_present():
    missing = [
        spec.driver
        for spec in DEFAULT_BACKEND_SPECS
        if spec.driver and not driver_module_available(spec.driver)
    ]
    if missing:
        pytest.skip(f"optional drivers not installed: {', '.join(missing)}")

    report = backend_migration.validate()
    assert report.ok, [issue.message for issue in report.errors]
    # A full commit on the shipped catalog must therefore be accepted and
    # the cutover observable; rollback restores the legacy default.
    saved_active = backend_migration._active_generation
    saved_previous = backend_migration._previous_generation
    try:
        backend_migration.commit(2)
        assert backend_migration.active_generation == 2
        backend_migration.rollback()
        assert backend_migration.active_generation == 1
    finally:
        backend_migration._active_generation = saved_active
        backend_migration._previous_generation = saved_previous


# ---------------------------------------------------------------------------
# End-to-end smoke through the normalized URL
# ---------------------------------------------------------------------------


def test_normalized_sqlite_url_runs_queries_end_to_end(tmp_path):
    pytest.importorskip("aiosqlite")
    db_path = tmp_path / "migration_smoke.db"
    url = f"sqlite:///{db_path.as_posix()}?backend_version=2"

    async def scenario():
        database = Database(url)
        assert database.degraded is False
        async with database:
            await database.execute(
                "CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT)"
            )
            await database.execute(
                "INSERT INTO notes (text) VALUES (:text)", {"text": "migration ok"}
            )
            rows = await database.fetch_all("SELECT text FROM notes")
            assert rows[0]["text"] == "migration ok"

    asyncio.run(scenario())
