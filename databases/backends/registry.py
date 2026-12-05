"""
Backend name catalog, URL normalization and transactional backend resolution.

The URL contract is migrating from the bare dialect schemes that the
library historically accepted (``postgresql://``, ``mysql://``,
``sqlite://`` and the ``postgres://`` alias) to explicit
``dialect+driver`` backend names such as ``postgresql+asyncpg://``,
``mysql+aiomysql://`` and ``sqlite+aiosqlite://``.

During the migration window both generations have to keep working:

* legacy schemes and aliases stay registered and resolve to the exact
  backend they always did (no driver is swapped under the caller);
* canonical ``dialect+driver`` names are first-class registry keys;
* an explicit ``backend=...`` argument on :class:`databases.Database`
  overrides the scheme-derived choice, and a missing driver for that
  explicit choice fails loudly with the driver name instead of silently
  falling back to another backend;
* an unknown client generation (``backend_version``) degrades explicitly
  to the known legacy path and is flagged on the resolved plan.

Resolution runs as one staged transaction -- normalize the URL, select
the :class:`BackendSpec`, probe the driver module, import and validate
the backend class -- and only returns a :class:`ResolvedBackend` once
every stage has passed.  Any failure raises a
:class:`BackendResolutionError` subclass that carries the locatable
driver name.

The :class:`BackendMigration` coordinator adds the runtime cutover state
machine: :meth:`BackendMigration.validate` checks the whole catalog,
:meth:`BackendMigration.commit` swaps the active default generation only
after validation succeeds, and :meth:`BackendMigration.rollback`
restores the previous generation in-process, so rolling back never
requires a restart and legacy clients keep resolving.
"""

from __future__ import annotations

import importlib.util
import logging
import typing
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode

from databases.importer import ImportFromStringError, import_from_string
from databases.interfaces import DatabaseBackend

logger = logging.getLogger("databases")

# Generation identifiers for the URL naming migration.
GENERATION_LEGACY = 1
GENERATION_NEW = 2
GENERATION_NAMES: typing.Dict[int, str] = {
    GENERATION_LEGACY: "legacy",
    GENERATION_NEW: "new",
}

# Query parameters that carry migration control data rather than
# database connection options.  They are read for version negotiation
# and removed from the URL handed to the backend (some backends, notably
# the SQLite pool, forward every query parameter to the driver).
MIGRATION_VERSION_KEYS: typing.Tuple[str, ...] = (
    "backend_version",
    "client_version",
    "backend_generation",
)
MIGRATION_QUERY_KEYS: typing.Tuple[str, ...] = MIGRATION_VERSION_KEYS

_GENERATION_WORDS: typing.Dict[str, int] = {
    "1": GENERATION_LEGACY,
    "v1": GENERATION_LEGACY,
    "gen1": GENERATION_LEGACY,
    "legacy": GENERATION_LEGACY,
    "old": GENERATION_LEGACY,
    "previous": GENERATION_LEGACY,
    "2": GENERATION_NEW,
    "v2": GENERATION_NEW,
    "gen2": GENERATION_NEW,
    "new": GENERATION_NEW,
    "current": GENERATION_NEW,
    "canonical": GENERATION_NEW,
}

# Published default scheme for each dialect under each generation.  The
# physical backend behind every entry is the same catalog spec; the map
# only records which name the default path uses after a cutover.
_DEFAULT_SCHEMES: typing.Dict[int, typing.Dict[str, str]] = {
    GENERATION_LEGACY: {
        "postgresql": "postgresql",
        "mysql": "mysql",
        "sqlite": "sqlite",
    },
    GENERATION_NEW: {
        "postgresql": "postgresql+asyncpg",
        "mysql": "mysql+aiomysql",
        "sqlite": "sqlite+aiosqlite",
    },
}


class BackendResolutionError(Exception):
    """Base class for every failure in the resolution transaction.

    ``driver`` is set whenever the failure can be pinned to a driver name,
    so callers (and operators reading the log) can locate the exact
    missing or mismatched driver without re-running the resolution.
    """

    def __init__(
        self,
        message: str,
        *,
        driver: typing.Optional[str] = None,
        backend: typing.Optional[str] = None,
        stage: typing.Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.driver = driver
        self.backend = backend
        self.stage = stage


class UnknownBackendError(BackendResolutionError):
    """No catalog entry matches the requested scheme or backend name."""


class DriverUnavailableError(BackendResolutionError):
    """A selected backend names a driver module that cannot be located."""


class BackendImportError(BackendResolutionError):
    """The backend class could not be imported or is not a backend."""


class BackendMigrationError(BackendResolutionError):
    """A migration cutover/rollback could not be performed safely."""

    def __init__(
        self,
        message: str,
        *,
        report: typing.Optional["MigrationReport"] = None,
        **kwargs: typing.Any,
    ) -> None:
        super().__init__(message, **kwargs)
        self.report = report


@dataclass(frozen=True)
class BackendSpec:
    """One registered backend name and the driver it is built on."""

    name: str
    """Canonical registry key, always the explicit ``dialect+driver`` name."""

    import_path: str
    """``"<module>:<attribute>"`` import string for the backend class."""

    driver: str
    """Top-level driver module to probe (``asyncpg``, ``aiosqlite``, ...)."""

    extra: str
    """pip extra name that installs the driver (for the error hint)."""

    dialect: str
    """SQL dialect family (``postgresql``, ``mysql``, ``sqlite``)."""

    aliases: typing.Tuple[str, ...] = ()
    """Legacy scheme/backend keys that select this same spec."""

    custom: bool = False
    """True for ad-hoc class/import-string selectors, not the catalog."""


@dataclass(frozen=True)
class DriverProbe:
    driver: str
    module: str
    available: bool
    install_hint: str = ""


@dataclass
class ResolvedBackend:
    """The committed result of one resolution transaction."""

    name: str
    """The key that was actually selected (scheme or explicit backend)."""

    canonical_name: str
    """The spec's canonical ``dialect+driver`` name."""

    spec: BackendSpec
    url: typing.Any
    """Normalized :class:`~databases.core.DatabaseURL` for the backend."""

    original_url: str
    backend_cls: typing.Type[DatabaseBackend]
    driver: str
    driver_installed: bool
    via_alias: bool = False
    explicit: bool = False
    degraded: bool = False
    degradation_reason: typing.Optional[str] = None
    client_version: typing.Optional[int] = None
    warnings: typing.List[str] = field(default_factory=list)

    @property
    def driver_name(self) -> str:
        """Locatable driver name, kept as a first-class attribute."""

        return self.driver


@dataclass(frozen=True)
class ValidationIssue:
    level: str
    backend: str
    message: str


@dataclass
class MigrationReport:
    action: str
    generation: int
    ok: bool
    issues: typing.Tuple[ValidationIssue, ...] = ()
    previous_generation: typing.Optional[int] = None
    committed: bool = False

    @property
    def errors(self) -> typing.Tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.level == "error")

    def raise_for_errors(self) -> None:
        if not self.ok:
            details = "; ".join(issue.message for issue in self.errors)
            raise BackendMigrationError(
                f"Migration validation failed for generation {self.generation}: {details}",
                report=self,
            )


# The catalog preserves the exact 0.9.0 selection table (same scheme keys
# -> same backend classes) and adds the explicit canonical names that the
# documentation already uses (``sqlite+aiosqlite://`` etc.).
DEFAULT_BACKEND_SPECS: typing.Tuple[BackendSpec, ...] = (
    BackendSpec(
        name="postgresql+asyncpg",
        import_path="databases.backends.postgres:PostgresBackend",
        driver="asyncpg",
        extra="asyncpg",
        dialect="postgresql",
        aliases=("postgresql", "postgres"),
    ),
    BackendSpec(
        name="postgresql+aiopg",
        import_path="databases.backends.aiopg:AiopgBackend",
        driver="aiopg",
        extra="aiopg",
        dialect="postgresql",
        aliases=(),
    ),
    BackendSpec(
        name="mysql+aiomysql",
        import_path="databases.backends.mysql:MySQLBackend",
        driver="aiomysql",
        extra="aiomysql",
        dialect="mysql",
        aliases=("mysql",),
    ),
    BackendSpec(
        name="mysql+asyncmy",
        import_path="databases.backends.asyncmy:AsyncMyBackend",
        driver="asyncmy",
        extra="asyncmy",
        dialect="mysql",
        aliases=(),
    ),
    BackendSpec(
        name="sqlite+aiosqlite",
        import_path="databases.backends.sqlite:SQLiteBackend",
        driver="aiosqlite",
        extra="aiosqlite",
        dialect="sqlite",
        aliases=("sqlite",),
    ),
)


def driver_module_available(module_name: str) -> bool:
    """Return True if ``module_name`` can be located without importing it."""

    if not module_name:
        return True
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        # A broken finder or a module whose spec raises is treated as
        # unavailable; the subsequent real import produces the precise
        # error when the backend class is loaded.
        return False


def probe_driver(driver: str, *, extra: typing.Optional[str] = None) -> DriverProbe:
    """Probe a driver module and build its install hint."""

    if not driver:
        return DriverProbe(driver="", module="", available=True)
    available = driver_module_available(driver)
    package = extra or driver
    hint = f"install the driver with `pip install databases[{package}]`"
    return DriverProbe(
        driver=driver, module=driver, available=available, install_hint=hint
    )


def parse_generation(
    value: typing.Any,
) -> typing.Tuple[typing.Optional[int], typing.Optional[str]]:
    """Parse a client/backend generation marker.

    Returns ``(generation, unknown_raw)``.  Exactly one of the two is
    non-None when a marker was supplied: a known generation, or the raw
    unrecognized value that triggers explicit degradation.
    """

    if value is None:
        return None, None
    if isinstance(value, bool):
        # bool is an int subclass; a boolean is not a generation marker.
        return None, str(value)
    if isinstance(value, int):
        if value in GENERATION_NAMES:
            return value, None
        return None, str(value)
    text = str(value).strip().lower()
    if not text:
        return None, None
    if text in _GENERATION_WORDS:
        return _GENERATION_WORDS[text], None
    if text.isdigit():
        number = int(text)
        if number in GENERATION_NAMES:
            return number, None
        return None, text
    return None, text


def coerce_generation(value: typing.Any) -> int:
    generation, unknown = parse_generation(value)
    if generation is None:
        raise BackendMigrationError(
            f"Unknown backend generation {value!r}; expected one of "
            f"{sorted(GENERATION_NAMES)} ({', '.join(sorted(_GENERATION_WORDS))}).",
        )
    return generation


def _coerce_url(url: typing.Any) -> typing.Any:
    # Lazy import: databases.core imports this module at package load and
    # DatabaseURL is defined later in core.py.  Resolution always runs after
    # the package finished importing.
    from databases.core import DatabaseURL

    return url if isinstance(url, DatabaseURL) else DatabaseURL(url)


def normalize_database_url(
    url: typing.Any,
    canonical_scheme: typing.Optional[str] = None,
    *,
    strip_migration_options: bool = True,
) -> typing.Any:
    """Normalize a URL for backend construction.

    The scheme is rewritten to ``canonical_scheme`` when given (the
    spec's canonical name), and migration-control query parameters are
    removed.  Connection parameters and credentials are untouched.
    """

    database_url = _coerce_url(url)

    if canonical_scheme and database_url.scheme != canonical_scheme:
        database_url = database_url.replace(scheme=canonical_scheme)

    if strip_migration_options and database_url.components.query:
        pairs = parse_qsl(database_url.components.query, keep_blank_values=True)
        kept = [(key, val) for key, val in pairs if key not in MIGRATION_QUERY_KEYS]
        if len(kept) != len(pairs):
            database_url = database_url.replace(query=urlencode(kept))

    return database_url


class BackendMigration:
    """Catalog plus the transactional cutover state for default naming.

    The catalog itself is immutable and always contains every generation's
    names, so old and new clients coexist for the whole migration window.
    Only :attr:`active_generation` -- the policy used for the published
    default scheme and for unversioned callers -- moves, and it moves via
    validate-then-commit or rollback.
    """

    def __init__(
        self,
        specs: typing.Sequence[BackendSpec] = DEFAULT_BACKEND_SPECS,
        *,
        active_generation: int = GENERATION_LEGACY,
    ) -> None:
        self._specs: typing.Tuple[BackendSpec, ...] = tuple(specs)
        self._key_index: typing.Dict[str, BackendSpec] = {}
        for spec in self._specs:
            self._key_index[spec.name] = spec
            for alias in spec.aliases:
                existing = self._key_index.get(alias)
                if existing is not None and existing is not spec:
                    raise ValueError(
                        f"Backend name {alias!r} is claimed by both "
                        f"{existing.name!r} and {spec.name!r}"
                    )
                self._key_index[alias] = spec
        if active_generation not in GENERATION_NAMES:
            raise ValueError(f"Unknown active generation {active_generation!r}")
        self._active_generation = active_generation
        self._previous_generation: typing.Optional[int] = None

    @property
    def specs(self) -> typing.Tuple[BackendSpec, ...]:
        return self._specs

    @property
    def active_generation(self) -> int:
        return self._active_generation

    @property
    def active_name(self) -> str:
        return GENERATION_NAMES[self._active_generation]

    def keys(self) -> typing.Tuple[str, ...]:
        return tuple(self._key_index.keys())

    def find_spec(self, key: str) -> typing.Optional[BackendSpec]:
        return self._key_index.get(key)

    def supported_backend_map(self) -> typing.Dict[str, str]:
        """Return the ``SUPPORTED_BACKENDS``-style key -> import path map."""

        return {key: spec.import_path for key, spec in self._key_index.items()}

    def default_scheme(
        self, dialect: str, *, generation: typing.Optional[int] = None
    ) -> str:
        generation = self._active_generation if generation is None else generation
        try:
            return _DEFAULT_SCHEMES[generation][dialect]
        except KeyError:
            raise UnknownBackendError(
                f"No default backend scheme for dialect {dialect!r} "
                f"in generation {generation}.",
                backend=dialect,
                stage="normalize",
            ) from None

    def validate(
        self,
        *,
        import_classes: bool = True,
        probe_drivers: bool = True,
    ) -> MigrationReport:
        """Check every catalog entry: well-formed path, driver present,
        backend class importable and a :class:`DatabaseBackend` subclass."""

        issues: typing.List[ValidationIssue] = []
        for spec in self._specs:
            module_str, _, attr_str = spec.import_path.partition(":")
            if not module_str or not attr_str:
                issues.append(
                    ValidationIssue(
                        "error",
                        spec.name,
                        f"malformed import path {spec.import_path!r}",
                    )
                )
                continue

            if (
                probe_drivers
                and spec.driver
                and not driver_module_available(spec.driver)
            ):
                probe = probe_driver(spec.driver, extra=spec.extra)
                issues.append(
                    ValidationIssue(
                        "error",
                        spec.name,
                        f"driver {spec.driver!r} is not importable; {probe.install_hint}",
                    )
                )

            if import_classes:
                try:
                    backend_cls = import_from_string(spec.import_path)
                except Exception as exc:  # noqa: BLE001 - report every catalog entry
                    issues.append(
                        ValidationIssue(
                            "error",
                            spec.name,
                            f"backend class cannot be imported: {exc}",
                        )
                    )
                else:
                    if not (
                        isinstance(backend_cls, type)
                        and issubclass(backend_cls, DatabaseBackend)
                    ):
                        issues.append(
                            ValidationIssue(
                                "error",
                                spec.name,
                                f"{spec.import_path!r} is not a DatabaseBackend subclass",
                            )
                        )

        return MigrationReport(
            action="validate",
            generation=self._active_generation,
            ok=not any(issue.level == "error" for issue in issues),
            issues=tuple(issues),
        )

    def commit(
        self,
        generation: typing.Union[int, str],
        *,
        import_classes: bool = True,
        probe_drivers: bool = True,
    ) -> MigrationReport:
        """Validate the catalog for ``generation`` and switch the default.

        The active generation is swapped only when validation reports no
        errors, so a broken new path can never become the default.  The
        swap itself is a single attribute assignment and takes effect
        for every subsequent resolution in this process.
        """

        target = coerce_generation(generation)
        report = self.validate(
            import_classes=import_classes, probe_drivers=probe_drivers
        )
        report.action = "commit"
        report.generation = target
        report.previous_generation = self._active_generation

        if not report.ok:
            details = "; ".join(issue.message for issue in report.errors)
            raise BackendMigrationError(
                f"Refusing to switch the default backend naming to generation "
                f"{target} ({GENERATION_NAMES[target]}): validation failed: {details}. "
                f"The active generation stays {self._active_generation} "
                f"({GENERATION_NAMES[self._active_generation]}).",
                report=report,
                stage="commit",
            )

        self._previous_generation = self._active_generation
        self._active_generation = target
        report.committed = True
        logger.info(
            "Backend naming default switched to generation %s (%s); "
            "previous generation %s remains available via legacy aliases.",
            target,
            GENERATION_NAMES[target],
            GENERATION_NAMES[self._previous_generation],
        )
        return report

    def rollback(self) -> MigrationReport:
        """Restore the generation active before the last commit.

        Pure in-process state: no restart, no config rewrite.  Legacy
        scheme keys are catalog entries in every generation, so old
        clients keep working immediately after rollback.
        """

        target = (
            self._previous_generation
            if self._previous_generation is not None
            else GENERATION_LEGACY
        )
        previous = self._active_generation
        self._active_generation = target
        self._previous_generation = None
        report = MigrationReport(
            action="rollback",
            generation=target,
            ok=True,
            previous_generation=previous,
            committed=True,
        )
        logger.info(
            "Backend naming rolled back from generation %s (%s) to %s (%s); "
            "legacy URL schemes remain fully supported.",
            previous,
            GENERATION_NAMES[previous],
            target,
            GENERATION_NAMES[target],
        )
        return report

    def resolve(
        self,
        url: typing.Any,
        *,
        backend: typing.Any = None,
        backend_version: typing.Union[int, str, None] = None,
        client_version: typing.Union[int, str, None] = None,
        probe: bool = True,
    ) -> ResolvedBackend:
        return resolve_database_backend(
            url,
            backend=backend,
            backend_version=backend_version,
            client_version=client_version,
            registry=self,
            probe=probe,
        )


# Process-wide coordinator used by :class:`databases.Database`.  Tests can
# pass their own :class:`BackendMigration` to the resolver or replace
# ``databases.core.backend_migration`` via monkeypatch.
backend_migration = BackendMigration()


def _first_option(url: typing.Any, keys: typing.Tuple[str, ...]) -> typing.Any:
    options = getattr(url, "options", {}) or {}
    for key in keys:
        if key in options:
            return options[key]
    return None


def _select_from_url(
    url: typing.Any, registry: BackendMigration
) -> typing.Tuple[BackendSpec, str, bool]:
    scheme = url.scheme or ""
    spec = registry.find_spec(scheme)
    if spec is not None:
        return spec, scheme, scheme != spec.name

    if "+" in scheme:
        dialect, driver = scheme.split("+", 1)
        registered = [
            key
            for key in registry.keys()
            if key.startswith(dialect + "+") or key == dialect
        ]
        raise UnknownBackendError(
            f"No registered backend for URL scheme {scheme!r}: the named driver "
            f"{driver!r} has no backend in this catalog. Refusing to silently use "
            f"the {dialect!r} default driver instead. "
            f"Registered {dialect!r} schemes: {', '.join(registered) or 'none'}.",
            driver=driver or None,
            backend=scheme,
            stage="normalize",
        )

    raise UnknownBackendError(
        f"Unsupported database URL scheme {scheme!r}. "
        f"Supported schemes: {', '.join(registry.keys())}.",
        backend=scheme or None,
        stage="normalize",
    )


def _synthetic_spec(name: str, import_path: str, *, driver: str = "") -> BackendSpec:
    dialect = name.split("+", 1)[0] if "+" in name else ""
    return BackendSpec(
        name=name,
        import_path=import_path,
        driver=driver,
        extra="",
        dialect=dialect,
        custom=True,
    )


def _select_explicit_backend(
    backend: typing.Any, registry: BackendMigration
) -> typing.Tuple[BackendSpec, str, typing.Optional[typing.Type[DatabaseBackend]]]:
    """Resolve an explicit ``backend=`` selector.

    Returns ``(spec, selected_key, backend_cls_or_None)``.  Registry keys
    and scheme names go through the catalog (driver probing applies);
    classes and ``module:attr`` import strings are loaded directly.
    """

    if isinstance(backend, BackendSpec):
        return backend, backend.name, None

    if isinstance(backend, ResolvedBackend):
        return backend.spec, backend.name, backend.backend_cls

    if isinstance(backend, type):
        if not issubclass(backend, DatabaseBackend):
            raise BackendResolutionError(
                f"Explicit backend {backend!r} is not a DatabaseBackend subclass.",
                backend=getattr(backend, "__name__", str(backend)),
                stage="select",
            )
        spec = _synthetic_spec(
            f"{backend.__module__}:{backend.__name__}",
            f"{backend.__module__}:{backend.__name__}",
        )
        return spec, spec.name, backend

    if isinstance(backend, str):
        text = backend.strip()
        if not text:
            raise BackendResolutionError(
                "Explicit backend name is empty.", stage="select"
            )

        found_spec = registry.find_spec(text)
        if found_spec is not None:
            return found_spec, text, None

        if ":" in text:
            # Import string form; the class is loaded by the shared
            # import stage so missing drivers are reported by name.
            spec = _synthetic_spec(text, text)
            return spec, text, None

        raise UnknownBackendError(
            f"Explicit backend {text!r} is not a registered backend name. "
            f"Registered names: {', '.join(registry.keys())}.",
            backend=text,
            stage="select",
        )

    raise BackendResolutionError(
        f"Unsupported backend selector type {type(backend).__name__}: {backend!r}. "
        "Expected a registry name, a 'module:Attribute' import string, "
        "a DatabaseBackend subclass or a BackendSpec.",
        stage="select",
    )


def _load_backend_class(spec: BackendSpec) -> typing.Type[DatabaseBackend]:
    module_str, _, _ = spec.import_path.partition(":")
    try:
        backend_cls = import_from_string(spec.import_path)
    except ImportFromStringError as exc:
        raise BackendImportError(
            str(exc), driver=spec.driver or None, backend=spec.name, stage="import"
        ) from exc
    except ImportError as exc:
        # import_from_string lets the original ImportError propagate when
        # the failing module is a dependency of the backend module (for
        # example `import asyncpg` inside databases.backends.postgres).
        missing_driver = getattr(exc, "name", None)
        if missing_driver and missing_driver != module_str:
            probe = probe_driver(missing_driver)
            raise DriverUnavailableError(
                f"Backend {spec.name!r} cannot be constructed because its driver "
                f"{missing_driver!r} is missing ({exc}). {probe.install_hint}.",
                driver=missing_driver,
                backend=spec.name,
                stage="import",
            ) from exc
        raise BackendImportError(
            f"Could not import backend {spec.name!r} from {spec.import_path}: {exc}",
            driver=spec.driver or None,
            backend=spec.name,
            stage="import",
        ) from exc

    if not (isinstance(backend_cls, type) and issubclass(backend_cls, DatabaseBackend)):
        raise BackendImportError(
            f"Backend import string {spec.import_path!r} did not resolve to a "
            f"DatabaseBackend subclass (got {backend_cls!r}).",
            driver=spec.driver or None,
            backend=spec.name,
            stage="import",
        )
    return backend_cls


def resolve_database_backend(
    url: typing.Any,
    backend: typing.Any = None,
    *,
    backend_version: typing.Union[int, str, None] = None,
    client_version: typing.Union[int, str, None] = None,
    registry: typing.Optional[BackendMigration] = None,
    probe: bool = True,
) -> ResolvedBackend:
    """Run the full resolution transaction and return the committed plan.

    Stages, in order:

    1. coerce/parse the URL and negotiate the client generation;
    2. select the spec -- an explicit ``backend`` always wins over the
       scheme/alias derived from the URL;
    3. probe the spec's driver module;
    4. import and validate the backend class;
    5. normalize the URL (canonical scheme, migration keys removed).

    The plan is only returned after all stages pass.  On failure a
    :class:`BackendResolutionError` (with the driver name where one is
    involved) is raised and no global registry state is modified.
    """

    migration = registry if registry is not None else backend_migration
    database_url = _coerce_url(url)

    version_value = backend_version if backend_version is not None else client_version
    if version_value is None:
        version_value = _first_option(database_url, MIGRATION_VERSION_KEYS)
    generation, unknown_version = parse_generation(version_value)

    degraded = False
    degradation_reason: typing.Optional[str] = None
    warnings: typing.List[str] = []
    if unknown_version is not None:
        # Unknown generation: explicit, logged degradation onto the known
        # legacy path rather than rejecting the URL or guessing a driver.
        degraded = True
        degradation_reason = f"unknown_client_version:{unknown_version}"
        message = (
            f"Unknown backend generation marker {unknown_version!r}; degrading "
            f"to the known legacy naming path (generation "
            f"{migration.active_generation})."
        )
        logger.warning(message)
        warnings.append(message)
        generation = migration.active_generation

    explicit = backend is not None
    backend_cls: typing.Optional[typing.Type[DatabaseBackend]] = None
    selected_key: typing.Optional[str] = None
    via_alias = False

    if explicit:
        spec, selected_key, backend_cls = _select_explicit_backend(backend, migration)
        via_alias = selected_key != spec.name
    else:
        spec, selected_key, via_alias = _select_from_url(database_url, migration)

    driver_installed = True
    if spec.driver:
        probe_result = probe_driver(spec.driver, extra=spec.extra)
        driver_installed = probe_result.available
        if probe and not probe_result.available:
            raise DriverUnavailableError(
                f"Backend {spec.name!r} requires driver {spec.driver!r}, which is "
                f"not installed or not importable (module {probe_result.module!r} "
                f"was not found). {probe_result.install_hint}. "
                "The URL/alias was not redirected to another driver.",
                driver=spec.driver,
                backend=spec.name,
                stage="probe",
            )

    if backend_cls is None:
        backend_cls = _load_backend_class(spec)

    normalized_url = normalize_database_url(database_url, canonical_scheme=spec.name)

    return ResolvedBackend(
        name=selected_key or spec.name,
        canonical_name=spec.name,
        spec=spec,
        url=normalized_url,
        original_url=str(database_url),
        backend_cls=backend_cls,
        driver=spec.driver,
        driver_installed=driver_installed,
        via_alias=via_alias,
        explicit=explicit,
        degraded=degraded,
        degradation_reason=degradation_reason,
        client_version=generation,
        warnings=warnings,
    )
