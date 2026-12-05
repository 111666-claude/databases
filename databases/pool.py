"""
Ownership tickets and bounded acquisition coordination.

Every physical checkout performed through :class:`databases.core.Connection`
is minted an :class:`OwnershipTicket`.  A ticket is the single owner of one
acquired :class:`~databases.interfaces.ConnectionBackend` and records:

* the backend instance that produced the connection (identity check);
* the event loop in which the acquisition ran (affinity check);
* one of the three terminal acquisition outcomes --
  :data:`TicketState.SUCCESS`, :data:`TicketState.FAILED` or
  :data:`TicketState.CANCELLED`;
* whether the leased connection was returned to the pool or evicted because
  it was disconnected.

The :class:`OwnershipPool` coordinator additionally provides:

* a bounded number of concurrent checkouts (``pool_size``), so concurrency and
  resource usage stay within the configured limit;
* an independent per-waiter acquire timeout (``acquire_timeout``): a timeout
  or cancellation settles only that waiter's ticket and always returns the
  concurrency permit, never touching other waiters;
* idempotent settlement: a ticket is released or evicted at most once, and a
  disconnected connection is expelled through the backend's eviction hook
  instead of being returned and released repeatedly.

The module creates no background tasks of its own: every driver call it starts
is awaited to settlement before the acquisition call returns or raises, so
cancellation or shutdown can never leave background reads/writes behind.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import itertools
import logging
import time
import typing

from databases.interfaces import ConnectionBackend, DatabaseBackend

logger = logging.getLogger("databases.pool")

__all__ = [
    "TicketState",
    "OwnershipTicket",
    "OwnershipPool",
    "PoolError",
    "OwnershipError",
    "OwnershipAffinityError",
    # Conventional aliases for the same ownership-ticket contract.
    "TicketOutcome",
    "TicketStatus",
    "AcquireTicket",
    "ConnectionLease",
    "ConnectionOwnershipPool",
]


class TicketState:
    """Terminal states of an acquisition attempt.

    ``SUCCESS`` means the ownership ticket was established and the connection
    was handed to its owner; ``FAILED`` means acquisition, validation or the
    wait timed out / errored; ``CANCELLED`` means the waiting caller was
    cancelled.  ``PENDING`` is the transient state before a terminal outcome.
    """

    PENDING = "pending"

    SUCCESS = "success"
    SUCCEEDED = "success"

    FAILURE = "failed"
    FAILED = "failed"

    CANCELLED = "cancelled"
    CANCELED = "cancelled"

    TERMINAL = frozenset({SUCCESS, FAILED, CANCELLED})


class PoolError(RuntimeError):
    """Base class for ownership-pool coordination errors."""


class OwnershipError(PoolError):
    """A ticket could not be settled because ownership is inconsistent."""


class OwnershipAffinityError(OwnershipError):
    """A ticket's connection belongs to a different backend or event loop."""


def _is_timeout_exc(exc: BaseException) -> bool:
    # asyncio.TimeoutError is an alias of the builtin TimeoutError on
    # Python 3.11+; catching both keeps the module working on 3.8-3.10 too.
    return isinstance(exc, (asyncio.TimeoutError, TimeoutError))


class OwnershipTicket:
    """
    The ownership record for a single ``acquire``.

    A ticket is a plain state object (no loop-bound primitives), so it can be
    inspected from any loop after the acquisition has settled.  The state
    machine is driven exclusively by :class:`OwnershipPool` and is safe under
    the single-threaded asyncio event loop.
    """

    def __init__(
        self,
        seq: int,
        *,
        backend: typing.Optional[DatabaseBackend],
        loop: typing.Optional[asyncio.AbstractEventLoop],
        timeout: typing.Optional[float] = None,
    ) -> None:
        self.seq = seq
        #: Monotonic ticket identifier, also exposed as ``id``.
        self.id = seq

        #: The backend that owns the acquired connection (identity).
        self.backend = backend
        #: The event loop in which the ticket was minted (affinity).
        self.loop = loop

        #: Per-waiter timeout budget in seconds (``None`` = no timeout).
        self.timeout = timeout

        self.state: str = TicketState.PENDING
        #: The ConnectionBackend leased by this ticket, once acquired.
        self.connection: typing.Optional[ConnectionBackend] = None

        #: Terminal error for FAILED tickets.
        self.error: typing.Optional[BaseException] = None
        #: Set when the waiter hit its acquire timeout.
        self.timed_out = False
        #: Set when the waiter was cancelled (as opposed to failing).
        self.cancelled = False

        self.created_at = time.monotonic()
        self.settled_at: typing.Optional[float] = None

        #: Settlement bookkeeping.  ``settled`` flips once; ``released`` and
        #: ``evicted`` are the two mutually exclusive hand-back outcomes.
        self.settled = False
        self.released = False
        self.evicted = False
        self.broken = False
        self.loop_mismatch = False

        #: Number of driver ``release`` / eviction actions performed for this
        #: ticket (must stay at most one settlement action).
        self.release_actions = 0

        #: The tracked driver acquire task, cleared once it has settled.
        self.driver_task: typing.Optional["asyncio.Task[None]"] = None

    # -- state predicates -------------------------------------------------

    @property
    def is_terminal(self) -> bool:
        return self.state in TicketState.TERMINAL

    @property
    def is_success(self) -> bool:
        return self.state == TicketState.SUCCESS

    @property
    def is_succeeded(self) -> bool:
        return self.is_success

    @property
    def is_failed(self) -> bool:
        return self.state == TicketState.FAILED

    @property
    def is_cancelled(self) -> bool:
        return self.state == TicketState.CANCELLED

    @property
    def active(self) -> bool:
        """True while the ticket holds a leased connection."""

        return self.is_success and not self.settled

    # -- transitions ------------------------------------------------------

    def mark_success(self, connection: ConnectionBackend) -> None:
        self.connection = connection
        self.state = TicketState.SUCCESS
        self.settled_at = time.monotonic()

    def mark_failed(self, error: BaseException, *, timed_out: bool = False) -> None:
        self.state = TicketState.FAILED
        self.error = error
        self.timed_out = timed_out or _is_timeout_exc(error)
        self.settled_at = time.monotonic()

    def mark_cancelled(self, error: typing.Optional[BaseException] = None) -> None:
        self.state = TicketState.CANCELLED
        self.cancelled = True
        if error is not None:
            self.error = error
        self.settled_at = time.monotonic()

    def mark_broken(self, error: typing.Optional[BaseException] = None) -> None:
        """Flag the leased connection as disconnected/unusable."""

        self.broken = True
        if error is not None and self.error is None:
            self.error = error

    def mark_released(self) -> None:
        self.settled = True
        self.released = True
        self.release_actions += 1

    def mark_evicted(self) -> None:
        self.settled = True
        self.evicted = True
        self.release_actions += 1

    # -- affinity validation --------------------------------------------

    def matches_owner(
        self,
        backend: typing.Optional[DatabaseBackend] = None,
        loop: typing.Optional[asyncio.AbstractEventLoop] = None,
    ) -> bool:
        if (
            backend is not None
            and self.backend is not None
            and backend is not self.backend
        ):
            return False
        if loop is not None and self.loop is not None and loop is not self.loop:
            return False
        return True

    def validate_affinity(
        self,
        backend: typing.Optional[DatabaseBackend] = None,
        loop: typing.Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        """Raise :class:`OwnershipAffinityError` on a backend/loop mismatch."""

        if (
            backend is not None
            and self.backend is not None
            and backend is not self.backend
        ):
            raise OwnershipAffinityError(
                "Ownership ticket %s belongs to a different backend "
                "(expected %r, got %r); the connection must not be reused."
                % (self.seq, self.backend, backend)
            )
        if loop is not None and self.loop is not None and loop is not self.loop:
            self.loop_mismatch = True
            raise OwnershipAffinityError(
                "Ownership ticket %s was acquired on event loop %r but is "
                "used on loop %r; the connection is bound to its original "
                "loop and must be evicted." % (self.seq, self.loop, loop)
            )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            "OwnershipTicket(seq=%r, state=%r, released=%r, evicted=%r, "
            "timed_out=%r)"
            % (
                self.seq,
                self.state,
                self.released,
                self.evicted,
                self.timed_out,
            )
        )


class OwnershipPool:
    """
    Coordinates ownership tickets and bounded checkout for one ``Database``.

    The pool is intentionally backend-agnostic: it drives the standard
    :class:`ConnectionBackend` ``acquire`` / ``release`` / optional
    ``force_close`` interface and never imports a concrete driver.
    """

    def __init__(
        self,
        *,
        max_connections: typing.Optional[int] = None,
        acquire_timeout: typing.Optional[float] = None,
        history_size: int = 512,
        name: typing.Optional[str] = None,
    ) -> None:
        if max_connections is not None and int(max_connections) <= 0:
            raise ValueError("max_connections must be a positive integer or None")
        if acquire_timeout is not None and float(acquire_timeout) <= 0:
            raise ValueError("acquire_timeout must be a positive number or None")

        self.name = name or "database-pool"
        self.max_connections: typing.Optional[int] = (
            int(max_connections) if max_connections is not None else None
        )
        self.acquire_timeout: typing.Optional[float] = (
            float(acquire_timeout) if acquire_timeout is not None else None
        )
        self.history_size = int(history_size) if history_size > 0 else 0

        self._seq = itertools.count(1)
        self._semaphore: typing.Optional[asyncio.Semaphore] = None

        #: Terminal tickets, newest last, bounded so repeated runs cannot
        #: accumulate unbounded history.  The current lease is also reachable
        #: from its :class:`OwnershipTicket` owner.
        self._history: "collections.deque[OwnershipTicket]" = collections.deque(
            maxlen=self.history_size or None
        )
        #: Tickets currently holding a leased connection (bounded by
        #: ``max_connections`` when configured).
        self._active: typing.Set[OwnershipTicket] = set()

        self.success_count = 0
        self.failure_count = 0
        self.cancelled_count = 0
        self.timeout_count = 0

    # -- observability ----------------------------------------------------

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def history(self) -> typing.Tuple[OwnershipTicket, ...]:
        return tuple(self._history)

    @property
    def tickets(self) -> typing.Tuple[OwnershipTicket, ...]:
        # Convenience alias used by callers that think of the ledger as the
        # pool's ticket collection.
        return self.history

    @property
    def last_ticket(self) -> typing.Optional[OwnershipTicket]:
        return self._history[-1] if self._history else None

    @property
    def counts(self) -> typing.Dict[str, int]:
        return {
            TicketState.SUCCESS: self.success_count,
            TicketState.FAILED: self.failure_count,
            TicketState.CANCELLED: self.cancelled_count,
            "timeout": self.timeout_count,
            "active": self.active_count,
        }

    def terminal_states(self) -> typing.Dict[str, typing.List[int]]:
        """Return the ticket ids observed in each terminal state.

        This is the verifiable terminal-state ledger intended for diagnostics
        and tests; it only retains the bounded history window.
        """

        result: typing.Dict[str, typing.List[int]] = {
            TicketState.SUCCESS: [],
            TicketState.FAILED: [],
            TicketState.CANCELLED: [],
        }
        for ticket in self._history:
            bucket = result.get(ticket.state)
            if bucket is not None:
                bucket.append(ticket.seq)
        return result

    def reset_stats(self) -> None:
        """Clear the bounded ledger and counters (used by tests/rotation)."""

        self._history.clear()
        self._active.clear()
        self.success_count = 0
        self.failure_count = 0
        self.cancelled_count = 0
        self.timeout_count = 0

    # -- concurrency limit ------------------------------------------------

    def _get_semaphore(self) -> typing.Optional[asyncio.Semaphore]:
        # Lazily created inside a running loop so constructing the Database
        # (often at import / app-build time, without a running loop) stays
        # side-effect free.  A None bound means no core-level limit: the
        # driver pools enforce their own capacity.
        if self.max_connections is None:
            return None
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(self.max_connections)
        return self._semaphore

    async def _acquire_permit(
        self, ticket: OwnershipTicket, timeout: typing.Optional[float]
    ) -> None:
        semaphore = self._get_semaphore()
        if semaphore is None:
            # No core concurrency cap; the per-waiter timeout still bounds
            # the driver acquisition phase elsewhere if configured.
            if timeout is not None:
                await asyncio.sleep(0)
            return
        if timeout is None:
            await semaphore.acquire()
            return
        # wait_for cancels only this waiter's semaphore acquisition on
        # timeout; the semaphore's other waiters and held permits are
        # untouched.
        await asyncio.wait_for(semaphore.acquire(), timeout=timeout)

    def _release_permit(self) -> None:
        if self._semaphore is not None and self.max_connections is not None:
            try:
                self._semaphore.release()
            except ValueError:
                # Defensive: a permit release without a matching acquire would
                # indicate a bookkeeping bug; never let it mask the original
                # acquisition error.
                logger.warning("Ownership pool %s released an extra permit", self.name)

    # -- acquisition ------------------------------------------------------

    async def acquire(
        self,
        connection: typing.Optional[ConnectionBackend] = None,
        *,
        backend: typing.Optional[DatabaseBackend] = None,
        owner_backend: typing.Optional[DatabaseBackend] = None,
        timeout: typing.Optional[float] = None,
    ) -> OwnershipTicket:
        """
        Mint a ticket, take a concurrency permit and acquire the backend
        connection.

        ``connection`` is the :class:`ConnectionBackend` owned by a core
        ``Connection``; when omitted a fresh one is created from ``backend``
        (or ``owner_backend``).  The effective timeout is the explicit
        argument, then the pool default.
        """

        loop = asyncio.get_running_loop()
        owner = owner_backend if owner_backend is not None else backend
        if connection is None:
            if owner is None:
                raise PoolError(
                    "OwnershipPool.acquire requires a ConnectionBackend or a "
                    "owner DatabaseBackend"
                )
            connection = owner.connection()

        effective_timeout = timeout if timeout is not None else self.acquire_timeout
        ticket = OwnershipTicket(
            next(self._seq),
            backend=owner,
            loop=loop,
            timeout=effective_timeout,
        )

        permit_held = False
        try:
            await self._acquire_permit(ticket, effective_timeout)
            permit_held = True

            await self._acquire_driver_connection(connection, ticket, effective_timeout)

            ticket.mark_success(connection)
            self._active.add(ticket)
            self.success_count += 1
            self._history.append(ticket)
            return ticket
        except asyncio.CancelledError as exc:
            # The caller's task was cancelled (a timeout is delivered as
            # TimeoutError by wait_for, not as CancelledError here).
            await self._settle_failed_acquisition(ticket, connection)
            ticket.mark_cancelled(exc)
            self.cancelled_count += 1
            self._history.append(ticket)
            if permit_held:
                self._release_permit()
            self._attach_ticket(exc, ticket)
            raise
        except BaseException as exc:
            await self._settle_failed_acquisition(ticket, connection)
            if _is_timeout_exc(exc):
                ticket.mark_failed(exc, timed_out=True)
                self.timeout_count += 1
            else:
                ticket.mark_failed(exc)
            self.failure_count += 1
            self._history.append(ticket)
            if permit_held:
                self._release_permit()
            self._attach_ticket(exc, ticket)
            raise

    @staticmethod
    def _attach_ticket(exc: BaseException, ticket: OwnershipTicket) -> None:
        # Let the core Connection retain the terminal ticket even when the
        # acquisition raised.  Best-effort: some builtin exception types may
        # reject arbitrary attributes.
        with contextlib.suppress(Exception):
            setattr(exc, "ownership_ticket", ticket)

    async def _acquire_driver_connection(
        self,
        connection: ConnectionBackend,
        ticket: OwnershipTicket,
        timeout: typing.Optional[float],
    ) -> None:
        """
        Run ``connection.acquire()`` as a tracked task and wait for it.

        The driver call is shielded so an outer cancellation/timeout does not
        abandon the in-flight checkout: the task is always awaited to
        settlement and any connection it obtained is handed back or evicted by
        :meth:`_settle_interrupted_driver`.  No task is left running.
        """

        driver_task = asyncio.ensure_future(connection.acquire())
        ticket.driver_task = driver_task
        try:
            if timeout is None:
                await asyncio.shield(driver_task)
            else:
                await asyncio.wait_for(asyncio.shield(driver_task), timeout=timeout)
        except asyncio.CancelledError:
            # Cancellation of the waiting caller.  Settle the driver call
            # before letting the cancellation propagate.
            await self._settle_interrupted_driver(
                driver_task, connection, ticket, cancelled=True
            )
            raise
        except BaseException as exc:
            if _is_timeout_exc(exc):
                await self._settle_interrupted_driver(
                    driver_task, connection, ticket, cancelled=False, timed_out=True
                )
            # If the driver task itself failed, shield already propagated its
            # exception; nothing to settle beyond ensuring the task is done.
            if not driver_task.done():
                with contextlib.suppress(BaseException):
                    await driver_task
            ticket.driver_task = None
            raise
        else:
            if driver_task.cancelled():
                raise asyncio.CancelledError()
            driver_exc = driver_task.exception()
            if driver_exc is not None:
                raise driver_exc
            ticket.driver_task = None

    async def _settle_interrupted_driver(
        self,
        driver_task: "asyncio.Task[None]",
        connection: ConnectionBackend,
        ticket: OwnershipTicket,
        *,
        cancelled: bool,
        timed_out: bool = False,
    ) -> None:
        """
        Clean up a driver acquire whose waiter was interrupted.

        If the driver acquire nevertheless succeeded, the physical connection
        is owned by this ticket and must be returned (or evicted) exactly
        once so no checkout/permission leaks.
        """

        if not driver_task.done():
            with contextlib.suppress(BaseException):
                await driver_task

        ticket.driver_task = None
        if driver_task.cancelled():
            return

        driver_exc: typing.Optional[BaseException] = None
        with contextlib.suppress(BaseException):
            driver_exc = driver_task.exception()
        if driver_exc is not None:
            # The driver acquire failed; the backend ConnectionBackend has no
            # checked-out physical connection in that case.
            return

        # The acquire completed successfully despite the interrupted wait:
        # settle the freshly acquired connection immediately.
        ticket.connection = connection
        ticket.broken = timed_out or ticket.broken
        with contextlib.suppress(Exception):
            await self._settle_connection(connection, ticket, broken=ticket.broken)

    async def _settle_failed_acquisition(
        self, ticket: OwnershipTicket, connection: ConnectionBackend
    ) -> None:
        """Best-effort cleanup after an acquisition attempt failed.

        Covers the narrow window where the driver acquire produced a
        connection but the ticket never reached SUCCESS (e.g. validation or
        interrupted-wait cleanup already handled elsewhere).
        """

        task = ticket.driver_task
        if task is not None and not task.done():
            with contextlib.suppress(BaseException):
                await task
            ticket.driver_task = None
        if task is not None and task.done() and not task.cancelled():
            with contextlib.suppress(BaseException):
                if task.exception() is None and not ticket.settled:
                    ticket.connection = connection
                    with contextlib.suppress(Exception):
                        await self._settle_connection(
                            connection, ticket, broken=ticket.broken
                        )

    # -- settlement (release / evict) ------------------------------------

    async def release(
        self,
        ticket: typing.Optional[OwnershipTicket],
        connection: typing.Optional[ConnectionBackend] = None,
        *,
        broken: bool = False,
        owner_backend: typing.Optional[DatabaseBackend] = None,
    ) -> None:
        """
        Settle a successful ticket: return its connection to the pool, or
        evict it when disconnected/broken.

        Idempotent: a ticket already settled (released or evicted) is a
        no-op, which guarantees a disconnected connection is never released
        twice.  The concurrency permit is always returned exactly once.
        """

        if ticket is None:
            return
        if ticket.settled:
            return

        if connection is None:
            connection = ticket.connection
        assert connection is not None, "OwnershipTicket has no connection to settle"

        current_loop = asyncio.get_running_loop()
        mismatch = not ticket.matches_owner(backend=owner_backend, loop=current_loop)
        if mismatch:
            # The ticket's backend/loop ownership does not match the caller.
            # Never hand a cross-loop connection back to a loop-bound pool:
            # expel it through the eviction hook instead.
            ticket.loop_mismatch = (
                ticket.loop is not None and ticket.loop is not current_loop
            )
            logger.warning(
                "Settling ownership ticket %s across backend/loop mismatch; "
                "evicting the connection instead of returning it",
                ticket.seq,
            )
            broken = True

        ticket.broken = ticket.broken or broken or mismatch

        try:
            await self._settle_connection(connection, ticket, broken=ticket.broken)
        finally:
            if ticket in self._active:
                self._active.discard(ticket)
            self._release_permit()

    async def _settle_connection(
        self,
        connection: ConnectionBackend,
        ticket: OwnershipTicket,
        *,
        broken: bool,
    ) -> None:
        """Perform the single release-or-evict action for a ticket."""

        if ticket.settled:
            return

        if broken:
            await self._evict_connection(connection, ticket)
            ticket.mark_evicted()
            return

        try:
            # Shield the hand-back so a caller cancellation cannot interrupt
            # the connection reaching the pool.
            await asyncio.shield(connection.release())
            ticket.mark_released()
        except BaseException as exc:
            # The return failed -- typically because the driver connection
            # is gone.  Expel it exactly once and record the failure.  The
            # settlement error is re-raised so callers keep the same error
            # semantics as a direct ``release()`` call; the core Connection
            # suppresses it when another exception is already active.
            logger.debug(
                "Releasing ticket %s failed (%r); evicting the connection",
                ticket.seq,
                exc,
            )
            ticket.mark_broken(exc)
            with contextlib.suppress(Exception):
                await self._evict_connection(connection, ticket)
            if not ticket.evicted:
                # Eviction hook was unavailable/failed; mark settled anyway so
                # no second release can be attempted.
                ticket.mark_evicted()
            raise

    async def _evict_connection(
        self, connection: ConnectionBackend, ticket: OwnershipTicket
    ) -> None:
        """
        Remove a disconnected connection from its pool.

        Prefers the backend's explicit ``force_close`` eviction hook (added to
        the interface and implemented by every bundled backend); falls back to
        any conventionally named close/evict hook, and finally to the
        interface default (which may release).  Every path is best-effort and
        never raises into the settlement caller.
        """

        evictor = getattr(connection, "force_close", None)
        if evictor is None:
            for hook_name in ("evict", "discard", "close_connection", "close"):
                evictor = getattr(connection, hook_name, None)
                if callable(evictor):
                    break
                evictor = None
        if evictor is None:
            # Last resort: the interface contract's default is release().
            evictor = connection.release

        try:
            result = evictor()
            if asyncio.iscoroutine(result):
                await result
        except BaseException as exc:  # pragma: no cover - defensive
            logger.debug(
                "Evicting connection for ticket %s failed: %r", ticket.seq, exc
            )

    async def aclose(self) -> None:
        """
        Release coordinator resources.

        The coordinator owns no tasks or connections itself (those belong to
        the backend and tickets); this only clears the bounded ledger and
        wakes/returns any semaphore state.  It is safe to call on shutdown.
        """

        # Any ticket still active means its owner did not settle; drop the
        # bookkeeping.  Physical connections are closed by backend.disconnect.
        self._active.clear()
        if self._semaphore is not None:
            # Drain a possibly over-released counter by resetting the primitive
            # on the next acquisition instead of releasing blindly.
            self._semaphore = None
        self._history.clear()


# Conventional aliases for callers that name the contract differently.
TicketOutcome = TicketState
TicketStatus = TicketState
AcquireTicket = OwnershipTicket
ConnectionLease = OwnershipTicket
ConnectionOwnershipPool = OwnershipPool
