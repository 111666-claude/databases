import typing
import warnings


class RecordStreamError(Exception):
    """Base class for errors raised while consuming a :class:`RecordStream`."""


class RowLimitExceeded(RecordStreamError):
    """
    Raised when a record stream contains more rows than the configured
    ``max_rows`` limit.

    The underlying cursor is always released before this exception is
    raised, so no database resources leak.
    """

    def __init__(self, max_rows: int):
        self.max_rows = max_rows
        super().__init__(
            f"Record stream exceeded the maximum number of rows ({max_rows}). "
            "Raise the limit or consume the query without one."
        )


class RecordStream:
    """
    An owned, single-consumer asynchronous stream of database records.

    Unlike a bare async generator, a record stream has an explicit lifecycle:

    * it can only be iterated once (single iteration ownership);
    * the underlying cursor and connection are released when the stream is
      fully consumed, when iteration raises, when it is cancelled, or when
      :meth:`aclose` / the async context manager exit runs;
    * errors raised by the database driver are propagated unchanged;
    * an optional ``max_rows`` cap fails loudly with
      :class:`RowLimitExceeded` instead of silently dropping rows.

    The object remains directly usable with ``async for`` (including the
    existing ``database.iterate()`` call sites) and additionally supports
    ``async with`` for deterministic cleanup::

        async with database.iterate(query) as stream:
            async for record in stream:
                ...
    """

    def __init__(
        self,
        iterator: typing.AsyncGenerator[typing.Any, None],
        *,
        max_rows: typing.Optional[int] = None,
    ) -> None:
        if max_rows is not None and max_rows < 0:
            raise ValueError("max_rows must be a non-negative integer or None")
        self._iterator = iterator
        self._max_rows = max_rows
        self._started = False
        self._closed = False
        self._rows_seen = 0

    @property
    def max_rows(self) -> typing.Optional[int]:
        """The configured row limit, or ``None`` when no limit applies."""
        return self._max_rows

    @property
    def rows_seen(self) -> int:
        """Number of records yielded to the consumer so far."""
        return self._rows_seen

    @property
    def closed(self) -> bool:
        """Whether the stream (and its cursor) has already been closed."""
        return self._closed

    def __aiter__(self) -> "RecordStream":
        if self._started:
            raise RecordStreamError(
                "A record stream can only be iterated once. "
                "Issue another query to re-read the data."
            )
        self._started = True
        return self

    async def __anext__(self) -> typing.Any:
        # Iteration is normally driven through `async for`, which calls
        # `__aiter__` first. Calling `__anext__` directly simply starts the
        # stream implicitly so it also has a single owner.
        if self._closed:
            raise StopAsyncIteration

        if not self._started:
            self._started = True

        if self._max_rows is not None and self._rows_seen >= self._max_rows:
            # The cap was already handed out; one normal fetch decides
            # whether the result set was actually truncated.
            try:
                await self._iterator.__anext__()
            except StopAsyncIteration:
                # Exactly max_rows rows: the natural unwind already released
                # the cursor, lock and transaction.
                self._closed = True
                raise
            except BaseException:
                # Propagate the database driver's original exception; the
                # inner generator's `finally` closes the cursor.
                self._closed = True
                raise
            # An (max_rows + 1)-th row exists -> the cap would truncate.
            # The generator is paused at a normal yield point, so one
            # `aclose()` performs the full, well-ordered cleanup of cursor,
            # query lock and transaction. Closing from *inside* the capped
            # fetch instead would re-enter those context managers on their
            # own unwind path and deadlock driver cursors.
            self._closed = True
            await self._iterator.aclose()
            raise RowLimitExceeded(self._max_rows)

        try:
            record = await self._iterator.__anext__()
        except StopAsyncIteration:
            self._closed = True
            raise
        except BaseException:
            # Preserve the database driver's original exception. The inner
            # generator's `finally` blocks release cursor, lock and
            # transaction.
            self._closed = True
            raise
        self._rows_seen += 1
        return record

    async def __aenter__(self) -> "RecordStream":
        return self

    async def __aexit__(
        self,
        exc_type: typing.Optional[typing.Type[BaseException]] = None,
        exc_value: typing.Optional[BaseException] = None,
        traceback: typing.Any = None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """
        Close the stream and release the underlying cursor/connection.

        Safe to call more than once and safe on a stream that was never
        started. A failure raised while closing the driver cursor is
        propagated to the caller.
        """
        if self._closed:
            return
        self._closed = True
        # Drives the generator's `finally` blocks (cursor.close(), query
        # lock and transaction release), including on cancellation.
        await self._iterator.aclose()

    def __del__(self) -> None:
        # A deterministic `async with` / `aclose()` is preferred, but warn
        # loudly when a stream is dropped with its cursor still open so the
        # leak is visible instead of being cleaned up at an arbitrary time.
        # Guard against partially initialized objects (e.g. a failing
        # constructor) where `_closed` was never assigned.
        if getattr(self, "_closed", True):
            return
        warnings.warn(
            "RecordStream was garbage collected without being closed; "
            "use 'async with' or call 'await stream.aclose()'.",
            ResourceWarning,
            source=self,
        )
