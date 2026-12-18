"""Machine-wide concurrency limit for reranker HTTP requests (SPEC-WEFTCTX-03).

One flock-guarded slot file per in-flight request, in a shared folder next to
the database (`<db folder>/rerank-slots/`, files `slot-0.lock … slot-{N-1}.lock`,
folder 0700, files 0600): every WeftCtx process on this machine works with the
same database, so at most N rerank requests are in flight machine-wide,
however many live sessions there are. The operating system drops a slot when
the holding process dies or closes the fd — no stale leases, no janitor.

Why `flock` and not `fcntl.lockf`: locks under `lockf` are counted per process
and threads of one process do not conflict with each other, so the
in-process cap would be lost; `flock` conflicts between two different fds of
the same process as well (verified by a probe and by the unit tests).

Fail-open: the reranker is a quality boost, not correctness. If `fcntl` is
missing, the folder cannot be created, permissions or the filesystem refuse,
or `flock` returns an error, the limit is not applied and search proceeds as
before (only the per-process `mcp.max_parallel` cap); the warning is written
once per process, like `health.ServiceHealth._log_state_error`.
"""
import logging
import os
import random
import threading
import time
from typing import Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX: no inter-process locks
    fcntl = None

logger = logging.getLogger(__name__)

SLOT_DIR_NAME = "rerank-slots"

# Base pause between non-blocking probes, plus jitter up to JITTER_SECONDS,
# so threads of one process do not all hit the same slot file at once.
PAUSE_SECONDS = 0.05
JITTER_SECONDS = 0.10

# One warning per process per failure signature (health.py pattern).
_logged_errors = set()

# The starting slot index rotates, so concurrent acquirers spread over the
# slot files instead of all probing slot-0 first.
_rotation_lock = threading.Lock()
_rotation = 0


def _next_start() -> int:
    global _rotation
    with _rotation_lock:
        _rotation += 1
        return _rotation


def _warn_once(operation: str, error: BaseException) -> None:
    """Log one failure signature once per process (health.py pattern)."""
    signature = f"slots:{operation}:{type(error).__name__}:{error}"
    if signature in _logged_errors:
        return
    _logged_errors.add(signature)
    logger.warning("WeftCtx rerank global slot %s failed; the machine-wide limit "
                   "is off and search runs as before: %s", operation, error)


def slot_dir_for_db(db_path: Optional[str]) -> Optional[str]:
    """`rerank-slots/` in the database folder; None for in-memory databases.

    The same derivation as `router.rejection_path_for_db`: a router without a
    database folder (built without an indexer in tests, or `:memory:`) gets no
    limit, so existing parallelism measurements keep their behaviour.
    """
    if not db_path or db_path == ":memory:":
        return None
    return os.path.join(os.path.dirname(os.path.abspath(db_path)), SLOT_DIR_NAME)


class SlotDeadlineExceeded(Exception):
    """No slot became free within the deadline.

    The caller marks its part unresolved instead of raising (SPEC-WEFTCTX-03
    §4): a lost slot costs the rerank pass, never the search itself.
    """

    def __init__(self, waited: float):
        super().__init__(f"no rerank slot within {waited:.1f} s")
        self.waited = waited


class Slot:
    """One held slot file; `release()` unlocks and closes it.

    The OS also drops the lock when the holding process dies — that is the
    recovery story of SPEC-WEFTCTX-03 §2 (no TTL, no lease collector).
    """

    __slots__ = ("file", "index", "waited")

    def __init__(self, file, index: int, waited: float):
        self.file = file
        self.index = index
        self.waited = waited


def release(slot: Optional[Slot]) -> None:
    """Unlock and close a held slot; any error is ignored (fail-open)."""
    if slot is None:
        return
    try:
        if fcntl is not None:
            fcntl.flock(slot.file.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        slot.file.close()
    except Exception:
        pass


class RerankSlots:
    """The N slot files of one database folder.

    `limit <= 0`, no database folder or missing `fcntl` disables the limit:
    `enabled` is False and `acquire` returns None — the caller proceeds
    without a slot, exactly as before 0.8.2. Different processes may run
    with different N: each treats its N as "my slots are 0…N-1", so the
    machine-wide bound is the N of the widest live process (documented in
    the key's description).
    """

    def __init__(self, slot_dir: Optional[str], limit: int):
        self.slot_dir = slot_dir
        try:
            self.limit = max(0, int(limit))
        except (TypeError, ValueError):
            self.limit = 0
        self.enabled = bool(slot_dir) and self.limit > 0
        if self.enabled and fcntl is None:  # pragma: no cover - non-POSIX
            _warn_once("fcntl", RuntimeError("fcntl is unavailable on this platform"))
            self.enabled = False

    def acquire(self, deadline: Optional[float]) -> Optional[Slot]:
        """Hold a slot until `release`, or raise SlotDeadlineExceeded.

        Probing is non-blocking and rotates over the slot files; between
        rounds it pauses PAUSE_SECONDS (+jitter up to JITTER_SECONDS). The
        wait ends at `deadline` (a `time.monotonic()` bound) — there is no
        unbounded branch (§4). A None deadline cannot be bounded and is
        treated as fail-open rather than waiting forever; the router always
        computes a bounded deadline (the turn deadline or the request timeout).

        Returns None when the limit is disabled or fail-open kicked in —
        the caller then proceeds without a slot.
        """
        if not self.enabled:
            return None
        if deadline is None:
            _warn_once("unbounded-deadline", ValueError("slot wait has no deadline"))
            return None
        start = time.monotonic()
        index = _next_start()
        while True:
            try:
                handle = self._try_open(index % self.limit)
            except BlockingIOError:
                handle = None                      # the slot is held: retry
            except OSError as exc:
                _warn_once("acquire", exc)         # fail-open, one warning
                return None
            if handle is not None:
                return Slot(handle, index % self.limit, time.monotonic() - start)
            if time.monotonic() >= deadline:
                raise SlotDeadlineExceeded(time.monotonic() - start)
            time.sleep(PAUSE_SECONDS + random.random() * JITTER_SECONDS)
            index += 1

    def _try_open(self, index: int):
        """Open slot `index` and lock it exclusively.

        Raises BlockingIOError while the slot is held (by any fd, in this or
        another process) and lets any other OSError escape for fail-open.
        """
        slot_dir = self.slot_dir
        lock_module = fcntl
        if slot_dir is None or lock_module is None:  # pragma: no cover - guarded by enabled
            raise OSError("rerank slots are disabled")
        path = os.path.join(slot_dir, f"slot-{index}.lock")
        os.makedirs(slot_dir, mode=0o700, exist_ok=True)
        handle = open(path, "a", encoding="utf-8")
        try:
            lock_module.flock(handle.fileno(), lock_module.LOCK_EX | lock_module.LOCK_NB)
        except BaseException:
            handle.close()
            raise
        try:
            os.chmod(path, 0o600)  # best effort; the lock works regardless
        except OSError:
            pass
        return handle