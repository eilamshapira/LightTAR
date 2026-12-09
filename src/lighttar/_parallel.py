"""The parallel run: the parts that do not depend on each other run at the same time.

Training: the pure-Python work runs in FORKED child processes on the CPU, one per job and all at the same time (the
word n-gram TF-IDF, the character n-gram TF-IDF, the numeracy features), started before the encoder pass. The main
thread runs the encoder pass (one pass per text column for every part and the sentence embeddings), then trains the
attention. Beside it, a thread runs the neighbours and the PLS part's first half (layer inputs, moment sums,
first-stage fits) and then factors the other parts' columns; another thread solves the lexical ridge with the
children's matrices once the encoder pass is over (so the two are not on the device at once). Then the attention's
columns are added to the factoring and the PLS directions are counted. Prediction: the lexical and the numeracy
columns of the new rows, each in a forked child, while the encoder pass and the GPU parts run.

Why a process and not a thread for the TF-IDF: Python runs one thread at a time (the interpreter lock), and the TF-IDF
vocabulary holds it; in a thread it made the encoder pass much slower. A forked child inherits everything (nothing is
copied in) and sends its result back pickled; it never touches the GPU (a forked process has no working CUDA). The
children run at a lower scheduling priority than the main process, so they use the cores it leaves free; the ridge
stays on the GPU, on a CUDA stream of its own, so its kernels run beside the attention's instead of in one queue.
The children are forked from the calling thread before the run starts its own threads (a fork beside a thread that is
inside a lock is unsafe, and some libraries refuse it). Every column is the same as in the sequential run. If a child
fails for any reason, the fork is refused or the platform cannot fork, its job is computed in the main process instead
and the diagnostics say so."""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from collections.abc import Callable

logger = logging.getLogger(__name__)


def start_forked(fn: Callable[[], object], label: str = "") -> Callable[[], tuple]:
    """Start fn() in a forked child now, from the calling thread; returns a function that waits for it and gives
    (fn's result, "forked" | "fallback"). Fork before starting the threads of the run: a fork while another thread is
    inside a lock is unsafe, and some libraries refuse it. If the platform cannot fork, the fork is refused or the
    child fails, fn() runs in this process instead, when waited for."""
    import multiprocessing

    def fallback(why: str) -> Callable[[], tuple]:
        if why:
            logger.warning("forked %s failed (%s); computed in the parent", label or "part", why[:200])
        return lambda: (fn(), "fallback")

    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:  # no fork on this platform
        return fallback("")
    r, w = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_forked_main, args=(fn, w))
    try:
        proc.start()
    except (OSError, RuntimeError) as e:  # the fork refused (no resources, or a library guarding its own locks)
        r.close()
        w.close()
        return fallback(f"{type(e).__name__}: {e}")
    w.close()

    def wait() -> tuple:
        try:
            ok, payload = r.recv()
        except EOFError:
            ok, payload = False, "child ended without a result"
        finally:
            r.close()
        proc.join()
        if ok:
            return payload, "forked"
        logger.warning("forked %s failed (%s); computed in the parent", label or "part", str(payload)[:200])
        return fn(), "fallback"

    return wait


CHILD_NICENESS = 5  # the forked children's scheduling priority below the main process (it feeds the GPU)


def _lower_priority() -> None:
    """Run this process below the main one: the CPU-only children then take only the cores the main process (the GPU
    work's driver) leaves free. No effect where the platform has no nice."""
    try:
        os.nice(CHILD_NICENESS)
    except (AttributeError, OSError):
        pass


def _forked_main(fn, conn):
    import traceback

    _lower_priority()
    try:
        conn.send((True, fn()))
    except BaseException as e:  # noqa: BLE001
        try:
            conn.send((False, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"))
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()
        os._exit(0)


@contextlib.contextmanager
def side_stream(device):
    """A CUDA stream of its own for a thread's GPU work (so its kernels and the main thread's run side by side instead
    of in one queue), synchronised on exit; no-op off CUDA."""
    if getattr(device, "type", None) != "cuda":
        yield
        return
    import torch

    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        yield
    stream.synchronize()


class Background:
    """fn() in a thread; result() joins. For work that releases the interpreter lock (a forked child's wait, BLAS)."""

    def __init__(self, fn: Callable[[], object]):
        self._out: dict = {}
        self._t = threading.Thread(target=self._run, args=(fn,), daemon=True)
        self._t.start()

    def _run(self, fn):
        try:
            self._out["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            self._out["error"] = e

    def result(self):
        self._t.join()
        if "error" in self._out:
            raise self._out["error"]
        return self._out["value"]


# Text sizes (characters) above which the pure-Python text work (the numeracy features, the TF-IDF counting) is split
# into chunks run in worker processes: below it, starting and feeding the workers costs more than it saves.
PROCESS_MIN_CHARS = 500_000


_SHARE = 1  # the forked jobs of this many fits run at the same time (GatedLightTAR's fits): they divide the CPUs


def text_workers() -> int:
    """Worker processes for the text chunks: the CPUs this process may use (a CPU mask, e.g. from taskset, caps it),
    divided among the fits whose jobs run at the same time."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # no affinity on this platform
        n = os.cpu_count() or 1
    return max(1, n // _SHARE)


def sharing(fn: Callable[[], object], share: int) -> Callable[[], object]:
    """fn, run as one of `share` fits' jobs that run at the same time: its text worker processes take their share of
    the CPUs (for a forked child, where the setting stays in the child)."""

    def run():
        global _SHARE
        before, _SHARE = _SHARE, max(1, int(share))
        try:
            return fn()
        finally:
            _SHARE = before

    return run


def process_map(fn: Callable, items: list, n_chars: int) -> list:
    """[fn(item) for item in items], in forked worker processes when the text is large (n_chars >= PROCESS_MIN_CHARS);
    fn is a module-level function of pure-Python work (threads would not help: the interpreter lock). Every call is the
    same computation as in the loop, so the results are identical, in order. Without fork, the plain loop."""
    n = min(text_workers(), len(items))
    if n <= 1 or n_chars < PROCESS_MIN_CHARS:
        return [fn(item) for item in items]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool

    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:  # no fork on this platform
        return [fn(item) for item in items]
    try:
        with ProcessPoolExecutor(n, mp_context=ctx, initializer=_lower_priority) as pool:
            return list(pool.map(fn, items))
    except (BrokenProcessPool, OSError, RuntimeError):  # a worker died, or the fork failed or was refused:
        # the same work in this process
        return [fn(item) for item in items]
