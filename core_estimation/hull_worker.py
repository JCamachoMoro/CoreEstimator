"""Run high-dimensional direct Qhull calls with a per-call wall-clock limit."""

from multiprocessing import get_context
from time import perf_counter

from scipy.spatial import QhullError
from threadpoolctl import threadpool_limits

from .measures import projected_volume


def _run(connection, points, dimension, volume):
    with threadpool_limits(limits=1), connection:
        started = perf_counter()
        try:
            ratio = projected_volume(points, dimension) / volume
            if ratio > 1 + 1e-6:
                raise RuntimeError(f"Sampled volume exceeds reference volume (ratio {ratio:g}).")
            result = ("complete", min(1.0, ratio), perf_counter() - started)
        except (QhullError, MemoryError) as error:
            result = (type(error).__name__, None, perf_counter() - started)
        connection.send(result)


def bounded_volume(points, reference, *, seconds=600):
    """Return (status, volume ratio, Qhull seconds); stop an over-limit child."""
    context = get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    child = context.Process(target=_run, args=(send, points, reference.game.dimension, reference.volume))
    started = perf_counter()
    with receive, send:
        child.start()
        send.close()
        try:
            if receive.poll(seconds):
                try:
                    return receive.recv()
                except EOFError:
                    return "worker stopped", None, perf_counter() - started
            return "time limit", None, perf_counter() - started
        finally:
            if child.is_alive():
                child.terminate()
            child.join()
            child.close()
