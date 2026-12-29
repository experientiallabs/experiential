"""Bound independent model calls while retaining input order and exact failures."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from itertools import chain, islice

from exp.runtime.models.gateway import GatewayAdmissionRefused, GatewayOutcomeUnknown

MAX_MODEL_WORKERS = 64


def ordered_map[T, R](
    items: Iterable[T], call: Callable[[T], R], *, max_workers: int = MAX_MODEL_WORKERS
) -> Iterator[R]:
    """Stream in input order, retaining at most one window of results."""
    yield from _map(items, call, max_workers=max_workers, stream=True)


def collect_ordered[T, R](
    items: Iterable[T], call: Callable[[T], R], *, max_workers: int
) -> tuple[R, ...]:
    """Collect a finite batch in input order, refilling each slot as soon as it frees.

    Only the final results grow with the batch. At most ``max_workers`` calls are
    outstanding, even if the first family takes longer than the rest combined.
    """
    return tuple(_map(items, call, max_workers=max_workers, stream=False))


def _map[T, R](
    items: Iterable[T], call: Callable[[T], R], *, max_workers: int, stream: bool
) -> Iterator[R]:
    """Cancel unstarted work and drain in-flight calls on failure in either mode."""
    if not 1 <= max_workers <= MAX_MODEL_WORKERS:
        raise ValueError("Use between one and 64 build model workers.")
    source = enumerate(items)
    initial = tuple(islice(source, max_workers))
    if len(initial) < 2:
        for _, item in chain(initial, source):
            yield call(item)
        return

    collected: dict[int, R] = {}
    with ThreadPoolExecutor(max_workers=len(initial), thread_name_prefix="exp-build-model") as pool:
        pending: dict[Future[R], int] = {}
        try:
            for index, item in initial:
                pending[pool.submit(call, item)] = index
            while pending:
                if stream:
                    ready = (next(iter(pending)),)
                else:
                    wait(pending, return_when=FIRST_COMPLETED)
                    ready = tuple(f for f in pending if f.done())
                # Check every ready call for failure before scheduling more paid work.
                results = [(pending.pop(f), f.result()) for f in ready]
                for index, item in islice(source, len(ready)):
                    pending[pool.submit(call, item)] = index
                if stream:
                    yield results[0][1]
                else:
                    collected.update(results)
        except BaseException as error:
            for future in pending:
                future.cancel()
            if isinstance(error, GatewayAdmissionRefused) or (
                not stream and isinstance(error, Exception)
            ):
                # A safe pause cannot hide an uncertain charge in a concurrent call.
                for future in pending:
                    if not future.cancelled() and isinstance(
                        other := future.exception(), GatewayOutcomeUnknown
                    ):
                        raise other from None
            raise
    for index in range(len(collected)):
        yield collected.pop(index)
