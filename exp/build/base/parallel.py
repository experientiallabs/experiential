"""Bound independent model calls while retaining input order and exact failures."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from time import sleep

from exp.runtime.models.gateway import GatewayCallError

MAX_MODEL_WORKERS = 64


def _call_with_retries[T, R](item: T, call: Callable[[T], R]) -> R:
    """Retry only definitive rate and service refusals under the operation cap."""
    for attempt in range(7):
        try:
            return call(item)
        except GatewayCallError as exc:
            if not any(f"HTTP {status}" in str(exc) for status in (429, 503)) or attempt == 6:
                raise
            sleep(2**attempt)
    raise AssertionError("retry loop did not return or raise")


def ordered_map[T, R](
    items: Iterable[T], call: Callable[[T], R], *, max_workers: int = MAX_MODEL_WORKERS
) -> Iterator[R]:
    """Run up to 64 independent calls concurrently and yield results in input order.

    At most one window is submitted at once. A failure cancels work that has
    not started and waits for in-flight calls to settle their accounting.
    """
    if not 1 <= max_workers <= MAX_MODEL_WORKERS:
        raise ValueError("Use between one and 64 build model workers.")
    source = iter(items)
    initial = tuple(islice(source, max_workers))
    if len(initial) < 2:
        for item in initial:
            yield _call_with_retries(item, call)
        return

    def invoke(item: T) -> R:
        """Apply the same known-refusal handling to one submitted worker."""
        return _call_with_retries(item, call)

    with ThreadPoolExecutor(max_workers=len(initial), thread_name_prefix="exp-build-model") as pool:
        pending: deque[Future[R]] = deque(pool.submit(invoke, item) for item in initial)
        try:
            while pending:
                result = pending.popleft().result()
                try:
                    next_item = next(source)
                except StopIteration:
                    pass
                else:
                    pending.append(pool.submit(invoke, next_item))
                yield result
        except BaseException:
            for future in pending:
                future.cancel()
            raise
