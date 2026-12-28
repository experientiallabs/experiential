"""Bound independent model calls while retaining input order and exact failures."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice

from exp.runtime.models.gateway import GatewayAdmissionRefused, GatewayOutcomeUnknown

MAX_MODEL_WORKERS = 64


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
            yield call(item)
        return

    with ThreadPoolExecutor(max_workers=len(initial), thread_name_prefix="exp-build-model") as pool:
        pending: deque[Future[R]] = deque(pool.submit(call, item) for item in initial)
        try:
            while pending:
                result = pending.popleft().result()
                try:
                    next_item = next(source)
                except StopIteration:
                    pass
                else:
                    pending.append(pool.submit(call, next_item))
                yield result
        except BaseException as error:
            for future in pending:
                future.cancel()
            if isinstance(error, GatewayAdmissionRefused):
                # A safe pause cannot hide an uncertain charge in a concurrent call.
                for future in pending:
                    if not future.cancelled() and isinstance(
                        other := future.exception(), GatewayOutcomeUnknown
                    ):
                        raise other from None
            raise
