"""Overlap pipe I/O with frame processing.

Reading a 4K frame from the decoder and handing one to the encoder each block
on a pipe for 100+ ms. Pipe I/O and numpy/cv2 release the GIL, so plain
threads let decode, glitch and encode run at the same time.
"""
import queue
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")

_END = object()


def prefetch(items: Iterator[T], depth: int = 2) -> Iterator[T]:
    """Pull up to `depth` items ahead on a background thread."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def produce() -> None:
        try:
            for item in items:
                if not put((item, None)):
                    return
            put((_END, None))
        except BaseException as e:  # handed to the consumer, re-raised there
            put((_END, e))

    thread = threading.Thread(target=produce, name="glitchy-prefetch", daemon=True)
    thread.start()
    try:
        while True:
            item, error = q.get()
            if error is not None:
                raise error
            if item is _END:
                return
            yield item
    finally:
        stop.set()
        thread.join(timeout=5)


class BackgroundWriter:
    """Runs write(item) on one background thread, at most one item in flight."""

    def __init__(self, write: Callable[[T], None]):
        self._write = write
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="glitchy-writer")
        self._pending: Future | None = None

    def submit(self, item: T) -> None:
        self._wait()
        self._pending = self._pool.submit(self._write, item)

    def flush(self) -> None:
        try:
            self._wait()
        finally:
            self._pool.shutdown(wait=True)

    def _wait(self) -> None:
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.result()
