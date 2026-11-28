import threading
import time

import pytest

from glitchy.overlap import BackgroundWriter, prefetch


def test_prefetch_keeps_order():
    assert list(prefetch(iter(range(10)), depth=2)) == list(range(10))


def test_prefetch_reraises_producer_error():
    def items():
        yield 1
        raise ValueError("decode failed")

    it = prefetch(items(), depth=2)
    assert next(it) == 1
    with pytest.raises(ValueError, match="decode failed"):
        next(it)


def test_prefetch_stops_producer_when_consumer_leaves():
    produced = []

    def items():
        for i in range(1000):
            produced.append(i)
            yield i

    it = prefetch(items(), depth=2)
    next(it)
    it.close()
    time.sleep(0.2)
    assert len(produced) < 10
    assert not any(t.name == "glitchy-prefetch" for t in threading.enumerate())


def test_prefetch_runs_ahead_of_the_consumer():
    started = threading.Event()

    def items():
        yield 0
        started.set()
        yield 1

    it = prefetch(items(), depth=2)
    next(it)
    assert started.wait(1)


def test_writer_keeps_order_and_overlaps():
    out = []
    w = BackgroundWriter(lambda x: (time.sleep(0.05), out.append(x)))
    t = time.perf_counter()
    for i in range(5):
        w.submit(i)
        time.sleep(0.05)
    w.flush()
    assert out == list(range(5))
    assert time.perf_counter() - t < 0.45  # serial would be 0.5 s


def test_writer_reraises_on_next_submit_or_flush():
    def fail(x):
        raise BrokenPipeError("encoder died")

    w = BackgroundWriter(fail)
    w.submit(1)
    with pytest.raises(BrokenPipeError):
        w.submit(2)
    w2 = BackgroundWriter(fail)
    w2.submit(1)
    with pytest.raises(BrokenPipeError):
        w2.flush()
