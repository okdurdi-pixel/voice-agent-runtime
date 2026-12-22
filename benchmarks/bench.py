#!/usr/bin/env python3
"""Local micro-benchmarks (this machine only; not production claims)."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cadence import EnergyVad, JitterBuffer, SentenceChunker, sine_frame  # noqa: E402


def bench(name, fn, n):
    start = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - start
    print(f"{name:<34} {n:>8} ops  {elapsed * 1000:8.1f} ms  "
          f"{n / elapsed:>12,.0f} ops/s")


def main():
    frames = [sine_frame(i, i * 20, 0.4 if i % 3 else 0.0) for i in range(20_000)]

    def vad():
        v = EnergyVad()
        for f in frames:
            v.process(f)
    bench("VAD process (20ms frames)", vad, len(frames))

    def jitter():
        jb = JitterBuffer(capacity_frames=100_000, target_delay_ms=0)
        for f in frames:
            jb.push(f)
        jb.flush()
    bench("jitter push+flush", jitter, len(frames))

    text = "Sure, I can help with that booking. " * 2000

    def chunk():
        c = SentenceChunker()
        for tok in text.split(" "):
            c.feed(tok + " ")
        c.flush()
    bench("sentence chunker tokens", chunk, len(text.split(" ")))


if __name__ == "__main__":
    main()
