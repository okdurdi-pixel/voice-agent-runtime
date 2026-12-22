"""Bounded jitter buffer for out-of-order audio frames.

Network audio arrives reordered and unevenly spaced. The buffer holds
frames until their playout deadline, releases them strictly in
sequence order, drops frames that arrive after their slot has passed
(a late frame is worse than a gap: playing it shifts everything), and
reports gaps so the pipeline can insert silence / packet-loss
concealment instead of stalling.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .vad import AudioFrame


@dataclass
class JitterStats:
    received: int = 0
    released: int = 0
    dropped_late: int = 0
    dropped_overflow: int = 0
    duplicates: int = 0
    gaps: int = 0
    max_depth: int = 0


@dataclass
class JitterBuffer:
    capacity_frames: int = 50          # 1s at 20ms/frame
    target_delay_ms: int = 120
    _frames: dict[int, AudioFrame] = field(default_factory=dict)
    _next_seq: int | None = None
    stats: JitterStats = field(default_factory=JitterStats)

    def push(self, frame: AudioFrame) -> bool:
        self.stats.received += 1
        if self._next_seq is None:
            self._next_seq = frame.seq
        if frame.seq < self._next_seq:
            if self.stats.released == 0:
                # Nothing played yet: the first arrival was simply
                # reordered, so rewind the playout cursor to it.
                self._next_seq = frame.seq
            else:
                self.stats.dropped_late += 1
                return False
        if frame.seq in self._frames:
            self.stats.duplicates += 1
            return False
        if len(self._frames) >= self.capacity_frames:
            self.stats.dropped_overflow += 1
            return False
        self._frames[frame.seq] = frame
        self.stats.max_depth = max(self.stats.max_depth, len(self._frames))
        return True

    def pop_ready(self, now_ms: int) -> list[AudioFrame]:
        """Release every frame whose playout time has arrived, in order.

        A missing sequence number blocks release only until the frame
        behind it is past its deadline; then the gap is declared and
        release continues (bounded head-of-line blocking).
        """
        out: list[AudioFrame] = []
        while self._next_seq is not None and self._frames:
            frame = self._frames.get(self._next_seq)
            if frame is not None:
                if frame.timestamp_ms + self.target_delay_ms > now_ms:
                    break
                out.append(frame)
                del self._frames[self._next_seq]
                self._next_seq += 1
                self.stats.released += 1
                continue
            earliest = min(self._frames.values(), key=lambda f: f.seq)
            if earliest.timestamp_ms + self.target_delay_ms <= now_ms:
                self.stats.gaps += earliest.seq - self._next_seq
                self._next_seq = earliest.seq
                continue
            break
        return out

    def flush(self) -> list[AudioFrame]:
        out = [self._frames[s] for s in sorted(self._frames)]
        if out and self._next_seq is not None:
            self.stats.gaps += max(0, out[-1].seq - self._next_seq + 1 - len(out))
        self.stats.released += len(out)
        self._frames.clear()
        if out:
            self._next_seq = out[-1].seq + 1
        return out

    @property
    def depth(self) -> int:
        return len(self._frames)
