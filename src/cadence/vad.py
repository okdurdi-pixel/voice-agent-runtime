"""Audio frames and energy-based voice activity detection.

Frames carry normalized float samples in [-1, 1]. The detector is a
classic energy VAD with the three mechanisms that keep it usable in a
realtime pipeline rather than a toy threshold:

* hysteresis -- separate on/off thresholds so a signal hovering near
  one threshold does not flap speech/silence every frame;
* hangover -- speech is held for N frames after energy drops, so
  stop consonants and short intra-word gaps do not chop utterances;
* pre-roll -- the last N frames before onset are retained, because
  onset detection always lags the true start of speech and ASR loses
  the first phoneme without them.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AudioFrame:
    seq: int
    timestamp_ms: int
    samples: tuple[float, ...]
    sample_rate: int = 16_000

    @property
    def duration_ms(self) -> float:
        return 1000.0 * len(self.samples) / self.sample_rate

    @property
    def rms(self) -> float:
        if not self.samples:
            return 0.0
        return math.sqrt(sum(s * s for s in self.samples) / len(self.samples))

    @property
    def dbfs(self) -> float:
        r = self.rms
        return -120.0 if r <= 1e-9 else max(-120.0, 20.0 * math.log10(r))

    @property
    def peak(self) -> float:
        return max((abs(s) for s in self.samples), default=0.0)


def sine_frame(seq: int, timestamp_ms: int, amplitude: float,
               freq: float = 220.0, sample_rate: int = 16_000,
               frame_ms: int = 20) -> AudioFrame:
    """Simulated frame (labelled simulation; no microphone involved)."""
    n = sample_rate * frame_ms // 1000
    start = timestamp_ms / 1000.0
    samples = tuple(
        amplitude * math.sin(2 * math.pi * freq * (start + i / sample_rate))
        for i in range(n))
    return AudioFrame(seq, timestamp_ms, samples, sample_rate)


def silence_frame(seq: int, timestamp_ms: int, sample_rate: int = 16_000,
                  frame_ms: int = 20) -> AudioFrame:
    n = sample_rate * frame_ms // 1000
    return AudioFrame(seq, timestamp_ms, tuple(0.0 for _ in range(n)), sample_rate)


@dataclass
class VadConfig:
    on_threshold_dbfs: float = -38.0
    off_threshold_dbfs: float = -45.0
    hangover_frames: int = 8          # 8 x 20ms = 160ms held after drop
    min_speech_frames: int = 3        # reject clicks shorter than 60ms
    pre_roll_frames: int = 5          # 100ms retained before onset

    def __post_init__(self) -> None:
        if self.off_threshold_dbfs >= self.on_threshold_dbfs:
            raise ValueError("off threshold must be below on threshold (hysteresis)")
        if self.hangover_frames < 0 or self.min_speech_frames < 1:
            raise ValueError("invalid frame counts")


@dataclass
class VadEvent:
    kind: str  # speech_start | speech_end
    frame_seq: int
    timestamp_ms: int
    pre_roll: tuple[AudioFrame, ...] = ()
    speech_frames: int = 0


@dataclass
class EnergyVad:
    config: VadConfig = field(default_factory=VadConfig)
    _in_speech: bool = False
    _candidate: int = 0
    _hangover_left: int = 0
    _speech_frames: int = 0
    _pre_roll: deque = field(default_factory=deque)
    noise_floor_dbfs: float = -70.0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def _adapt_noise_floor(self, dbfs: float) -> None:
        # Slow EMA toward quiet frames only; speech must not raise the floor.
        if dbfs < self.config.off_threshold_dbfs:
            self.noise_floor_dbfs = 0.95 * self.noise_floor_dbfs + 0.05 * dbfs

    def process(self, frame: AudioFrame) -> VadEvent | None:
        cfg, dbfs = self.config, frame.dbfs
        self._adapt_noise_floor(dbfs)
        if not self._in_speech:
            self._pre_roll.append(frame)
            while len(self._pre_roll) > cfg.pre_roll_frames:
                self._pre_roll.popleft()
            if dbfs >= cfg.on_threshold_dbfs:
                self._candidate += 1
                if self._candidate >= cfg.min_speech_frames:
                    self._in_speech = True
                    self._speech_frames = self._candidate
                    self._candidate = 0
                    self._hangover_left = cfg.hangover_frames
                    return VadEvent("speech_start", frame.seq, frame.timestamp_ms,
                                    pre_roll=tuple(self._pre_roll))
            else:
                self._candidate = 0
            return None
        # In speech: stay until energy is below the *lower* threshold
        # for the full hangover window.
        self._speech_frames += 1
        if dbfs >= cfg.off_threshold_dbfs:
            self._hangover_left = cfg.hangover_frames
            return None
        self._hangover_left -= 1
        if self._hangover_left <= 0:
            self._in_speech = False
            ev = VadEvent("speech_end", frame.seq, frame.timestamp_ms,
                          speech_frames=self._speech_frames)
            self._speech_frames = 0
            self._pre_roll.clear()
            return ev
        return None

    def reset(self) -> None:
        self.__init__(self.config)  # type: ignore[misc]
