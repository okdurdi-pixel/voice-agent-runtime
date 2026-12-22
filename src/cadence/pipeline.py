"""End-to-end simulated call pipeline.

Wires jitter buffer -> VAD -> endpointing -> ASR -> LLM token stream
-> sentence chunker -> TTS, with barge-in. ASR/LLM/TTS here are
explicitly labelled mocks: deterministic, local, no network. Real
providers plug in behind the same interfaces and are env-gated
(`CADENCE_ASR_PROVIDER` etc.); selecting one without its SDK/key
raises instead of silently falling back to the mock.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from .jitter import JitterBuffer
from .latency import LatencyTracker
from .transcripts import SentenceChunker, TranscriptMerger
from .turn import BargeInDetector, Endpointer, TurnMachine, TurnState
from .vad import AudioFrame, EnergyVad


class MockAsr:
    """Labelled mock: maps speech duration to a canned transcript."""
    label = "mock-asr (local, deterministic)"

    def __init__(self, script: list[str]):
        self._script, self._i = script, 0

    def partials(self, utterance_ms: int) -> list[str]:
        text = self._script[min(self._i, len(self._script) - 1)]
        words = text.split()
        steps = max(1, min(4, utterance_ms // 400))
        return [" ".join(words[: max(1, len(words) * (k + 1) // steps)])
                for k in range(steps)]

    def final(self) -> str:
        text = self._script[min(self._i, len(self._script) - 1)]
        self._i += 1
        return text


class MockLlm:
    label = "mock-llm (local, deterministic)"

    def __init__(self, replies: list[str]):
        self._replies, self._i = replies, 0

    def stream_tokens(self) -> list[str]:
        text = self._replies[min(self._i, len(self._replies) - 1)]
        self._i += 1
        return [w + " " for w in text.split()]


class MockTts:
    label = "mock-tts (local, simulated frames)"
    chars_per_second = 15.0

    def synthesize_ms(self, chunk: str) -> int:
        return int(1000 * len(chunk) / self.chars_per_second)


def provider_from_env(kind: str) -> str:
    """Return the configured provider name; mocks are the default and
    anything else must be explicitly configured by the operator."""
    return os.environ.get(f"CADENCE_{kind}_PROVIDER", "mock")


@dataclass
class PipelineEvent:
    at_ms: int
    kind: str
    detail: str = ""


@dataclass
class VoicePipeline:
    asr: MockAsr
    llm: MockLlm
    tts: MockTts = field(default_factory=MockTts)
    vad: EnergyVad = field(default_factory=EnergyVad)
    jitter: JitterBuffer = field(default_factory=JitterBuffer)
    turns: TurnMachine = field(default_factory=TurnMachine)
    endpointer: Endpointer = field(default_factory=Endpointer)
    barge_in: BargeInDetector = field(default_factory=BargeInDetector)
    merger: TranscriptMerger = field(default_factory=TranscriptMerger)
    latency: LatencyTracker = field(default_factory=LatencyTracker)
    events: list[PipelineEvent] = field(default_factory=list)
    _speech_start_ms: int | None = None
    _last_speech_ms: int | None = None
    _agent_until_ms: int = 0

    def _log(self, at_ms: int, kind: str, detail: str = "") -> None:
        self.events.append(PipelineEvent(at_ms, kind, detail))

    def run_frames(self, frames: list[AudioFrame]) -> list[PipelineEvent]:
        """Feed frames (possibly reordered) through the whole runtime."""
        if self.turns.state is TurnState.IDLE:
            self.turns.start_listening(frames[0].timestamp_ms if frames else 0)
        for frame in frames:
            self.jitter.push(frame)
            for ready in self.jitter.pop_ready(frame.timestamp_ms):
                self._process(ready)
        for ready in self.jitter.flush():
            self._process(ready)
        return self.events

    def _process(self, frame: AudioFrame) -> None:
        now = frame.timestamp_ms
        ev = self.vad.process(frame)
        if self.turns.state is TurnState.AGENT_SPEAKING:
            if self.barge_in.observe(self.vad.in_speech, now):
                self.turns.transition(TurnState.INTERRUPTED, now)
                self._log(now, "barge_in", "TTS cancelled, floor to user")
                self.turns.transition(TurnState.USER_SPEAKING, now)
                self._speech_start_ms = now
                self._last_speech_ms = now
            elif now >= self._agent_until_ms:
                self.turns.transition(TurnState.LISTENING, now)
                self._log(now, "agent_done")
            return
        if ev and ev.kind == "speech_start" and \
                self.turns.state is TurnState.LISTENING:
            self.turns.transition(TurnState.USER_SPEAKING, now)
            self._speech_start_ms = now
            self._log(now, "speech_start", f"pre_roll={len(ev.pre_roll)} frames")
        if self.vad.in_speech:
            self._last_speech_ms = now
        if self.turns.state is TurnState.USER_SPEAKING and \
                self._speech_start_ms is not None and self._last_speech_ms is not None:
            utterance = self._last_speech_ms - self._speech_start_ms
            silence = now - self._last_speech_ms
            if not self.vad.in_speech and \
                    self.endpointer.should_endpoint(utterance, silence):
                self._complete_turn(now, utterance, silence)

    def _complete_turn(self, now: int, utterance_ms: int, silence_ms: int) -> None:
        self.turns.transition(TurnState.THINKING, now)
        self._log(now, "endpoint", f"utterance={utterance_ms}ms silence={silence_ms}ms")
        self.latency.record("endpointing", silence_ms)
        for partial in self.asr.partials(utterance_ms):
            self.merger.apply_partial(partial)
            self._log(now, "asr_partial", self.merger.text)
        self.merger.apply_final(self.asr.final())
        transcript = self.merger.text
        self.merger.reset()
        self._log(now, "asr_final", transcript)
        self.latency.record("asr_final", 140)     # mock stage timings,
        self.latency.record("llm_ttft", 280)      # labelled as such
        self.latency.record("transport", 60)
        chunker = SentenceChunker()
        chunks: list[str] = []
        for token in self.llm.stream_tokens():
            chunks.extend(chunker.feed(token))
        chunks.extend(chunker.flush())
        self.turns.transition(TurnState.AGENT_SPEAKING, now)
        self.barge_in.agent_started(now)
        speak_ms = 0
        for i, chunk in enumerate(chunks):
            dur = self.tts.synthesize_ms(chunk)
            if i == 0:
                self.latency.record("tts_ttfa", 180)
                self._log(now, "tts_first_audio", chunk)
            else:
                self._log(now, "tts_chunk", f"(scheduled +{speak_ms}ms) {chunk}")
            speak_ms += dur
        self._agent_until_ms = now + speak_ms
        self._speech_start_ms = self._last_speech_ms = None

    def finish(self, at_ms: int) -> None:
        if self.turns.state is TurnState.AGENT_SPEAKING:
            self.turns.transition(TurnState.LISTENING, at_ms)
            self._log(at_ms, "agent_done")
