"""Turn-taking state machine, endpointing, and barge-in.

The hard part of a voice agent is not any single model call; it is
deciding *who has the floor*. Three policies live here:

* endpointing -- how much trailing silence ends a user turn. Too short
  truncates people mid-thought; too long adds dead air to every reply.
  The threshold adapts: after a short utterance (likely a command)
  endpoint sooner than after a long one (likely still thinking).
* barge-in -- user speech while the agent talks must interrupt TTS,
  but only if it is sustained. A cough or echo blip must not. Hence a
  minimum sustained-speech window before interruption fires, and the
  agent's own played audio is excluded via an echo guard window.
* illegal transitions raise instead of silently corrupting state.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TurnState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    THINKING = "thinking"
    AGENT_SPEAKING = "agent_speaking"
    INTERRUPTED = "interrupted"


_ALLOWED: dict[TurnState, set[TurnState]] = {
    TurnState.IDLE: {TurnState.LISTENING},
    TurnState.LISTENING: {TurnState.USER_SPEAKING, TurnState.IDLE},
    TurnState.USER_SPEAKING: {TurnState.THINKING, TurnState.LISTENING},
    TurnState.THINKING: {TurnState.AGENT_SPEAKING, TurnState.LISTENING},
    TurnState.AGENT_SPEAKING: {TurnState.INTERRUPTED, TurnState.LISTENING},
    TurnState.INTERRUPTED: {TurnState.USER_SPEAKING, TurnState.LISTENING},
}


class IllegalTransition(Exception):
    pass


@dataclass
class TurnMachine:
    state: TurnState = TurnState.IDLE
    history: list[tuple[TurnState, TurnState, int]] = field(default_factory=list)

    def transition(self, to: TurnState, at_ms: int) -> TurnState:
        if to not in _ALLOWED[self.state]:
            raise IllegalTransition(f"{self.state.value} -> {to.value} is not allowed")
        self.history.append((self.state, to, at_ms))
        self.state = to
        return to

    def start_listening(self, at_ms: int) -> None:
        self.transition(TurnState.LISTENING, at_ms)


@dataclass
class Endpointer:
    base_silence_ms: int = 600
    min_silence_ms: int = 300
    max_silence_ms: int = 1200
    max_utterance_ms: int = 30_000

    def required_silence_ms(self, utterance_ms: int, transcript: str = "") -> int:
        """Adaptive endpoint: terminal punctuation / short commands end
        sooner; long utterances and trailing conjunctions wait longer."""
        req = self.base_silence_ms
        text = transcript.strip().lower()
        if text.endswith((".", "?", "!")):
            req -= 200
        if text.rsplit(" ", 1)[-1:] and text.rsplit(" ", 1)[-1] in {
                "and", "but", "so", "because", "the", "a", "to"}:
            req += 400
        if utterance_ms < 1200:
            req -= 150
        elif utterance_ms > 8000:
            req += 250
        return max(self.min_silence_ms, min(self.max_silence_ms, req))

    def should_endpoint(self, utterance_ms: int, silence_ms: int,
                        transcript: str = "") -> bool:
        if utterance_ms >= self.max_utterance_ms:
            return True
        return silence_ms >= self.required_silence_ms(utterance_ms, transcript)


@dataclass
class BargeInDetector:
    min_sustained_ms: int = 240
    echo_guard_ms: int = 120   # ignore mic energy right after TTS onset
    _speech_since_ms: int | None = None
    _agent_started_ms: int | None = None

    def agent_started(self, at_ms: int) -> None:
        self._agent_started_ms = at_ms
        self._speech_since_ms = None

    def observe(self, in_speech: bool, at_ms: int) -> bool:
        """Return True exactly once when sustained user speech should
        interrupt the agent."""
        if self._agent_started_ms is not None and \
                at_ms - self._agent_started_ms < self.echo_guard_ms:
            return False
        if not in_speech:
            self._speech_since_ms = None
            return False
        if self._speech_since_ms is None:
            self._speech_since_ms = at_ms
            return False
        if at_ms - self._speech_since_ms >= self.min_sustained_ms:
            self._speech_since_ms = None
            self._agent_started_ms = None
            return True
        return False
