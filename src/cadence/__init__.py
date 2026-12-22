"""Cadence: realtime voice agent runtime core (mock providers labelled)."""
from .jitter import JitterBuffer, JitterStats
from .latency import LatencyTracker, StageBudget, percentile
from .pipeline import MockAsr, MockLlm, MockTts, VoicePipeline, provider_from_env
from .transcripts import SentenceChunker, TranscriptMerger, chunk_text
from .turn import (BargeInDetector, Endpointer, IllegalTransition, TurnMachine,
                   TurnState)
from .vad import AudioFrame, EnergyVad, VadConfig, silence_frame, sine_frame

__all__ = [
    "AudioFrame", "BargeInDetector", "Endpointer", "EnergyVad",
    "IllegalTransition", "JitterBuffer", "JitterStats", "LatencyTracker",
    "MockAsr", "MockLlm", "MockTts", "SentenceChunker", "StageBudget",
    "TranscriptMerger", "TurnMachine", "TurnState", "VadConfig",
    "VoicePipeline", "chunk_text", "percentile", "provider_from_env",
    "silence_frame", "sine_frame",
]
__version__ = "0.1.0"
