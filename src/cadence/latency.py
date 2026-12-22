"""Per-stage latency budgets: ASR / LLM / TTS / transport.

A voice agent feels broken above roughly a second of turn latency,
and no single stage owns that second. Each stage gets an explicit
budget; the tracker records samples, computes percentiles, flags
budget violations, and estimates time-to-first-audio (TTFA) as the
sum of stage medians on the critical path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def percentile(values: list[float], p: float) -> float:
    if not values:
        raise ValueError("percentile of empty sample")
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (p / 100.0) * (len(s) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return s[int(rank)]
    return s[lo] + (s[hi] - s[lo]) * (rank - lo)


@dataclass
class StageBudget:
    name: str
    budget_ms: float
    samples: list[float] = field(default_factory=list)

    def record(self, ms: float) -> bool:
        if ms < 0:
            raise ValueError("latency cannot be negative")
        self.samples.append(ms)
        return ms <= self.budget_ms

    @property
    def violations(self) -> int:
        return sum(1 for s in self.samples if s > self.budget_ms)

    def summary(self) -> dict:
        if not self.samples:
            return {"stage": self.name, "budget_ms": self.budget_ms, "n": 0}
        return {
            "stage": self.name, "budget_ms": self.budget_ms,
            "n": len(self.samples),
            "p50_ms": round(percentile(self.samples, 50), 1),
            "p95_ms": round(percentile(self.samples, 95), 1),
            "max_ms": round(max(self.samples), 1),
            "violations": self.violations,
            "violation_rate": round(self.violations / len(self.samples), 3),
        }


@dataclass
class LatencyTracker:
    budgets: dict[str, StageBudget] = field(default_factory=lambda: {
        "endpointing": StageBudget("endpointing", 600),
        "asr_final": StageBudget("asr_final", 200),
        "llm_ttft": StageBudget("llm_ttft", 350),
        "tts_ttfa": StageBudget("tts_ttfa", 250),
        "transport": StageBudget("transport", 120),
    })
    total_budget_ms: float = 1250.0

    def record(self, stage: str, ms: float) -> bool:
        if stage not in self.budgets:
            raise KeyError(f"unknown stage {stage!r}")
        return self.budgets[stage].record(ms)

    def estimated_ttfa_ms(self, p: float = 50) -> float:
        """Critical-path estimate: sum of stage percentiles."""
        total = 0.0
        for b in self.budgets.values():
            if b.samples:
                total += percentile(b.samples, p)
        return round(total, 1)

    def report(self) -> dict:
        est = self.estimated_ttfa_ms(50)
        return {
            "stages": [b.summary() for b in self.budgets.values()],
            "estimated_ttfa_p50_ms": est,
            "estimated_ttfa_p95_ms": self.estimated_ttfa_ms(95),
            "total_budget_ms": self.total_budget_ms,
            "within_budget_p50": est <= self.total_budget_ms,
        }
