# Architecture decision records — Cadence

## ADR-1: Policy layer separate from providers

**Context.** VAD/endpointing/barge-in policies are pure, deterministic, and provider-agnostic.

**Decision.** Swapping ASR/TTS vendors never changes floor-control behaviour; policies are unit-testable with simulated frames.

## ADR-2: Energy VAD as the reference implementation

**Context.** A neural VAD would be more robust in noise but adds a model dependency and opaque behaviour.

**Decision.** The reference core stays dependency-free and explainable; the policy layer (hysteresis, hangover, pre-roll) carries over unchanged to a neural detector.

## ADR-3: Drop late frames, declare gaps

**Context.** Playing late audio shifts the playout clock for the rest of the call.

**Decision.** Bounded latency wins over completeness; gaps are counted so concealment and quality metrics can react.

## ADR-4: Explicit per-stage latency budgets

**Context.** Turn latency is a sum owned by no single stage.

**Decision.** Each stage gets a budget and violation counter; TTFA is estimated from stage percentiles so regressions are attributable.
