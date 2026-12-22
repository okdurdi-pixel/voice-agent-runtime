# Threat model — Cadence

Scope: the runtime core in this repository. Simulated frames and mock
providers only; no network, no persistence.

| Threat | Mitigation in this repo | Production responsibility |
|---|---|---|
| Caller holds the floor indefinitely | Max utterance cap in the endpointer | Per-call duration and cost limits |
| Frame flooding exhausts memory | Capacity-bounded jitter buffer, overflow counted | Transport rate limits, per-call quotas |
| Transcript leakage via logs | Demo logs are local; docs call out redaction | Log redaction, retention policy, access control |
| Provider key exposure | Keys only via env vars; mocks need none | Secret manager, key rotation, scoped keys |
| Echo/self-interruption abuse | Echo guard + sustained-speech barge-in | Acoustic echo cancellation |
| Audio injection (played recordings) | Out of scope for the core | Liveness/consent checks at the product layer |
