# Cadence

A realtime voice agent runtime core: streaming frames, VAD, turn-taking, barge-in, and latency budgets.

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB)
![Tests](https://img.shields.io/badge/tests-unittest-2ea44f)
![Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-lightgrey)
![License](https://img.shields.io/badge/license-MIT-blue)

## Why this exists

Voice agents fail in the seams between models, not inside them. A reply
that starts 400 ms late feels broken; a user who cannot interrupt feels
trapped; an endpointer that cuts people off mid-sentence feels rude.
None of those problems are solved by a better LLM. They are solved by
the runtime around the models: frame handling, voice activity
detection, floor control, transcript hygiene, output chunking, and an
explicit latency budget per stage.

Cadence implements that runtime core in dependency-free Python so the
policies are readable, testable, and portable. ASR, LLM, and TTS are
labelled local mocks behind provider interfaces; the systems logic
(jitter buffering, hysteresis VAD, adaptive endpointing, barge-in,
partial/final merging, sentence chunking, budget tracking) is real.

## Features

| Capability | What it does | Where |
|---|---|---|
| Streaming frame pipeline | 20 ms frames, simulated or real, through every stage | `pipeline.py` |
| Jitter buffer | Reordering, bounded capacity, late/duplicate drops, gap declaration | `jitter.py` |
| Energy VAD | On/off hysteresis, hangover, pre-roll, click rejection, noise-floor EMA | `vad.py` |
| Turn-taking | Explicit state machine; illegal transitions raise | `turn.py` |
| Adaptive endpointing | Silence threshold adapts to utterance length and trailing words | `turn.py` |
| Barge-in | Sustained-speech requirement plus echo guard; coughs do not interrupt | `turn.py` |
| Transcript merging | Partials replace the volatile tail; finals commit and de-duplicate overlap | `transcripts.py` |
| TTS sentence chunking | Aggressive first clause for low time-to-first-audio; abbreviations/decimals safe | `transcripts.py` |
| Latency budgets | Per-stage p50/p95, violation counts, TTFA estimate vs total budget | `latency.py` |

## Architecture

```mermaid
flowchart LR
    Mic[Audio frames] --> JB[Jitter buffer]
    JB --> VAD[Energy VAD]
    VAD --> TM[Turn machine]
    TM --> EP[Endpointer]
    EP --> ASR[ASR provider<br/>mock local]
    ASR --> MERGE[Transcript merger]
    MERGE --> LLM[LLM token stream<br/>mock local]
    LLM --> CHUNK[Sentence chunker]
    CHUNK --> TTS[TTS provider<br/>mock local]
    VAD -. barge-in .-> TTS
    TM --> LAT[Latency budgets]
```

### Request flow

```mermaid
sequenceDiagram
    participant U as User
    participant V as VAD + Endpointer
    participant A as ASR (mock)
    participant L as LLM (mock)
    participant T as TTS (mock)
    U->>V: speech frames
    V-->>V: speech_start (with pre-roll)
    U->>V: trailing silence
    V->>A: endpoint reached
    A-->>V: partials, then final transcript
    V->>L: committed transcript
    L-->>T: token stream
    T-->>U: first clause audio (low TTFA)
    U->>V: speaks over agent
    V-->>T: barge-in after sustained speech: cancel
```

## Quickstart

No installs, no API keys. Python 3.11+ standard library only.

```bash
python3 demo.py                                  # end-to-end demo
python3 -m unittest discover -s tests -v         # full test suite
python3 benchmarks/bench.py                      # local benchmarks
```

Open `web/index.html` in a browser for the interactive product demo
(self-contained, no build step).

## Demo output

Captured from an actual run of `python3 demo.py` in this repository:

```text
Cadence demo - simulated call (mock ASR/LLM/TTS, local, no keys)
providers: mock-asr (local, deterministic) | mock-llm (local, deterministic) | mock-tts (local, simulated frames)
------------------------------------------------------------------------
   240ms  speech_start     pre_roll=5 frames
  2120ms  endpoint         utterance=1280ms silence=600ms
  2120ms  asr_partial      book a
  2120ms  asr_partial      book a flight to
  2120ms  asr_partial      book a flight to Pune tomorrow morning
  2120ms  asr_final        book a flight to Pune tomorrow morning
  2120ms  tts_first_audio  Sure, I found three flights to Pune tomorrow morning.
  2120ms  tts_chunk        (scheduled +3533ms) The earliest leaves at six and lands by eight.
  2120ms  tts_chunk        (scheduled +6599ms) Shall I hold the six o'clock option for you?
  2880ms  barge_in         TTS cancelled, floor to user
  3980ms  endpoint         utterance=640ms silence=460ms
  3980ms  asr_partial      actually make it the evening flight instead
  3980ms  asr_final        actually make it the evening flight instead
  3980ms  tts_first_audio  Done, switching to the evening flight.
  3980ms  tts_chunk        (scheduled +2533ms) It leaves at seven forty and I will email the itinerary.
------------------------------------------------------------------------
jitter buffer: JitterStats(received=250, released=250, dropped_late=0, dropped_overflow=0, duplicates=0, gaps=0, max_depth=7)
turn path: listening -> user_speaking -> thinking -> agent_speaking -> interrupted -> user_speaking -> thinking -> agent_speaking -> listening
latency endpointing  p50=530.0ms budget=600ms violations=0
latency asr_final    p50=140.0ms budget=200ms violations=0
latency llm_ttft     p50=280.0ms budget=350ms violations=0
latency tts_ttfa     p50=180.0ms budget=250ms violations=0
latency transport    p50=60.0ms budget=120ms violations=0
estimated time-to-first-audio p50: 1190.0ms (total budget 1250.0ms, mock stage timings)
```

## How it works

### Frames and the jitter buffer

Audio is processed as 20 ms frames of normalized float samples.
Network audio arrives reordered, so frames first enter a bounded
jitter buffer that releases them strictly in sequence order at their
playout deadline. A frame that arrives after its slot is dropped: a
late frame is worse than a gap, because playing it shifts everything
after it. A missing sequence number blocks release only until the
frame behind it passes its deadline, at which point the gap is
declared and counted (bounded head-of-line blocking) so packet-loss
concealment can fill silence instead of stalling the call.

### Voice activity detection

The energy VAD uses separate on/off thresholds (hysteresis), so a
signal hovering near one threshold does not flap between speech and
silence every frame. Three more mechanisms matter in practice:
hangover holds speech for a few frames after energy drops, so stop
consonants do not chop words; a minimum speech duration rejects
clicks and keyboard taps; and a pre-roll ring retains the frames
before onset, because detection always lags the true start of speech
and ASR loses the first phoneme without them. A slow noise-floor EMA
tracks quiet frames only, so speech never raises its own floor.

### Floor control: endpointing and barge-in

The turn machine makes floor ownership explicit
(`listening -> user_speaking -> thinking -> agent_speaking`, with
`interrupted` for barge-in) and raises on illegal transitions instead
of corrupting state silently. Endpointing adapts: a short command
ending in terminal punctuation endpoints sooner than a long utterance
trailing off on "and", because the cost of waiting and the cost of
truncating are different in those two cases. Barge-in requires
sustained user speech (default 240 ms) outside an echo-guard window
after TTS onset, so a cough or the agent's own voice leaking into the
microphone does not cancel a reply.

### Transcripts in, chunks out

Streaming ASR partials rewrite their own tail; the merger keeps
committed text immutable, replaces only the volatile tail, and
de-duplicates the overlap when a final repeats words already
committed. On the output side, waiting for a complete LLM reply
before starting TTS is the largest avoidable time-to-first-audio
cost, so the chunker emits the first speakable clause aggressively
and then settles into sentences, without splitting abbreviations,
decimals, or initials, and with a hard length cap.

### Latency budgets

Each stage (endpointing, ASR final, LLM time-to-first-token, TTS
time-to-first-audio, transport) has an explicit millisecond budget.
The tracker records samples, computes p50/p95 by linear
interpolation, counts violations, and estimates time-to-first-audio
as the sum of stage percentiles on the critical path. A budget nobody
measures is a hope; this makes the sum visible per turn.

## Module map

| Module | Responsibility |
|---|---|
| `src/cadence/vad.py` | Frames, RMS/dBFS, energy VAD with hysteresis, hangover, pre-roll |
| `src/cadence/jitter.py` | Bounded reorder buffer with gap/late/duplicate accounting |
| `src/cadence/turn.py` | Turn state machine, adaptive endpointer, barge-in detector |
| `src/cadence/transcripts.py` | ASR partial/final merger; LLM-to-TTS sentence chunker |
| `src/cadence/latency.py` | Stage budgets, percentiles, TTFA estimation |
| `src/cadence/pipeline.py` | End-to-end simulated call; labelled mock providers, env gating |

## Design tradeoffs

| Decision | Choice | Tradeoff |
|---|---|---|
| Energy VAD vs neural VAD | Energy + hysteresis/hangover | Zero dependencies, deterministic, explainable; less robust in noise than a model like Silero |
| Adaptive vs fixed endpoint | Adaptive silence threshold | Fewer truncations on long turns, less dead air on commands; more tuning surface |
| First-clause TTS chunking | Aggressive first chunk | Lowest TTFA; risk of awkward prosody if the clause is cut badly |
| Drop late frames | Bounded jitter buffer | Stable playout clock; occasional audible gaps under heavy loss |
| Mock providers by default | Env-gated real providers | Tests/demo need no keys; production must wire real ASR/TTS explicitly |

## Production mapping

This repository is the readable core, not a deployed service. The
honest mapping to production is:

| Concern | This repo | Production mapping |
|---|---|---|
| Transport | Simulated frames | WebRTC (e.g. LiveKit / Pipecat-style pipeline) or telephony media streams |
| VAD | Energy VAD in this repo | Neural VAD (Silero) with the same hysteresis/hangover policy layer |
| ASR/TTS/LLM | Labelled local mocks | Streaming providers behind the same interfaces, selected by env vars |
| Echo handling | Echo-guard window | Acoustic echo cancellation in the transport layer |
| Latency tracking | In-process tracker | Export stage histograms to your metrics system; alert on p95 budget burn |
| Concurrency | Single-call pipeline object | One pipeline per call, sharded across workers; frame path stays allocation-light |

## Benchmarks (local)

Measured with `benchmarks/bench.py` on the development machine for
this repository. Local numbers for relative intuition only — not
production capacity claims.

```text
VAD process (20ms frames)             20000 ops    2240.5 ms         8,927 ops/s
jitter push+flush                     20000 ops     216.8 ms        92,254 ops/s
sentence chunker tokens               14001 ops     898.3 ms        15,586 ops/s
```

## Security notes

- No audio leaves the process in this repo: frames are simulated and
  providers are local mocks. Real provider keys belong in environment
  variables (see `.env.example`), never in code or logs.
- Transcripts are user data. The pipeline logs event kinds and, in the
  demo, transcript text; production deployments should redact or
  disable transcript logging and set a retention policy.
- Barge-in and endpointing thresholds are a denial-of-service surface
  in miniature: a caller who never stops talking hits the maximum
  utterance cap (30 s default) instead of holding the floor forever.
- The jitter buffer is capacity-bounded, so a flooding sender cannot
  grow memory without limit; overflow is dropped and counted.

See also `THREAT_MODEL.md`.

## Testing

The suite (`tests/`) covers the core policies, edge cases, and
property-style checks (randomized inputs with invariant assertions)
using only `unittest`:

```bash
python3 -m unittest discover -s tests -v
```

CI (`.github/workflows/ci.yml`) runs Ruff, the tests on Python
3.11/3.12, and a demo smoke test on every push.

## Repository layout

```text
src/cadence/     core library (stdlib only)
tests/              unittest suite
demo.py             end-to-end CLI demo (labelled mocks/simulation)
benchmarks/         local micro-benchmarks
web/index.html      self-contained interactive product demo
docs/               ARCHITECTURE.md, DECISIONS.md (ADRs)
THREAT_MODEL.md     threats and mitigations
Dockerfile          python:3.12-slim, non-root, runs the demo
```

## Roadmap

- [ ] Neural VAD adapter behind the existing policy layer
- [ ] Word-level ASR timestamps for tighter endpointing
- [ ] Speculative LLM start on high-confidence partials, with rollback
- [ ] Per-call latency histogram export (Prometheus/OTLP-shaped)
- [ ] Multi-party floor control (more than two speakers)

## Interview Q&A

**Q: Why hysteresis in the VAD instead of one threshold?**

A single threshold flaps when signal energy hovers near it, producing rapid speech/silence oscillation that breaks endpointing. Separate on/off thresholds plus hangover make state changes deliberate: hard to start, harder to stop.

**Q: How do you decide the user has finished speaking?**

Endpointing combines trailing silence with context: utterance length and the transcript tail. Short commands and terminal punctuation endpoint sooner; trailing conjunctions wait longer. A maximum utterance cap bounds the worst case.

**Q: What stops the agent interrupting itself via echo?**

Two guards: an echo-guard window right after TTS onset during which mic energy is ignored, and a sustained-speech requirement (240 ms) so brief leakage or a cough never triggers barge-in. Production adds real AEC in transport.

**Q: Where does time-to-first-audio actually go?**

Endpointing silence, ASR finalization, LLM time-to-first-token, TTS synthesis of the first chunk, and transport. The budget tracker measures each stage separately because optimizing the wrong stage (e.g. a faster LLM while endpointing waits 900 ms) changes nothing users feel.

**Q: Why chunk TTS input at clause boundaries?**

TTS cannot start until it has text. Emitting the first clause as soon as it is speakable overlaps LLM generation with audio playback, which is the single biggest TTFA win available without speculative generation.

## License

MIT — see `LICENSE`. Built by Om Durdi.
