# Architecture — Cadence

A realtime voice agent runtime core: streaming frames, VAD, turn-taking, barge-in, and latency budgets.

## Context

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

## Component diagram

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

## Sequence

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

## Modules

| Module | Responsibility |
|---|---|
| `src/cadence/vad.py` | Frames, RMS/dBFS, energy VAD with hysteresis, hangover, pre-roll |
| `src/cadence/jitter.py` | Bounded reorder buffer with gap/late/duplicate accounting |
| `src/cadence/turn.py` | Turn state machine, adaptive endpointer, barge-in detector |
| `src/cadence/transcripts.py` | ASR partial/final merger; LLM-to-TTS sentence chunker |
| `src/cadence/latency.py` | Stage budgets, percentiles, TTFA estimation |
| `src/cadence/pipeline.py` | End-to-end simulated call; labelled mock providers, env gating |

## Data flow and invariants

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

## Production mapping

| Concern | This repo | Production mapping |
|---|---|---|
| Transport | Simulated frames | WebRTC (e.g. LiveKit / Pipecat-style pipeline) or telephony media streams |
| VAD | Energy VAD in this repo | Neural VAD (Silero) with the same hysteresis/hangover policy layer |
| ASR/TTS/LLM | Labelled local mocks | Streaming providers behind the same interfaces, selected by env vars |
| Echo handling | Echo-guard window | Acoustic echo cancellation in the transport layer |
| Latency tracking | In-process tracker | Export stage histograms to your metrics system; alert on p95 budget burn |
| Concurrency | Single-call pipeline object | One pipeline per call, sharded across workers; frame path stays allocation-light |

## Failure modes

- Invalid inputs raise typed errors at the boundary rather than
  corrupting state (see the test suite for the enumerated cases).
- Mock/simulated components are labelled in code, demo output, and
  docs; nothing in the core silently pretends to be a real provider.
- The core is deterministic given the same inputs, which is what
  makes the property-style tests and reproducible demos possible.

## Non-goals

- No network server, persistence layer, or vendor SDK in the core;
  those are production mappings, documented above, not hidden stubs.
- No claim of production scale: benchmarks are local and labelled.
