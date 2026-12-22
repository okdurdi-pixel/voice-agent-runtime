#!/usr/bin/env python3
"""Cadence demo: a simulated two-turn call with a barge-in.

All providers are labelled mocks (local, deterministic, no network,
no API keys). Frames are simulated sine/silence, including a few
deliberately reordered frames for the jitter buffer.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from cadence import MockAsr, MockLlm, VoicePipeline, silence_frame, sine_frame  # noqa: E402


def build_frames():
    frames, seq = [], 0

    def add(kind, count, amp=0.4):
        nonlocal seq
        for _ in range(count):
            frames.append(sine_frame(seq, seq * 20, amp) if kind == "speech"
                          else silence_frame(seq, seq * 20))
            seq += 1

    add("silence", 10)
    add("speech", 60)      # user: 1.2s utterance
    add("silence", 60)     # endpoint, agent starts speaking
    add("speech", 40)      # user barges in over the agent
    add("silence", 80)     # endpoint again, second reply
    # Simulate network reordering of a small window.
    frames[30], frames[33] = frames[33], frames[30]
    frames[31], frames[32] = frames[32], frames[31]
    return frames


def main():
    pipe = VoicePipeline(
        asr=MockAsr(["book a flight to Pune tomorrow morning",
                     "actually make it the evening flight instead"]),
        llm=MockLlm([
            "Sure, I found three flights to Pune tomorrow morning. "
            "The earliest leaves at six and lands by eight. "
            "Shall I hold the six o'clock option for you?",
            "Done, switching to the evening flight. "
            "It leaves at seven forty and I will email the itinerary.",
        ]))
    print("Cadence demo - simulated call (mock ASR/LLM/TTS, local, no keys)")
    print(f"providers: {pipe.asr.label} | {pipe.llm.label} | {pipe.tts.label}")
    print("-" * 72)
    for ev in pipe.run_frames(build_frames()):
        print(f"{ev.at_ms:>6}ms  {ev.kind:<16} {ev.detail}")
    pipe.finish(9999)
    print("-" * 72)
    print(f"jitter buffer: {pipe.jitter.stats}")
    print(f"turn path: {' -> '.join(t[1].value for t in pipe.turns.history)}")
    report = pipe.latency.report()
    for s in report["stages"]:
        if s["n"]:
            print(f"latency {s['stage']:<12} p50={s['p50_ms']}ms "
                  f"budget={s['budget_ms']}ms violations={s['violations']}")
    print(f"estimated time-to-first-audio p50: "
          f"{report['estimated_ttfa_p50_ms']}ms "
          f"(total budget {report['total_budget_ms']}ms, mock stage timings)")


if __name__ == "__main__":
    main()
