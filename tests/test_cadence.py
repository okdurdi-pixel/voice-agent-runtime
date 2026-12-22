import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cadence import (  # noqa: E402
    BargeInDetector,
    Endpointer,
    EnergyVad,
    IllegalTransition,
    JitterBuffer,
    LatencyTracker,
    MockAsr,
    MockLlm,
    SentenceChunker,
    TranscriptMerger,
    TurnMachine,
    TurnState,
    VadConfig,
    VoicePipeline,
    chunk_text,
    percentile,
    silence_frame,
    sine_frame,
)


def speech(seq, t, amp=0.4):
    return sine_frame(seq, t, amp)


class VadTests(unittest.TestCase):
    def test_detects_speech_after_min_frames(self):
        vad = EnergyVad()
        events = [vad.process(speech(i, i * 20)) for i in range(10)]
        kinds = [e.kind for e in events if e]
        self.assertEqual(kinds, ["speech_start"])
        self.assertTrue(vad.in_speech)

    def test_click_rejected(self):
        vad = EnergyVad()
        vad.process(speech(0, 0))
        vad.process(silence_frame(1, 20))
        self.assertFalse(vad.in_speech)

    def test_hangover_holds_speech(self):
        vad = EnergyVad(VadConfig(hangover_frames=5))
        for i in range(5):
            vad.process(speech(i, i * 20))
        for i in range(5, 9):  # 4 silent frames < hangover
            self.assertIsNone(vad.process(silence_frame(i, i * 20)))
        self.assertTrue(vad.in_speech)
        ev = vad.process(silence_frame(9, 180))
        self.assertEqual(ev.kind, "speech_end")

    def test_hysteresis_band_keeps_speech(self):
        # Amplitude whose dBFS sits between off (-45) and on (-38):
        # rms = amp/sqrt(2); amp=0.012 -> about -41.4 dBFS.
        vad = EnergyVad()
        for i in range(5):
            vad.process(speech(i, i * 20, amp=0.4))
        for i in range(5, 30):
            vad.process(speech(i, i * 20, amp=0.012))
        self.assertTrue(vad.in_speech)

    def test_hysteresis_band_does_not_start_speech(self):
        vad = EnergyVad()
        for i in range(30):
            self.assertIsNone(vad.process(speech(i, i * 20, amp=0.012)))
        self.assertFalse(vad.in_speech)

    def test_pre_roll_returned(self):
        vad = EnergyVad(VadConfig(pre_roll_frames=4))
        for i in range(6):
            vad.process(silence_frame(i, i * 20))
        ev = None
        for i in range(6, 12):
            ev = vad.process(speech(i, i * 20)) or ev
        self.assertIsNotNone(ev)
        self.assertLessEqual(len(ev.pre_roll), 4)

    def test_invalid_config_raises(self):
        with self.assertRaises(ValueError):
            VadConfig(on_threshold_dbfs=-50, off_threshold_dbfs=-40)

    def test_frame_metrics(self):
        f = sine_frame(0, 0, 0.5)
        self.assertAlmostEqual(f.duration_ms, 20.0)
        self.assertGreater(f.dbfs, -12)
        self.assertEqual(silence_frame(0, 0).dbfs, -120.0)


class JitterTests(unittest.TestCase):
    def test_reorders_frames(self):
        jb = JitterBuffer(target_delay_ms=0)
        for seq in [2, 0, 1, 3]:
            jb.push(silence_frame(seq, seq * 20))
        out = jb.pop_ready(10_000)
        self.assertEqual([f.seq for f in out], [0, 1, 2, 3])

    def test_late_and_duplicate_dropped(self):
        jb = JitterBuffer(target_delay_ms=0)
        jb.push(silence_frame(0, 0))
        jb.pop_ready(100)
        self.assertFalse(jb.push(silence_frame(0, 0)))       # late
        jb.push(silence_frame(5, 100))
        self.assertFalse(jb.push(silence_frame(5, 100)))     # duplicate
        self.assertEqual(jb.stats.dropped_late, 1)
        self.assertEqual(jb.stats.duplicates, 1)

    def test_gap_declared_after_deadline(self):
        jb = JitterBuffer(target_delay_ms=100)
        jb.push(silence_frame(0, 0))
        jb.push(silence_frame(2, 40))  # seq 1 lost
        out = jb.pop_ready(1000)
        self.assertEqual([f.seq for f in out], [0, 2])
        self.assertEqual(jb.stats.gaps, 1)

    def test_overflow_bounded(self):
        jb = JitterBuffer(capacity_frames=3)
        results = [jb.push(silence_frame(i, i * 20)) for i in range(6)]
        self.assertEqual(results.count(True), 3)
        self.assertEqual(jb.stats.dropped_overflow, 3)

    def test_property_random_reorder_never_loses_order(self):
        rng = random.Random(7)
        for _ in range(50):
            seqs = list(range(40))
            rng.shuffle(seqs)
            jb = JitterBuffer(capacity_frames=100, target_delay_ms=0)
            for s in seqs:
                jb.push(silence_frame(s, s * 20))
            out = [f.seq for f in jb.flush()]
            self.assertEqual(out, sorted(out))
            self.assertEqual(len(out), 40)


class TurnTests(unittest.TestCase):
    def test_legal_path_and_illegal_transition(self):
        m = TurnMachine()
        m.start_listening(0)
        m.transition(TurnState.USER_SPEAKING, 10)
        with self.assertRaises(IllegalTransition):
            m.transition(TurnState.AGENT_SPEAKING, 20)

    def test_endpointer_adapts(self):
        e = Endpointer()
        self.assertLess(e.required_silence_ms(800, "yes."),
                        e.required_silence_ms(9000, "and then I was thinking and"))
        self.assertTrue(e.should_endpoint(31_000, 0))  # max utterance cap
        self.assertFalse(e.should_endpoint(2000, 100))

    def test_barge_in_requires_sustained_speech(self):
        b = BargeInDetector(min_sustained_ms=240, echo_guard_ms=100)
        b.agent_started(0)
        self.assertFalse(b.observe(True, 50))    # echo guard
        self.assertFalse(b.observe(True, 200))   # starts clock
        self.assertFalse(b.observe(True, 300))   # not yet sustained
        self.assertTrue(b.observe(True, 500))    # sustained -> interrupt

    def test_barge_in_cough_does_not_interrupt(self):
        b = BargeInDetector(min_sustained_ms=240, echo_guard_ms=0)
        b.agent_started(0)
        b.observe(True, 100)
        self.assertFalse(b.observe(False, 180))
        self.assertFalse(b.observe(True, 400))


class TranscriptChunkTests(unittest.TestCase):
    def test_partial_replaces_tail_final_commits(self):
        m = TranscriptMerger()
        m.apply_partial("book a fligh")
        self.assertEqual(m.apply_partial("book a flight"), "book a flight")
        self.assertEqual(m.apply_final("book a flight to Pune."),
                         "book a flight to Pune.")

    def test_final_overlap_deduped(self):
        m = TranscriptMerger()
        m.apply_final("book a flight")
        self.assertEqual(m.apply_final("flight to Pune tomorrow"),
                         "book a flight to Pune tomorrow")

    def test_chunker_first_chunk_is_early_clause(self):
        c = SentenceChunker()
        chunks = []
        text = ("Sure, I can book that for you. The cheapest option "
                "leaves at six in the morning and lands by eight.")
        for tok in text.split(" "):
            chunks.extend(c.feed(tok + " "))
        chunks.extend(c.flush())
        self.assertTrue(chunks[0].startswith("Sure,"))
        self.assertEqual(" ".join(chunks).replace("  ", " ").strip(),
                         "Sure, I can book that for you. The cheapest option "
                         "leaves at six in the morning and lands by eight.")

    def test_chunker_keeps_abbreviations_and_decimals(self):
        chunks = chunk_text("Dr. Rao quoted 3.5 lakh for the full project. "
                            "That includes support for a year.")
        self.assertTrue(any("Dr. Rao quoted 3.5 lakh" in c for c in chunks))

    def test_chunker_max_length_cap(self):
        chunks = chunk_text("word " * 200, max_chars=80)
        self.assertTrue(all(len(c) <= 80 for c in chunks))
        self.assertGreater(len(chunks), 3)


class LatencyPipelineTests(unittest.TestCase):
    def test_percentile_interpolation(self):
        self.assertEqual(percentile([10], 95), 10)
        self.assertAlmostEqual(percentile([0, 100], 50), 50)
        with self.assertRaises(ValueError):
            percentile([], 50)

    def test_budget_violations_and_ttfa(self):
        t = LatencyTracker()
        self.assertTrue(t.record("asr_final", 120))
        self.assertFalse(t.record("asr_final", 900))
        t.record("llm_ttft", 300)
        report = t.report()
        self.assertGreater(report["estimated_ttfa_p50_ms"], 0)
        with self.assertRaises(KeyError):
            t.record("nope", 1)

    def test_pipeline_full_turn(self):
        frames, seq = [], 0
        for _i in range(10):   # silence
            frames.append(silence_frame(seq, seq * 20))
            seq += 1
        for _i in range(60):   # user speaks 1.2s
            frames.append(speech(seq, seq * 20))
            seq += 1
        for _i in range(80):   # silence -> endpoint -> agent speaks
            frames.append(silence_frame(seq, seq * 20))
            seq += 1
        pipe = VoicePipeline(
            asr=MockAsr(["book a flight to Pune tomorrow morning"]),
            llm=MockLlm(["Sure, I found three options for tomorrow morning. "
                         "The earliest leaves at six."]))
        events = pipe.run_frames(frames)
        kinds = [e.kind for e in events]
        for expected in ("speech_start", "endpoint", "asr_final",
                         "tts_first_audio"):
            self.assertIn(expected, kinds)
        final = [e for e in events if e.kind == "asr_final"][0]
        self.assertIn("Pune", final.detail)


if __name__ == "__main__":
    unittest.main()
