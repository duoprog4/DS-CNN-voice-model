#!/usr/bin/env python3
"""Tests for tools/generate_tts_negatives.py (mocked synthesizer).

Run with pytest, or directly:  python tools/test_generate_tts_negatives.py
"""
import csv
import os
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from generate_tts_negatives import generate, plan_jobs, voice_id


def fake_synth(voice, text, rate):
    sr = 22050
    t = np.arange(int(sr * 0.6)) / sr
    return 0.4 * np.sin(2 * np.pi * 300 * t), sr


def test_plan_jobs_count_and_voices():
    jobs = plan_jobs(["a", "b"], ["x", "y", "z"], ["+0%"], 7)
    assert len(jobs) == 7
    assert {j[0] for j in jobs} == {"a", "b"}


def test_generate_outputs():
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [("en-US-GuyNeural", "banana bread", "+0%"),
                ("en-GB-RyanNeural", "banana bread", "+0%"),
                ("en-US-GuyNeural", "bread", "+0%")]
        counts = generate(tmp, fake_synth, jobs)
        assert counts["written"] == 3
        path = os.path.join(tmp, "tts_en_us_guyneural_001.wav")
        with wave.open(path) as wf:
            assert wf.getframerate() == 16000 and wf.getnchannels() == 1
            assert wf.getnframes() == 19200
        with open(os.path.join(tmp, "manifest.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows[0]["label"] == "other_neg"
        assert rows[0]["session"] == "tts_" + voice_id("en-US-GuyNeural")
        assert {r["session"] for r in rows} == {"tts_en_us_guyneural",
                                                "tts_en_gb_ryanneural"}
        again = generate(tmp, fake_synth, jobs)
        assert again["written"] == 0


def test_silent_synth_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        counts = generate(tmp, lambda v, t, r: (np.zeros(8000), 16000),
                          [("v", "banana bread", "+0%")])
        assert counts["written"] == 0


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
