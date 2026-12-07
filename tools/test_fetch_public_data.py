#!/usr/bin/env python3
"""Tests for tools/fetch_public_data.py (offline).

Run with pytest, or directly:  python tools/test_fetch_public_data.py
"""
import csv
import os
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fetch_public_data import (
    esc50_category,
    stratified_pick,
    to_mono16_16k,
    write_clips,
)


def test_resample_stereo_44k_to_mono_16k():
    sr = 44100
    t = np.arange(sr) / sr
    mono = 0.5 * np.sin(2 * np.pi * 440 * t)
    stereo = np.stack([mono, mono], axis=1)
    out = to_mono16_16k(stereo, sr)
    assert abs(len(out) - 16000) <= 1
    assert out.typecode == "h"
    assert 14000 < max(out) < 17000


def test_passthrough_16k_mono():
    out = to_mono16_16k(np.array([0.0, 0.5, -0.5]), 16000)
    assert list(out) == [0, 16383, -16383]


def test_stratified_pick_round_robin():
    groups = {"a": [1, 2, 3], "b": [4], "c": [5, 6]}
    assert stratified_pick(groups, 4) == [1, 4, 5, 2]
    assert sorted(stratified_pick(groups, 100)) == [1, 2, 3, 4, 5, 6]


def test_esc50_category():
    assert esc50_category("1-100038-A-14.wav") == "14"


def _items(n):
    clip = to_mono16_16k(np.zeros(1600), 16000)
    return [(f"c{i}.wav", f"s{i}", lambda c=clip: c) for i in range(n)]


def test_write_clips_manifest_and_idempotent():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "other_neg")
        first = write_clips(_items(3), out, "other_neg")
        assert first == {"written": 3, "skipped": 0}
        again = write_clips(_items(3), out, "other_neg")
        assert again == {"written": 0, "skipped": 3}
        with open(os.path.join(out, "manifest.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3
        assert rows[0] == {"file": "c0.wav", "label": "other_neg",
                           "session": "s0", "samples": "1600"}
        with wave.open(os.path.join(out, "c0.wav")) as wf:
            assert wf.getframerate() == 16000 and wf.getnchannels() == 1


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
