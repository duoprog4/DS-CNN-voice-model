#!/usr/bin/env python3
"""Tests for tools/trim_clips.py.

Run with pytest, or directly:  python tools/test_trim_clips.py
"""
import array
import csv
import os
import sys
import tempfile
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trim_clips import (
    SAMPLE_RATE,
    center_pad,
    find_speech_bounds,
    peak_dbfs,
    process_dir,
    trim_file,
)


def _write_wav(path, samples, channels=1):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        if channels == 1:
            payload = array.array("h", samples).tobytes()
        else:
            interleaved = []
            for s in samples:
                interleaved.extend([s] * channels)
            payload = array.array("h", interleaved).tobytes()
        wf.writeframes(payload)


def _tone(n, amp=8000):
    return [amp if i % 2 == 0 else -amp for i in range(n)]


def test_find_bounds_trims_silence():
    samples = [0] * 8000 + _tone(8000) + [0] * 8000
    start, end = find_speech_bounds(samples)
    assert start == 8000 - SAMPLE_RATE // 10
    assert end == 16000 + SAMPLE_RATE // 10


def test_all_silence_returns_none():
    assert find_speech_bounds([0] * 24000) is None


def test_center_pad():
    padded = center_pad(array.array("h", [1] * 100), 200)
    assert len(padded) == 200
    assert list(padded[:50]) == [0] * 50
    assert list(padded[50:150]) == [1] * 100
    assert list(padded[150:]) == [0] * 50


def test_center_pad_longer_is_unchanged():
    samples = array.array("h", [1] * 300)
    assert center_pad(samples, 200) is samples


def test_peak_dbfs():
    assert peak_dbfs([0, 0]) == float("-inf")
    assert abs(peak_dbfs([16384]) + 6.02) < 0.1


def test_trim_file_writes_fixed_length():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "in.wav")
        dst = os.path.join(tmp, "out.wav")
        _write_wav(src, [0] * 8000 + _tone(8000) + [0] * 8000)
        row = trim_file(src, dst, "positive", "session_01")
        assert row is not None
        assert row["samples"] == 1200 * SAMPLE_RATE // 1000
        with wave.open(dst, "rb") as wf:
            assert wf.getnframes() == row["samples"]
            assert wf.getframerate() == SAMPLE_RATE


def test_process_dir_manifest_and_existing_skip():
    with tempfile.TemporaryDirectory() as tmp:
        indir = os.path.join(tmp, "raw")
        outdir = os.path.join(tmp, "out")
        os.makedirs(indir)
        _write_wav(os.path.join(indir, "utterance_001.wav"),
                   [0] * 8000 + _tone(8000) + [0] * 8000)
        _write_wav(os.path.join(indir, "utterance_002.wav"), [0] * 24000)
        counts = process_dir(indir, outdir, "positive", "session_01")
        assert counts == {"written": 1, "silent": 1, "existing": 0}
        assert os.path.exists(
            os.path.join(outdir, "session_01_utterance_001.wav"))
        with open(os.path.join(outdir, "manifest.csv"), newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["file"] == "session_01_utterance_001.wav"
        assert rows[0]["label"] == "positive"
        again = process_dir(indir, outdir, "positive", "session_01")
        assert again == {"written": 0, "silent": 1, "existing": 1}
        with open(os.path.join(outdir, "manifest.csv"), newline="") as f:
            assert len(list(csv.DictReader(f))) == 1


def test_stereo_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "stereo.wav")
        _write_wav(src, _tone(1000), channels=2)
        try:
            trim_file(src, os.path.join(tmp, "out.wav"), "positive", "s")
            assert False, "expected WavFormatError"
        except ValueError as e:
            assert "mono" in str(e)


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()