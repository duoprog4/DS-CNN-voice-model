#!/usr/bin/env python3
"""Tests for tools/segment_utterances.py.

Run with pytest, or directly:  python tools/test_segment_utterances.py
"""
import array
import csv
import os
import sys
import tempfile
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from capture_serial import STATUS_NAME, write_status
from segment_utterances import (
    CaptureGapError,
    condition_stream,
    find_utterances,
    segment_session,
    stitch_session,
)
from trim_clips import SAMPLE_RATE, write_wav


def _silence(seconds):
    return [0] * int(SAMPLE_RATE * seconds)


def _tone(seconds, amp=8000):
    n = int(SAMPLE_RATE * seconds)
    return [amp if i % 2 == 0 else -amp for i in range(n)]


def _stream(*parts):
    samples = []
    for part in parts:
        samples.extend(part)
    return array.array("h", samples)


def _write_session(indir, frames):
    os.makedirs(indir, exist_ok=True)
    for index, samples in enumerate(frames, 1):
        write_wav(os.path.join(indir, f"utterance_{index:03d}.wav"), samples)


def _manifest_rows(outdir):
    with open(os.path.join(outdir, "manifest.csv"), newline="") as f:
        return list(csv.DictReader(f))


def test_splits_on_silence():
    stream = _stream(_silence(1.0), _tone(0.8), _silence(1.0),
                     _tone(0.8), _silence(1.0))
    spans = find_utterances(stream)
    pad = SAMPLE_RATE * 150 // 1000
    assert len(spans) == 2
    assert spans[0] == {"start": 16000 - pad, "end": 28800 + pad,
                        "speech_start": 16000, "speech_end": 28800}
    assert spans[1] == {"start": 44800 - pad, "end": 57600 + pad,
                        "speech_start": 44800, "speech_end": 57600}


def test_short_blip_is_dropped():
    stream = _stream(_silence(1.0), _tone(0.1), _silence(1.0))
    assert find_utterances(stream) == []


def test_close_tones_merge():
    stream = _stream(_silence(1.0), _tone(0.8), _silence(0.2),
                     _tone(0.8), _silence(1.0))
    spans = find_utterances(stream)
    assert len(spans) == 1
    assert spans[0]["speech_start"] == 16000
    assert spans[0]["speech_end"] == 44800


def test_empty_stream():
    assert find_utterances(array.array("h")) == []


def test_padding_never_overlaps():
    stream = _stream(_silence(1.0), _tone(0.8), _silence(0.2),
                     _tone(0.8), _silence(1.0))
    spans = find_utterances(stream, min_silence_ms=100, pad_ms=150)
    mid = (28800 + 32000) // 2
    assert len(spans) == 2
    assert spans[0]["end"] <= spans[1]["start"]
    assert spans[0]["end"] == mid
    assert spans[1]["start"] == mid


def test_stitch_uses_natural_order():
    with tempfile.TemporaryDirectory() as tmp:
        write_wav(os.path.join(tmp, "utterance_10.wav"),
                  array.array("h", [10] * 100))
        write_wav(os.path.join(tmp, "utterance_2.wav"),
                  array.array("h", [2] * 100))
        names, stream = stitch_session(tmp)
        assert names == ["utterance_2.wav", "utterance_10.wav"]
        assert stream[0] == 2
        assert stream[100] == 10


def test_empty_session_raises_file_not_found():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            stitch_session(tmp)
            assert False, "expected FileNotFoundError"
        except FileNotFoundError as e:
            assert "no WAV files" in str(e)


def test_stereo_file_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        with wave.open(os.path.join(tmp, "utterance_001.wav"), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(array.array("h", [100] * 2000).tobytes())
        try:
            stitch_session(tmp)
            assert False, "expected WavFormatError"
        except ValueError as e:
            assert "mono" in str(e)


def test_segment_session_writes_clips_and_manifest():
    with tempfile.TemporaryDirectory() as tmp:
        indir = os.path.join(tmp, "raw")
        outdir = os.path.join(tmp, "out")
        frame = _stream(_silence(1.0), _tone(0.8), _silence(1.2))
        _write_session(indir, [frame, frame])
        counts = segment_session(indir, outdir, "positive", "session_01")
        assert counts["utterances"] == 2
        assert counts["written"] == 2
        assert counts["skipped"] == 0
        assert counts["short"] == 0
        rows = _manifest_rows(outdir)
        assert [r["file"] for r in rows] == ["session_01_utt_001.wav",
                                             "session_01_utt_002.wav"]
        assert all(r["label"] == "positive" for r in rows)
        assert all(int(r["samples"]) == 1200 * SAMPLE_RATE // 1000
                   for r in rows)
        again = segment_session(indir, outdir, "positive", "session_01")
        assert again["written"] == 0
        assert again["skipped"] == 2
        assert len(_manifest_rows(outdir)) == 2


def test_overwrite_replaces_manifest_rows():
    with tempfile.TemporaryDirectory() as tmp:
        indir = os.path.join(tmp, "raw")
        outdir = os.path.join(tmp, "out")
        _write_session(indir, [_stream(_silence(1.0), _tone(0.8),
                                       _silence(1.2))])
        segment_session(indir, outdir, "positive", "s")
        counts = segment_session(indir, outdir, "positive", "s",
                                 overwrite=True)
        assert counts["written"] == 1
        rows = _manifest_rows(outdir)
        assert len(rows) == 1
        assert rows[0]["file"] == "s_utt_001.wav"


def test_short_clip_is_flagged():
    with tempfile.TemporaryDirectory() as tmp:
        indir = os.path.join(tmp, "raw")
        outdir = os.path.join(tmp, "out")
        _write_session(indir, [_stream(_silence(1.0), _tone(0.3),
                                       _silence(1.7))])
        counts = segment_session(indir, outdir, "positive", "s")
        assert counts["utterances"] == 1
        assert counts["short"] == 1


def test_dropped_frames_block_segmentation():
    with tempfile.TemporaryDirectory() as tmp:
        indir = os.path.join(tmp, "raw")
        outdir = os.path.join(tmp, "out")
        _write_session(indir, [_stream(_silence(1.0), _tone(0.8),
                                       _silence(1.2))])
        write_status(os.path.join(indir, STATUS_NAME), "COM4", 115200, 1, 2)
        try:
            segment_session(indir, outdir, "positive", "s")
            assert False, "expected CaptureGapError"
        except CaptureGapError as e:
            assert "2 dropped frame" in str(e)
        assert not os.path.exists(outdir)
        counts = segment_session(indir, outdir, "positive", "s",
                                 allow_gaps=True)
        assert counts["utterances"] == 1


def test_clean_status_allows_segmentation():
    with tempfile.TemporaryDirectory() as tmp:
        indir = os.path.join(tmp, "raw")
        outdir = os.path.join(tmp, "out")
        _write_session(indir, [_stream(_silence(1.0), _tone(0.8),
                                       _silence(1.2))])
        write_status(os.path.join(indir, STATUS_NAME), "COM4", 115200, 1, 0)
        counts = segment_session(indir, outdir, "positive", "s")
        assert counts["written"] == 1


def test_dry_run_writes_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        indir = os.path.join(tmp, "raw")
        outdir = os.path.join(tmp, "out")
        _write_session(indir, [_stream(_silence(1.0), _tone(0.8),
                                       _silence(1.2))])
        counts = segment_session(indir, outdir, "positive", "s", dry_run=True)
        assert counts["utterances"] == 1
        assert counts["written"] == 0
        assert not os.path.exists(outdir)


def test_condition_stream_removes_dc_and_applies_gain():
    import math

    # 1 s of strong DC + 20 Hz rumble plus a 1 kHz speech-band tone
    n = SAMPLE_RATE
    samples = array.array(
        "h",
        [
            int(
                3000
                + 2000 * math.sin(2.0 * math.pi * 20.0 * i / SAMPLE_RATE)
                + 1000 * math.sin(2.0 * math.pi * 1000.0 * i / SAMPLE_RATE)
            )
            for i in range(n)
        ],
    )
    out = condition_stream(samples, highpass_hz=120.0, gain=4.0)
    assert len(out) == n
    # Steady-state second half: DC/rumble removed, 1 kHz tone boosted ~4x (~4000 peak)
    tail = out[n // 2 :]
    assert abs(sum(tail) / len(tail)) < 20.0
    assert 3500 <= max(abs(v) for v in tail) <= 4500


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()