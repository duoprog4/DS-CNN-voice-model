#!/usr/bin/env python3
"""Round-trip tests for the capture serial parser (tools/capture_serial.py).

Run with pytest, or directly:  python tools/test_capture_serial.py
"""
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from capture_serial import (
    MAX_SAMPLES,
    STATUS_NAME,
    FrameError,
    compute_checksum,
    frame_levels_dbfs,
    level_tag,
    parse_frame,
    read_status,
    write_status,
)


class FakeSerial:
    """Minimal serial stand-in: read(n) pops bytes from a queue."""

    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0

    def read(self, n: int) -> bytes:
        chunk = self._data[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk


def _encode_frame(n_samples: int, payload: bytes, *, checksum=None, end=b"E") -> bytes:
    if checksum is None:
        checksum = compute_checksum(payload)
    return (
        b"U"
        + struct.pack("<I", n_samples)
        + payload
        + struct.pack("<H", checksum)
        + end
    )


def test_round_trip():
    payload = bytes(range(256)) * 4  # 1024 bytes
    n = len(payload) // 2
    frame = _encode_frame(n, payload)
    ser = FakeSerial(frame)
    got_n, got_payload = parse_frame(ser)
    assert got_n == n
    assert got_payload == payload


def test_bad_checksum():
    payload = b"\x01\x02\x03\x04"
    frame = _encode_frame(2, payload, checksum=0xDEAD)
    ser = FakeSerial(frame)
    try:
        parse_frame(ser)
        assert False, "expected FrameError for bad checksum"
    except FrameError as e:
        assert "checksum" in str(e).lower()


def test_short_payload():
    frame = b"U" + struct.pack("<I", 10) + b"\x01\x02" + struct.pack("<H", 0) + b"E"
    ser = FakeSerial(frame)
    try:
        parse_frame(ser)
        assert False, "expected FrameError for short payload"
    except FrameError as e:
        assert "short payload" in str(e).lower()


def test_bad_end_marker():
    payload = b"\x01\x02"
    frame = _encode_frame(1, payload, end=b"X")
    ser = FakeSerial(frame)
    try:
        parse_frame(ser)
        assert False, "expected FrameError for bad end marker"
    except FrameError as e:
        assert "end marker" in str(e).lower()


def test_implausible_count():
    frame = _encode_frame(MAX_SAMPLES + 1, b"\x00\x00")
    ser = FakeSerial(frame)
    try:
        parse_frame(ser)
        assert False, "expected FrameError for implausible count"
    except FrameError as e:
        assert "implausible" in str(e).lower()


def test_zero_count():
    frame = _encode_frame(0, b"")
    ser = FakeSerial(frame)
    try:
        parse_frame(ser)
        assert False, "expected FrameError for zero count"
    except FrameError as e:
        assert "implausible" in str(e).lower()


def test_resync_skips_garbage():
    payload = b"\x05\x06"
    frame = _encode_frame(1, payload)
    ser = FakeSerial(b"\x00\x01\x02\x03" + frame)
    got_n, got_payload = parse_frame(ser)
    assert got_n == 1
    assert got_payload == payload


def test_no_start_marker():
    ser = FakeSerial(b"\x00\x01\x02")
    try:
        parse_frame(ser)
        assert False, "expected FrameError when no start marker"
    except FrameError as e:
        assert "start marker" in str(e).lower()


def test_full_48000_sample_frame():
    """Skill step 2: a full 48000-sample (3 s) frame must be accepted."""
    n = 48000
    payload = bytes(i & 0xFF for i in range(n * 2))  # 96000 bytes
    frame = _encode_frame(n, payload)
    ser = FakeSerial(frame)
    got_n, got_payload = parse_frame(ser)
    assert got_n == n
    assert got_payload == payload


def test_missing_end_marker():
    """Skill step 2: stream that ends after the checksum (no 'E') must be rejected."""
    payload = b"\x01\x02"
    frame = b"U" + struct.pack("<I", 1) + payload + struct.pack("<H", compute_checksum(payload))
    ser = FakeSerial(frame)
    try:
        parse_frame(ser)
        assert False, "expected FrameError for missing end marker"
    except FrameError as e:
        assert "end marker" in str(e).lower()


def test_short_header():
    """Skill step 2: a header shorter than 4 bytes must be rejected."""
    frame = b"U" + b"\x01\x02"  # only 2 header bytes
    ser = FakeSerial(frame)
    try:
        parse_frame(ser)
        assert False, "expected FrameError for short header"
    except FrameError as e:
        assert "short header" in str(e).lower()


def test_status_round_trip():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, STATUS_NAME)
        write_status(path, "COM4", 115200, 11, 3)
        status = read_status(path)
        assert status["port"] == "COM4"
        assert status["baud"] == "115200"
        assert status["frames_saved"] == "11"
        assert status["frames_dropped"] == "3"
        assert read_status(os.path.join(tmp, "missing.txt")) == {}


def test_frame_levels_dbfs():
    silent = struct.pack("<4h", 0, 0, 0, 0)
    assert frame_levels_dbfs(silent) == (float("-inf"), float("-inf"))
    assert frame_levels_dbfs(b"") == (float("-inf"), float("-inf"))
    half = struct.pack("<4h", 16384, -16384, 16384, -16384)
    peak, rms = frame_levels_dbfs(half)
    assert abs(peak + 6.02) < 0.1 and abs(rms + 6.02) < 0.1
    full = struct.pack("<2h", -32768, 32767)
    assert abs(frame_levels_dbfs(full)[0]) < 0.01


def test_level_tag():
    assert level_tag(-0.5) == "[CLIP!]"
    assert level_tag(-10.0) == "[OK]"
    assert level_tag(-27.0) == "[QUIET]"
    assert level_tag(float("-inf")) == "[QUIET]"


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()