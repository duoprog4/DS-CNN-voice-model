#!/usr/bin/env python3
"""Capture PCM audio streamed from the ESP32-S3 PDM microphone.

Protocol (sent by firmware):
  'U' + uint32 LE sample_count + int16 LE payload + uint16 LE checksum + 'E'
  checksum = sum of all payload bytes mod 65536 (additive, little-endian)

Usage:
  python tools/capture_serial.py --port COM5 --out data/raw --session session_01 --condition quiet --style normal
"""
import argparse
import array
import csv
import math
import os
import re
import struct
import sys
import wave
from datetime import date

# NOTE: `import serial` is done inside main() so this module can be imported
# for testing without pyserial installed.

MAX_SAMPLES = 96000  # sanity cap (6 s @ 16 kHz); anything larger is a corrupt header


def compute_checksum(payload):
    return sum(payload) & 0xFFFF


_UTTERANCE_RE = re.compile(r"^utterance_(\d+)\.wav$")
_MANIFEST_HEADER = ["file", "session", "day", "condition", "style", "samples"]


def _needs_header(path):
    """True if the manifest is missing/empty or its first row isn't the header."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return True
    try:
        with open(path, "r", newline="") as f:
            first = f.readline().strip()
        return first != ",".join(_MANIFEST_HEADER)
    except OSError:
        return True


def next_utterance_index(outdir):
    """Return the next free utterance number so re-runs don't overwrite existing WAVs."""
    highest = 0
    try:
        for name in os.listdir(outdir):
            m = _UTTERANCE_RE.match(name)
            if m:
                highest = max(highest, int(m.group(1)))
    except OSError:
        pass
    return highest + 1


STATUS_NAME = "capture_status.txt"


def frame_levels_dbfs(payload):
    """Return (peak_dbfs, rms_dbfs) for little-endian int16 PCM bytes."""
    usable = len(payload) - (len(payload) % 2)
    samples = array.array("h")
    samples.frombytes(payload[:usable])
    if sys.byteorder == "big":
        samples.byteswap()
    if not samples:
        return float("-inf"), float("-inf")
    peak = max(abs(s) for s in samples)
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    peak_db = 20.0 * math.log10(peak / 32768.0) if peak else float("-inf")
    rms_db = 20.0 * math.log10(rms / 32768.0) if rms else float("-inf")
    return peak_db, rms_db


def level_tag(peak_db):
    """Classify a peak level: clipping, too quiet, or OK."""
    if peak_db > -1.0:
        return "[CLIP!]"
    if peak_db < -24.0:
        return "[QUIET]"
    return "[OK]"


def write_status(path, port, baud, saved, dropped):
    """Record capture health so downstream tools can detect stream gaps."""
    with open(path, "w", newline="\n") as f:
        f.write(f"port={port}\n")
        f.write(f"baud={baud}\n")
        f.write(f"frames_saved={saved}\n")
        f.write(f"frames_dropped={dropped}\n")


def read_status(path):
    """Return the key=value pairs of a status file, or {} when it is missing."""
    status = {}
    try:
        with open(path, "r") as f:
            for line in f:
                key, _, value = line.strip().partition("=")
                if key:
                    status[key] = value
    except OSError:
        return {}
    return status


class FrameError(Exception):
    pass


def _resync_to_start(ser, max_scan=4096):
    """Scan forward until a 'U' start marker is found. Returns True if found."""
    scanned = 0
    while scanned < max_scan:
        b = ser.read(1)
        if not b:
            return False
        if b == b"U":
            return True
        scanned += 1
    return False


def parse_frame(ser):
    """Read one frame from the serial stream. Returns (n_samples, payload).

    Raises FrameError on any validation failure. Caller should skip and resync.
    """
    if not _resync_to_start(ser):
        raise FrameError("no start marker found in stream")
    header = ser.read(4)
    if len(header) < 4:
        raise FrameError(f"short header: {len(header)} bytes")
    (n_samples,) = struct.unpack("<I", header)
    if n_samples == 0 or n_samples > MAX_SAMPLES:
        raise FrameError(f"implausible sample count: {n_samples}")

    n_bytes = n_samples * 2
    payload = b""
    while len(payload) < n_bytes:
        chunk = ser.read(min(1024, n_bytes - len(payload)))
        if not chunk:
            break
        payload += chunk
    if len(payload) < n_bytes:
        raise FrameError(f"short payload: {len(payload)}/{n_bytes} bytes")

    checksum_raw = ser.read(2)
    if len(checksum_raw) < 2:
        raise FrameError("short checksum")
    (checksum,) = struct.unpack("<H", checksum_raw)
    expected = compute_checksum(payload)
    if checksum != expected:
        raise FrameError(f"checksum mismatch: got {checksum:#06x}, expected {expected:#06x}")

    end = ser.read(1)
    if end != b"E":
        raise FrameError("missing end marker")

    return n_samples, payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="Serial port, e.g. COM5")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--session", default="session_01")
    ap.add_argument("--condition", default="unknown", help="Noise/mic condition, e.g. quiet, TV, wind")
    ap.add_argument("--style", default="unknown", help="Speaking style, e.g. normal, quiet, louder")
    args = ap.parse_args()

    outdir = os.path.join(args.out, args.session)
    os.makedirs(outdir, exist_ok=True)
    manifest_path = os.path.join(outdir, "manifest.csv")
    status_path = os.path.join(outdir, STATUS_NAME)
    day = date.today().isoformat()

    try:
        import serial
    except ImportError:
        print("Missing dependency: pip install pyserial")
        sys.exit(1)
    try:
        # Frames arrive every ~3 s, so the read timeout must be longer than that;
        # otherwise _resync_to_start() times out once per frame and reports a
        # phantom "dropped frame" without losing any audio.
        ser = serial.Serial(args.port, args.baud, timeout=6)
    except serial.SerialException as e:
        print(f"Error: could not open {args.port}: {e}")
        sys.exit(1)
    print(f"Connected to {args.port} at {args.baud} baud")
    print("Press Ctrl+C to stop. Each utterance is saved as a WAV file.")

    # Loop increments before naming, so seed one below the next free number.
    count = next_utterance_index(outdir) - 1
    if count > 0:
        print(f"Found existing recordings in {outdir}; continuing from utterance_{count + 1:03d}.wav")
    # Dropped frames accumulate across runs in the same session: any gap in the
    # stitched stream matters, not just the ones from this run.
    try:
        dropped = int(read_status(status_path).get("frames_dropped", 0))
    except ValueError:
        dropped = 0
    try:
        while True:
            try:
                n_samples, payload = parse_frame(ser)
            except FrameError as e:
                dropped += 1
                print(f"Dropped frame: {e}")
                write_status(status_path, args.port, args.baud, count, dropped)
                continue

            count += 1
            path = os.path.join(outdir, f"utterance_{count:03d}.wav")
            with wave.open(path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(payload)
            write_header = _needs_header(manifest_path)
            with open(manifest_path, "a", newline="") as mf:
                writer = csv.writer(mf)
                if write_header:
                    writer.writerow(_MANIFEST_HEADER)
                writer.writerow([os.path.basename(path), args.session, day, args.condition, args.style, n_samples])
            peak_db, rms_db = frame_levels_dbfs(payload)
            print(f"Saved {path} ({n_samples} samples, "
                  f"{n_samples / 16000:.2f} s, peak {peak_db:.1f} dBFS, "
                  f"rms {rms_db:.1f} dBFS) {level_tag(peak_db)}")
            write_status(status_path, args.port, args.baud, count, dropped)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        ser.close()
        write_status(status_path, args.port, args.baud, count, dropped)
        print(f"Capture status: {count} frame(s) saved, {dropped} dropped "
              f"-> {status_path}")
        if dropped:
            print(f"Dropped {dropped} frame(s) in this session "
                  "(stream timeout or corruption).")


if __name__ == "__main__":
    main()
