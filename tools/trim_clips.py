#!/usr/bin/env python3
"""Trim captured WAVs into labelled clips for the key-phrase dataset.

The capture firmware emits ~3 s frames and flushes after 1.5 s of silence, so
one spoken "banana bread" followed by a pause usually lands in one WAV with
leading and trailing silence. This tool trims that silence, optionally
center-pads to a fixed length, reports peak levels, and appends labelled rows
to a manifest.

Usage:
  python tools/trim_clips.py --in data/raw/session_01 \
      --out data/kws/positive --label positive --session session_01
"""
import argparse
import array
import csv
import math
import os
import wave

SAMPLE_RATE = 16000
MANIFEST_HEADER = ["file", "label", "session", "samples"]
LABELS = ("positive", "own_neg", "other_neg", "noise", "near_miss")


class WavFormatError(ValueError):
    pass


def read_mono16(path):
    """Read a mono 16 kHz 16-bit WAV into an array of signed samples."""
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        if channels != 1:
            raise WavFormatError(f"expected mono, got {channels} channels")
        if width != 2:
            raise WavFormatError(f"expected 16-bit, got {8 * width}-bit")
        if rate != SAMPLE_RATE:
            raise WavFormatError(f"expected {SAMPLE_RATE} Hz, got {rate} Hz")
        frames = wf.readframes(wf.getnframes())
    samples = array.array("h")
    samples.frombytes(frames)
    return samples


def write_wav(path, samples):
    """Write signed 16-bit samples as a mono 16 kHz WAV."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())


def find_speech_bounds(samples, threshold_db=-40.0, frame_ms=20, pad_ms=100):
    """Return (start, end) sample indices around audio above threshold_db.

    Returns None when the whole clip sits below the threshold (silence).
    """
    if not samples:
        return None
    frame_len = max(1, SAMPLE_RATE * frame_ms // 1000)
    pad = SAMPLE_RATE * pad_ms // 1000
    threshold = 32768.0 * (10.0 ** (threshold_db / 20.0))
    first = None
    last = None
    for start in range(0, len(samples), frame_len):
        frame = samples[start : start + frame_len]
        rms = math.sqrt(sum(s * s for s in frame) / len(frame))
        if rms >= threshold:
            if first is None:
                first = start
            last = start + len(frame)
    if first is None:
        return None
    return max(0, first - pad), min(len(samples), last + pad)


def center_pad(samples, target_samples):
    """Center the clip in zeros. Longer clips are returned unchanged."""
    if target_samples <= 0 or len(samples) >= target_samples:
        return samples
    total = target_samples - len(samples)
    left = total // 2
    right = total - left
    out = array.array("h", [0] * left)
    out.extend(samples)
    out.extend(array.array("h", [0] * right))
    return out


def peak_dbfs(samples):
    peak = max((abs(s) for s in samples), default=0)
    if peak == 0:
        return float("-inf")
    return 20.0 * math.log10(peak / 32768.0)


def trim_file(in_path, out_path, label, session, threshold_db=-40.0,
              frame_ms=20, pad_ms=100, fixed_ms=1200):
    """Trim one WAV and write it to out_path.

    Returns a manifest row dict, or None when the clip is all silence.
    """
    samples = read_mono16(in_path)
    bounds = find_speech_bounds(samples, threshold_db, frame_ms, pad_ms)
    if bounds is None:
        return None
    clip = samples[bounds[0] : bounds[1]]
    if fixed_ms > 0:
        clip = center_pad(clip, SAMPLE_RATE * fixed_ms // 1000)
    write_wav(out_path, clip)
    return {
        "file": os.path.basename(out_path),
        "label": label,
        "session": session,
        "samples": len(clip),
    }


def needs_header(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return True
    try:
        with open(path, "r", newline="") as f:
            return f.readline().strip() != ",".join(MANIFEST_HEADER)
    except OSError:
        return True


def process_dir(indir, outdir, label, session, manifest_path=None,
                threshold_db=-40.0, frame_ms=20, pad_ms=100,
                fixed_ms=1200, overwrite=False):
    """Trim every WAV in indir, writing prefixed copies and manifest rows."""
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}; expected one of {LABELS}")
    os.makedirs(outdir, exist_ok=True)
    if manifest_path is None:
        manifest_path = os.path.join(outdir, "manifest.csv")
    names = sorted(n for n in os.listdir(indir) if n.lower().endswith(".wav"))
    written = silent = existing = 0
    write_header = needs_header(manifest_path)
    with open(manifest_path, "a", newline="") as mf:
        writer = csv.DictWriter(mf, fieldnames=MANIFEST_HEADER)
        if write_header:
            writer.writeheader()
        for name in names:
            out_name = f"{session}_{name}"
            out_path = os.path.join(outdir, out_name)
            if os.path.exists(out_path) and not overwrite:
                existing += 1
                continue
            try:
                row = trim_file(os.path.join(indir, name), out_path, label,
                                session, threshold_db, frame_ms, pad_ms,
                                fixed_ms)
            except (WavFormatError, wave.Error, OSError) as e:
                print(f"Skipped {name}: {e}")
                continue
            if row is None:
                silent += 1
                print(f"Skipped {name}: no audio above {threshold_db:g} dBFS")
                continue
            writer.writerow(row)
            written += 1
            peak = peak_dbfs(read_mono16(out_path))
            print(f"Wrote {out_name}: {row['samples'] / SAMPLE_RATE:.2f} s "
                  f"(peak {peak:.1f} dBFS)")
            if peak > -1.0:
                print(f"  warning: {out_name} may be clipping")
            elif peak < -45.0:
                print(f"  warning: {out_name} is very quiet")
    return {"written": written, "silent": silent, "existing": existing}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="indir", required=True)
    ap.add_argument("--out", dest="outdir", required=True)
    ap.add_argument("--label", choices=LABELS, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--threshold-db", type=float, default=-40.0)
    ap.add_argument("--frame-ms", type=int, default=20)
    ap.add_argument("--pad-ms", type=int, default=100)
    ap.add_argument("--fixed-ms", type=int, default=1200,
                    help="center-pad to this length; 0 keeps variable length")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    counts = process_dir(
        args.indir, args.outdir, args.label, args.session,
        manifest_path=args.manifest, threshold_db=args.threshold_db,
        frame_ms=args.frame_ms, pad_ms=args.pad_ms,
        fixed_ms=args.fixed_ms, overwrite=args.overwrite,
    )
    print(f"\nWrote {counts['written']} clip(s) to {args.outdir}; "
          f"{counts['silent']} silent, {counts['existing']} already existed.")


if __name__ == "__main__":
    main()