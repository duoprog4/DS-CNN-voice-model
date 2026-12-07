#!/usr/bin/env python3
"""Split a continuous capture session into one clip per spoken utterance.

The firmware streams continuous audio in 3 s frames, so a phrase can straddle
two files. This tool stitches a session's frames back into one stream, splits
it on energy, and writes one labelled clip per utterance (optionally padded to
a fixed length) with a manifest in the same format as tools/trim_clips.py.

The capture tool records dropped frames in <session>/capture_status.txt. If a
session reports dropped frames the stitched stream has gaps, so phrases may be
cut or merged; segmentation then refuses to run unless --allow-gaps is passed.

Usage:
  python tools/segment_utterances.py --in data/raw/session_01 \
      --out data/kws/positive --label positive --session session_01
  python tools/segment_utterances.py --in data/raw/session_01 \
      --out data/kws/positive --label positive --session session_01 --dry-run
"""
import argparse
import array
import csv
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from capture_serial import STATUS_NAME, read_status
from trim_clips import (
    LABELS,
    MANIFEST_HEADER,
    SAMPLE_RATE,
    WavFormatError,
    center_pad,
    needs_header,
    peak_dbfs,
    read_mono16,
    write_wav,
)


class CaptureGapError(RuntimeError):
    """Raised when a session reports dropped frames and gaps are not allowed."""


def _natural_key(name):
    return [(0, int(part)) if part.isdigit() else (1, part.lower())
            for part in re.split(r"(\d+)", name)]


def _append_manifest(path, rows, replace=False):
    """Append manifest rows; with replace=True, drop rows for the same files."""
    if not rows:
        return
    if not replace:
        with open(path, "a", newline="") as mf:
            writer = csv.DictWriter(mf, fieldnames=MANIFEST_HEADER)
            if needs_header(path):
                writer.writeheader()
            writer.writerows(rows)
        return
    names = {row["file"] for row in rows}
    kept = []
    if os.path.exists(path):
        with open(path, "r", newline="") as mf:
            kept = [row for row in csv.DictReader(mf)
                    if row["file"] not in names]
    with open(path, "w", newline="") as mf:
        writer = csv.DictWriter(mf, fieldnames=MANIFEST_HEADER)
        writer.writeheader()
        writer.writerows(kept + rows)


def _hp2_biquad_coeffs(cutoff_hz, sample_rate=SAMPLE_RATE):
    """Return 2nd-order Butterworth high-pass biquad (b0, b1, b2, a1, a2).

    Exact RBJ / bilinear-transform Butterworth Q = 1/sqrt(2) coefficients,
    suitable for bit-identical C deployment on the ESP32-S3.
    """
    if cutoff_hz <= 0.0 or cutoff_hz >= sample_rate * 0.5:
        raise ValueError(
            f"highpass_hz must be in (0, {sample_rate * 0.5}), got {cutoff_hz}"
        )
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / math.sqrt(2.0)
    a0 = 1.0 + alpha
    b0 = ((1.0 + cos_w0) * 0.5) / a0
    b1 = (-(1.0 + cos_w0)) / a0
    b2 = ((1.0 + cos_w0) * 0.5) / a0
    a1 = (-2.0 * cos_w0) / a0
    a2 = (1.0 - alpha) / a0
    return b0, b1, b2, a1, a2


def condition_stream(samples, highpass_hz=0.0, gain=1.0, sample_rate=SAMPLE_RATE):
    """Apply optional causal 2nd-order Butterworth HPF and fixed linear gain."""
    if gain <= 0.0:
        raise ValueError(f"gain must be positive, got {gain}")
    if highpass_hz < 0.0:
        raise ValueError(f"highpass_hz must be >= 0, got {highpass_hz}")
    if highpass_hz == 0.0 and gain == 1.0:
        return samples
    if not samples:
        return array.array("h")

    if highpass_hz > 0.0:
        b0, b1, b2, a1, a2 = _hp2_biquad_coeffs(highpass_hz, sample_rate)
        try:
            import numpy as np
            from scipy.signal import lfilter

            x = np.asarray(samples, dtype=np.float64)
            y = lfilter([b0, b1, b2], [1.0, a1, a2], x) * float(gain)
            y = np.clip(np.round(y), -32768, 32767).astype(np.int16)
            return array.array("h", y.tolist())
        except ImportError:
            out = array.array("h")
            x1 = x2 = y1 = y2 = 0.0
            for raw in samples:
                x0 = float(raw)
                y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
                x2, x1 = x1, x0
                y2, y1 = y1, y0
                val = int(round(y0 * gain))
                out.append(max(-32768, min(32767, val)))
            return out

    out = array.array("h")
    for raw in samples:
        val = int(round(raw * gain))
        out.append(max(-32768, min(32767, val)))
    return out


def stitch_session(indir):
    """Concatenate every WAV in indir (natural order) into one sample stream."""
    names = sorted((n for n in os.listdir(indir) if n.lower().endswith(".wav")),
                   key=_natural_key)
    if not names:
        raise FileNotFoundError(f"no WAV files in {indir}")
    stream = array.array("h")
    for name in names:
        stream.extend(read_mono16(os.path.join(indir, name)))
    return names, stream


def find_utterances(samples, threshold_db=-40.0, frame_ms=20,
                    min_silence_ms=600, min_speech_ms=200, pad_ms=150):
    """Return one dict per utterance: start, end, speech_start, speech_end.

    Frames whose RMS is at or above threshold_db count as speech. Speech runs
    separated by less than min_silence_ms are merged; runs shorter than
    min_speech_ms are dropped. start/end are padded by pad_ms and clamped so
    neighbouring spans never overlap.
    """
    if not samples:
        return []
    frame_len = max(1, SAMPLE_RATE * frame_ms // 1000)
    min_gap = SAMPLE_RATE * min_silence_ms // 1000
    min_len = SAMPLE_RATE * min_speech_ms // 1000
    pad = SAMPLE_RATE * pad_ms // 1000
    threshold = 32768.0 * (10.0 ** (threshold_db / 20.0))

    runs = []
    for start in range(0, len(samples), frame_len):
        frame = samples[start : start + frame_len]
        rms = math.sqrt(sum(s * s for s in frame) / len(frame))
        if rms < threshold:
            continue
        end = start + len(frame)
        if runs and start - runs[-1][1] <= min_gap:
            runs[-1][1] = end
        else:
            runs.append([start, end])

    kept = [(first, last) for first, last in runs if last - first >= min_len]
    spans = []
    for index, (first, last) in enumerate(kept):
        start = max(0, first - pad)
        end = min(len(samples), last + pad)
        if index > 0:
            start = max(start, (kept[index - 1][1] + first) // 2)
        if index + 1 < len(kept):
            end = min(end, (last + kept[index + 1][0]) // 2)
        spans.append({
            "start": start,
            "end": end,
            "speech_start": first,
            "speech_end": last,
        })
    return spans


def _check_capture_status(indir, allow_gaps):
    """Warn or fail when the session's capture reported dropped frames."""
    status = read_status(os.path.join(indir, STATUS_NAME))
    if not status:
        print("warning: no capture_status.txt in this session; "
              "cannot confirm the frames are contiguous")
        return
    try:
        dropped = int(status.get("frames_dropped", 0))
    except ValueError:
        print("warning: unreadable frames_dropped in capture_status.txt; "
              "cannot confirm the frames are contiguous")
        return
    if not dropped:
        return
    detail = (f"capture reported {dropped} dropped frame(s): the stitched "
              "stream has gaps, so phrases may be cut or merged")
    if not allow_gaps:
        raise CaptureGapError(detail + " (re-record, or pass --allow-gaps)")
    print(f"warning: {detail}")


def segment_session(indir, outdir, label, session, manifest_path=None,
                    threshold_db=-40.0, frame_ms=20, min_silence_ms=600,
                    min_speech_ms=200, pad_ms=150, fixed_ms=1200,
                    max_ms=2500, min_phrase_ms=500, overwrite=False,
                    allow_gaps=False, dry_run=False,
                    highpass_hz=0.0, gain=1.0):
    """Stitch a session, split it into utterances, and write labelled clips."""
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}; expected one of {LABELS}")
    _check_capture_status(indir, allow_gaps)
    names, stream = stitch_session(indir)
    stream = condition_stream(stream, highpass_hz=highpass_hz, gain=gain)
    cond_note = ""
    if highpass_hz > 0.0 or gain != 1.0:
        cond_note = f" (hpf={highpass_hz:g} Hz, gain={gain:g}x)"
    print(f"Stitched {len(names)} frame(s) from {indir}: "
          f"{len(stream) / SAMPLE_RATE:.1f} s{cond_note}")
    utterances = find_utterances(stream, threshold_db, frame_ms,
                                 min_silence_ms, min_speech_ms, pad_ms)
    print(f"Found {len(utterances)} utterance(s) above {threshold_db:g} dBFS")

    if manifest_path is None:
        manifest_path = os.path.join(outdir, "manifest.csv")
    if not dry_run:
        os.makedirs(outdir, exist_ok=True)
    max_samples = SAMPLE_RATE * max_ms // 1000
    min_phrase_samples = SAMPLE_RATE * min_phrase_ms // 1000
    written = skipped = long = short = 0
    rows = []

    for index, utt in enumerate(utterances, 1):
        clip = stream[utt["start"] : utt["end"]]
        if fixed_ms > 0:
            clip = center_pad(clip, SAMPLE_RATE * fixed_ms // 1000)
        peak = peak_dbfs(clip)
        speech = utt["speech_end"] - utt["speech_start"]
        out_name = f"{session}_utt_{index:03d}.wav"
        notes = []
        if utt["end"] - utt["start"] > max_samples:
            long += 1
            notes.append("over --max-ms (merged phrases or noisy room?)")
        if speech < min_phrase_samples:
            short += 1
            notes.append("under --min-phrase-ms (phrase fragment?)")
        note = "".join(f"  <-- {text}" for text in notes)
        print(f"  {out_name}: {utt['start'] / SAMPLE_RATE:6.2f}s -> "
              f"{utt['end'] / SAMPLE_RATE:6.2f}s "
              f"({(utt['end'] - utt['start']) / SAMPLE_RATE:.2f} s, "
              f"speech {speech / SAMPLE_RATE:.2f} s, "
              f"peak {peak:.1f} dBFS){note}")
        if peak > -1.0:
            print("    warning: may be clipping")
        elif peak < -45.0:
            print("    warning: very quiet")
        if dry_run:
            continue
        out_path = os.path.join(outdir, out_name)
        if os.path.exists(out_path) and not overwrite:
            skipped += 1
            continue
        write_wav(out_path, clip)
        rows.append({
            "file": out_name,
            "label": label,
            "session": session,
            "samples": len(clip),
        })
        written += 1

    if not dry_run:
        _append_manifest(manifest_path, rows, replace=overwrite)

    return {
        "frames": len(names),
        "utterances": len(utterances),
        "written": written,
        "skipped": skipped,
        "long": long,
        "short": short,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="indir", required=True)
    ap.add_argument("--out", dest="outdir", required=True)
    ap.add_argument("--label", choices=LABELS, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--threshold-db", type=float, default=-40.0)
    ap.add_argument("--frame-ms", type=int, default=20)
    ap.add_argument("--min-silence-ms", type=int, default=600,
                    help="quiet gap needed to split two utterances")
    ap.add_argument("--min-speech-ms", type=int, default=200,
                    help="shorter bursts are ignored")
    ap.add_argument("--pad-ms", type=int, default=150)
    ap.add_argument("--fixed-ms", type=int, default=1200,
                    help="center-pad clips to this length; 0 keeps them as-is")
    ap.add_argument("--max-ms", type=int, default=2500,
                    help="warn when an utterance is longer than this")
    ap.add_argument("--min-phrase-ms", type=int, default=500,
                    help="warn when the speech in a clip is shorter than this")
    ap.add_argument("--highpass-hz", type=float, default=0.0,
                    help="causal 2nd-order Butterworth HPF cutoff in Hz (0 = off)")
    ap.add_argument("--gain", type=float, default=1.0,
                    help="fixed linear gain applied after HPF (e.g. 4.0 = +12 dB)")
    ap.add_argument("--allow-gaps", action="store_true",
                    help="segment even if the capture reported dropped frames")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="report utterances without writing anything")
    args = ap.parse_args()

    try:
        counts = segment_session(
            args.indir, args.outdir, args.label, args.session,
            manifest_path=args.manifest, threshold_db=args.threshold_db,
            frame_ms=args.frame_ms, min_silence_ms=args.min_silence_ms,
            min_speech_ms=args.min_speech_ms, pad_ms=args.pad_ms,
            fixed_ms=args.fixed_ms, max_ms=args.max_ms,
            min_phrase_ms=args.min_phrase_ms, overwrite=args.overwrite,
            allow_gaps=args.allow_gaps, dry_run=args.dry_run,
            highpass_hz=args.highpass_hz, gain=args.gain,
        )
    except (CaptureGapError, WavFormatError, OSError) as e:
        print(f"Error: {e}")
        sys.exit(1)

    if args.dry_run:
        print(f"\nDry run: {counts['utterances']} utterance(s); nothing written.")
    else:
        print(f"\nWrote {counts['written']} clip(s) to {args.outdir}; "
              f"{counts['skipped']} already existed, {counts['long']} over "
              f"--max-ms, {counts['short']} under --min-phrase-ms.")


if __name__ == "__main__":
    main()