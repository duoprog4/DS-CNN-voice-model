#!/usr/bin/env python3
"""Audit data/kws against the training-spec dataset targets.

Usage:
  python tools/dataset_audit.py [--root data/kws] [--strict]
"""
import argparse
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trim_clips import LABELS, SAMPLE_RATE, peak_dbfs, read_mono16

TARGETS = {"positive": 100, "own_neg": 200, "other_neg": 1000,
           "noise": 500, "near_miss": 100}
CLIP_DB = -1.0
QUIET_DB = -24.0
MAX_S = 2.5
MIN_S = 0.5


def read_manifest(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def audit_bucket(root, bucket):
    """Return a stats dict with an `anomalies` list for one bucket."""
    bdir = os.path.join(root, bucket)
    rows = read_manifest(os.path.join(bdir, "manifest.csv"))
    anomalies = []
    seen = set()
    peaks = []
    total = 0
    for row in rows:
        name = row["file"]
        if name in seen:
            anomalies.append(f"duplicate manifest row: {name}")
            continue
        seen.add(name)
        path = os.path.join(bdir, name)
        if not os.path.exists(path):
            anomalies.append(f"missing file: {name}")
            continue
        samples = read_mono16(path)
        secs = len(samples) / SAMPLE_RATE
        total += secs
        peak = peak_dbfs(samples)
        peaks.append(peak)
        if bucket in ("positive", "near_miss"):
            if secs > MAX_S:
                anomalies.append(f"{name}: {secs:.1f} s (> {MAX_S} s, merged?)")
            elif secs < MIN_S:
                anomalies.append(f"{name}: {secs:.2f} s (< {MIN_S} s)")
    if os.path.isdir(bdir):
        for n in sorted(os.listdir(bdir)):
            if n.lower().endswith(".wav") and n not in seen:
                anomalies.append(f"orphaned wav (not in manifest): {n}")
    finite = [p for p in peaks if p != float("-inf")]
    return {
        "bucket": bucket,
        "clips": len(seen),
        "sessions": len({r["session"] for r in rows}),
        "seconds": total,
        "target": TARGETS[bucket],
        "peak_min": min(finite) if finite else None,
        "peak_med": statistics.median(finite) if finite else None,
        "peak_max": max(finite) if finite else None,
        "clipping": sum(1 for p in peaks if p > CLIP_DB),
        "quiet": sum(1 for p in peaks if p < QUIET_DB),
        "anomalies": anomalies,
    }


def fmt(v):
    return "   n/a" if v is None else f"{v:6.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.path.join("data", "kws"))
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any anomaly is found")
    args = ap.parse_args()

    stats = [audit_bucket(args.root, b) for b in LABELS]
    print(f"{'bucket':<10} {'clips':>6}/{'target':<6} {'sess':>4} {'sec':>8} "
          f"{'pk min':>6} {'pk med':>6} {'pk max':>6} {'clip':>4} {'quiet':>5}  status")
    bad = 0
    for s in stats:
        status = "[OK]" if s["clips"] >= s["target"] else "[NEED MORE]"
        print(f"{s['bucket']:<10} {s['clips']:>6}/{s['target']:<6} "
              f"{s['sessions']:>4} {s['seconds']:>8.1f} "
              f"{fmt(s['peak_min'])} {fmt(s['peak_med'])} {fmt(s['peak_max'])} "
              f"{s['clipping']:>4} {s['quiet']:>5}  {status}")
        bad += len(s["anomalies"])
    for s in stats:
        for a in s["anomalies"]:
            print(f"  anomaly [{s['bucket']}] {a}")
    print(f"\n{bad} anomaly(ies).")
    if args.strict and bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
