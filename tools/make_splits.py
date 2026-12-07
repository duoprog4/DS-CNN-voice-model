#!/usr/bin/env python3
"""Build deterministic train/val/test splits grouped by session.

Reads data/kws/<bucket>/manifest.csv, assigns whole sessions to a split per
bucket, writes data/kws/manifest.csv (+ split column) and data/kws/splits.json
with a SHA-256 hash of the master manifest.

Usage:
  python tools/make_splits.py [--root data/kws] [--seed 42]
      [--val-sessions session_03] [--test-sessions session_04]
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trim_clips import LABELS

MASTER_HEADER = ["file", "label", "session", "samples", "split"]
SPLITS = ("train", "val", "test")


class LeakageError(RuntimeError):
    """A session ended up in more than one split."""


def read_bucket(root, bucket):
    path = os.path.join(root, bucket, "manifest.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def assign_sessions(sessions, val_ratio, test_ratio, seed,
                    val_pins=(), test_pins=()):
    """Return {session: split}. Pins win; the rest are shuffled by seed."""
    sessions = sorted(set(sessions))
    out = {}
    for s in sessions:
        if s in test_pins:
            out[s] = "test"
        elif s in val_pins:
            out[s] = "val"
    rest = [s for s in sessions if s not in out]
    random.Random(seed).shuffle(rest)
    n = len(sessions)
    n_test = round(n * test_ratio) if n >= 3 else 0
    n_val = round(n * val_ratio) if n >= 3 else 0
    if n >= 3:
        n_test = max(n_test, 1) if test_ratio > 0 else 0
        n_val = max(n_val, 1) if val_ratio > 0 else 0
    have_test = sum(1 for v in out.values() if v == "test")
    have_val = sum(1 for v in out.values() if v == "val")
    for s in rest:
        if have_test < n_test:
            out[s] = "test"
            have_test += 1
        elif have_val < n_val:
            out[s] = "val"
            have_val += 1
        else:
            out[s] = "train"
    return out


def check_no_leakage(rows):
    seen = {}
    for r in rows:
        key = (r["label"], r["session"])
        if seen.setdefault(key, r["split"]) != r["split"]:
            raise LeakageError(f"session {key} spans multiple splits")


def build(root, val_ratio=0.15, test_ratio=0.15, seed=42,
          val_pins=(), test_pins=()):
    master = []
    warnings = []
    for bucket in LABELS:
        rows = read_bucket(root, bucket)
        if not rows:
            continue
        sessions = {r["session"] for r in rows}
        if len(sessions) < 3:
            warnings.append(f"{bucket}: only {len(sessions)} session(s); "
                            "too few to hold out val/test sessions")
        mapping = assign_sessions(sessions, val_ratio, test_ratio, seed,
                                  val_pins, test_pins)
        for r in sorted(rows, key=lambda r: r["file"]):
            master.append({"file": f"{bucket}/{r['file']}", "label": r["label"],
                           "session": r["session"], "samples": r["samples"],
                           "split": mapping[r["session"]]})
    check_no_leakage(master)
    return master, warnings


def write_outputs(root, master, seed, val_ratio, test_ratio, warnings):
    path = os.path.join(root, "manifest.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MASTER_HEADER, lineterminator="\n")
        w.writeheader()
        w.writerows(master)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    counts = {}
    sessions = {s: {} for s in SPLITS}
    for r in master:
        counts.setdefault(r["label"], {s: 0 for s in SPLITS})[r["split"]] += 1
        sessions[r["split"]].setdefault(r["label"], set()).add(r["session"])
    info = {
        "seed": seed, "val_ratio": val_ratio, "test_ratio": test_ratio,
        "manifest_sha256": digest, "counts": counts,
        "sessions": {s: {b: sorted(v) for b, v in d.items()}
                     for s, d in sessions.items()},
        "warnings": warnings,
    }
    with open(os.path.join(root, "splits.json"), "w") as f:
        json.dump(info, f, indent=2, sort_keys=True)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.path.join("data", "kws"))
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-sessions", nargs="*", default=[])
    ap.add_argument("--test-sessions", nargs="*", default=[])
    args = ap.parse_args()
    master, warnings = build(args.root, args.val_ratio, args.test_ratio,
                             args.seed, set(args.val_sessions),
                             set(args.test_sessions))
    info = write_outputs(args.root, master, args.seed, args.val_ratio,
                         args.test_ratio, warnings)
    for w in warnings:
        print(f"warning: {w}")
    for bucket, c in sorted(info["counts"].items()):
        print(f"{bucket:<10} train={c['train']} val={c['val']} test={c['test']}")
    print(f"manifest_sha256 = {info['manifest_sha256']}")


if __name__ == "__main__":
    main()
