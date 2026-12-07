#!/usr/bin/env python3
"""Tests for tools/dataset_audit.py and tools/make_splits.py.

Run with pytest, or directly:  python tools/test_dataset_tools.py
"""
import array
import csv
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset_audit import audit_bucket
from make_splits import (
    LeakageError,
    assign_sessions,
    build,
    check_no_leakage,
    write_outputs,
)
from trim_clips import MANIFEST_HEADER, write_wav


def _make_bucket(root, bucket, specs):
    """specs: list of (file, session, n_samples, amp)."""
    bdir = os.path.join(root, bucket)
    os.makedirs(bdir, exist_ok=True)
    with open(os.path.join(bdir, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_HEADER)
        w.writeheader()
        for name, session, n, amp in specs:
            write_wav(os.path.join(bdir, name),
                      array.array("h", [amp] * n))
            w.writerow({"file": name, "label": bucket, "session": session,
                        "samples": n})


def test_audit_flags_long_positive_and_orphan():
    with tempfile.TemporaryDirectory() as tmp:
        _make_bucket(tmp, "positive", [("a.wav", "s1", 19200, 8000),
                                       ("b.wav", "s1", 128160, 8000)])
        write_wav(os.path.join(tmp, "positive", "orphan.wav"),
                  array.array("h", [1] * 100))
        stats = audit_bucket(tmp, "positive")
        assert stats["clips"] == 2 and stats["sessions"] == 1
        text = " ".join(stats["anomalies"])
        assert "b.wav" in text and "orphaned" in text and "orphan.wav" in text


def test_audit_levels_and_missing():
    with tempfile.TemporaryDirectory() as tmp:
        _make_bucket(tmp, "own_neg", [("loud.wav", "s", 1600, 32767),
                                      ("quiet.wav", "s", 1600, 10)])
        os.remove(os.path.join(tmp, "own_neg", "quiet.wav"))
        stats = audit_bucket(tmp, "own_neg")
        assert stats["clipping"] == 1
        assert any("missing file: quiet.wav" in a for a in stats["anomalies"])


def test_assign_sessions_pins_and_determinism():
    sessions = [f"s{i}" for i in range(10)]
    a = assign_sessions(sessions, 0.15, 0.15, 7, test_pins={"s0"},
                        val_pins={"s1"})
    b = assign_sessions(sessions, 0.15, 0.15, 7, test_pins={"s0"},
                        val_pins={"s1"})
    assert a == b
    assert a["s0"] == "test" and a["s1"] == "val"
    assert set(a.values()) == {"train", "val", "test"}


def test_few_sessions_all_train():
    out = assign_sessions(["a", "b"], 0.15, 0.15, 1)
    assert set(out.values()) == {"train"}


def test_leakage_detected():
    rows = [{"label": "positive", "session": "s", "split": "train"},
            {"label": "positive", "session": "s", "split": "test"}]
    try:
        check_no_leakage(rows)
        assert False, "expected LeakageError"
    except LeakageError:
        pass


def test_build_and_hash_stable():
    with tempfile.TemporaryDirectory() as tmp:
        _make_bucket(tmp, "positive",
                     [(f"c{i}.wav", f"s{i % 6}", 1600, 500) for i in range(12)])
        master, warns = build(tmp, seed=3)
        assert all(r["file"].startswith("positive/") for r in master)
        check_no_leakage(master)
        h1 = write_outputs(tmp, master, 3, 0.15, 0.15, warns)["manifest_sha256"]
        master2, warns2 = build(tmp, seed=3)
        h2 = write_outputs(tmp, master2, 3, 0.15, 0.15, warns2)["manifest_sha256"]
        assert h1 == h2 and len(h1) == 64
        with open(os.path.join(tmp, "splits.json")) as f:
            assert json.load(f)["manifest_sha256"] == h1


def _run_all():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
