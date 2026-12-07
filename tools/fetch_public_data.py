#!/usr/bin/env python3
"""Download and preprocess public speech/noise pools for the key-phrase dataset.

  LibriSpeech dev-clean -> data/kws/other_neg  (session = librispeech_spk_<id>)
  ESC-50                -> data/kws/noise      (session = esc50_<stem>)

Output is 16 kHz mono 16-bit PCM WAV with `file,label,session,samples`
manifest rows. Re-runs skip existing files unless --overwrite is passed.

Usage:
  python tools/fetch_public_data.py --dataset all
"""
import argparse
import array
import csv
import io
import os
import sys
import tarfile
import urllib.request
import zipfile
from math import gcd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from segment_utterances import _append_manifest
from trim_clips import SAMPLE_RATE, write_wav

LIBRISPEECH_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip"


def to_mono16_16k(samples, sr):
    """Convert float samples (n,) or (n, channels) at `sr` to int16 @ 16 kHz."""
    import numpy as np
    from scipy.signal import resample_poly

    data = np.asarray(samples, dtype=np.float64)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        g = gcd(int(sr), SAMPLE_RATE)
        data = resample_poly(data, SAMPLE_RATE // g, int(sr) // g)
    data = np.clip(data, -1.0, 1.0)
    out = array.array("h")
    out.frombytes((data * 32767.0).astype("<i2").tobytes())
    return out


def stratified_pick(groups, limit):
    """Round-robin across groups (dict key -> sorted list) up to `limit` items."""
    keys = sorted(groups)
    picked = []
    index = 0
    while len(picked) < limit:
        progressed = False
        for key in keys:
            if index < len(groups[key]):
                picked.append(groups[key][index])
                progressed = True
                if len(picked) >= limit:
                    break
        if not progressed:
            break
        index += 1
    return picked


def write_clips(items, outdir, label, overwrite=False):
    """items: iterable of (out_name, session, samples_loader). Returns counts."""
    os.makedirs(outdir, exist_ok=True)
    rows = []
    skipped = 0
    for out_name, session, load in items:
        path = os.path.join(outdir, out_name)
        if os.path.exists(path) and not overwrite:
            skipped += 1
            continue
        clip = load()
        write_wav(path, clip)
        rows.append({"file": out_name, "label": label,
                     "session": session, "samples": len(clip)})
    manifest = os.path.join(outdir, "manifest.csv")
    existing = set()
    if os.path.exists(manifest) and not overwrite:
        with open(manifest, newline="") as f:
            existing = {r["file"] for r in csv.DictReader(f)}
    rows = [r for r in rows if overwrite or r["file"] not in existing]
    _append_manifest(manifest, rows, replace=overwrite)
    return {"written": len(rows), "skipped": skipped}


def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"Using cached {dest}")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)
    return dest


def collect_librispeech(tar_path):
    """Return {speaker: [member names]} of .flac files in the archive."""
    groups = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.endswith(".flac"):
                stem = os.path.basename(m.name)[:-5]
                groups.setdefault(stem.split("-")[0], []).append(m.name)
    for k in groups:
        groups[k].sort()
    return groups


def ingest_librispeech(cache_dir, out_root, max_clips=2000, overwrite=False):
    import soundfile as sf

    tar_path = download(LIBRISPEECH_URL, os.path.join(cache_dir, "dev-clean.tar.gz"))
    groups = collect_librispeech(tar_path)
    chosen = set(stratified_pick(groups, max_clips))
    items = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if m.name not in chosen:
                continue
            raw = tf.extractfile(m).read()
            stem = os.path.basename(m.name)[:-5]
            spk = stem.split("-")[0]
            data, sr = sf.read(io.BytesIO(raw), dtype="float64")
            clip = to_mono16_16k(data, sr)
            items.append((f"librispeech_spk{spk}_{stem}.wav",
                          f"librispeech_spk_{spk}", lambda c=clip: c))
    return write_clips(items, os.path.join(out_root, "other_neg"),
                       "other_neg", overwrite)


def esc50_category(name):
    return os.path.splitext(name)[0].rsplit("-", 1)[-1]


def ingest_esc50(cache_dir, out_root, max_clips=1000, overwrite=False):
    import soundfile as sf

    zip_path = download(ESC50_URL, os.path.join(cache_dir, "esc50.zip"))
    groups = {}
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            if "/audio/" in n and n.lower().endswith(".wav"):
                groups.setdefault(esc50_category(os.path.basename(n)), []).append(n)
        for k in groups:
            groups[k].sort()
        chosen = stratified_pick(groups, max_clips)
        items = []
        for n in chosen:
            data, sr = sf.read(io.BytesIO(zf.read(n)), dtype="float64")
            clip = to_mono16_16k(data, sr)
            stem = os.path.splitext(os.path.basename(n))[0]
            items.append((f"esc50_{stem}.wav", f"esc50_{stem}", lambda c=clip: c))
    return write_clips(items, os.path.join(out_root, "noise"), "noise", overwrite)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["librispeech", "esc50", "all"],
                    default="all")
    ap.add_argument("--cache-dir", default=os.path.join("data", "cache"))
    ap.add_argument("--out-root", default=os.path.join("data", "kws"))
    ap.add_argument("--max-librispeech", type=int, default=2000)
    ap.add_argument("--max-esc50", type=int, default=1000)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.dataset in ("librispeech", "all"):
        print("LibriSpeech:", ingest_librispeech(
            args.cache_dir, args.out_root, args.max_librispeech, args.overwrite))
    if args.dataset in ("esc50", "all"):
        print("ESC-50:", ingest_esc50(
            args.cache_dir, args.out_root, args.max_esc50, args.overwrite))


if __name__ == "__main__":
    main()
