#!/usr/bin/env python3
"""Build a speaker-independent "banana bread" Stage-1 KWS dataset in data/kws_si/.

Combines:
  - Real XIAO owner positives (session_02..08), near_miss (near_01..07), own_neg (neg_01..05)
  - Clean LibriSpeech dev-clean other_neg (2,000 clips, 40 speakers — zero "banana bread")
  - ESC-50 noise pool (1,000 clips)
  - 24 diverse Edge Neural TTS voices (12M/12F across US/UK/AU/CA/IN/IE/NZ/ZA) speaking:
      * 9 variations of "banana bread" per voice -> positive  (216 clips)
      * 9 hard near-miss phrases per voice       -> near_miss (216 clips)
    Using the SAME 24 voices in both positive and near_miss prevents any TTS-artifact shortcut
    and forces Stage 1 to learn the speaker-independent phrase "banana bread".
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.fetch_public_data import to_mono16_16k
from tools.segment_utterances import condition_stream
from tools.trim_clips import SAMPLE_RATE, center_pad, find_speech_bounds

VOICES_24 = [
    # US (male & female & child & multilingual)
    "en-US-GuyNeural", "en-US-JennyNeural", "en-US-AriaNeural", "en-US-AnaNeural",
    "en-US-AndrewNeural", "en-US-AvaNeural", "en-US-BrianNeural", "en-US-EmmaNeural",
    "en-US-AndrewMultilingualNeural", "en-US-AvaMultilingualNeural",
    "en-US-BrianMultilingualNeural", "en-US-EmmaMultilingualNeural",
    "en-US-ChristopherNeural", "en-US-EricNeural", "en-US-MichelleNeural",
    "en-US-RogerNeural", "en-US-SteffanNeural",
    # UK
    "en-GB-RyanNeural", "en-GB-SoniaNeural", "en-GB-LibbyNeural", "en-GB-ThomasNeural",
    "en-GB-MaisieNeural",
    # AU
    "en-AU-NatashaNeural", "en-AU-WilliamMultilingualNeural",
    # CA
    "en-CA-ClaraNeural", "en-CA-LiamNeural",
    # IN
    "en-IN-NeerjaNeural", "en-IN-NeerjaExpressiveNeural", "en-IN-PrabhatNeural",
    # IE / NZ / ZA / SG / HK / PH / KE / NG / TZ
    "en-IE-ConnorNeural", "en-IE-EmilyNeural",
    "en-NZ-MitchellNeural", "en-NZ-MollyNeural",
    "en-ZA-LeahNeural", "en-ZA-LukeNeural",
    "en-SG-LunaNeural", "en-SG-WayneNeural",
    "en-HK-SamNeural", "en-HK-YanNeural",
    "en-PH-JamesNeural", "en-PH-RosaNeural",
    "en-KE-AsiliaNeural", "en-KE-ChilembaNeural",
    "en-NG-AbeoNeural", "en-NG-EzinneNeural",
    "en-TZ-ElimuNeural", "en-TZ-ImaniNeural",
]

POS_VARIANTS = [
    (rate, pitch)
    for rate in ("-12%", "+0%", "+12%")
    for pitch in ("-4Hz", "+0Hz", "+4Hz")
]

NEAR_MISS_PHRASES = [
    "banana split",
    "garlic bread",
    "banana",
    "bread",
    "bandana bread",
    "banana bed",
    "banana shed",
    "banana peel",
    "bread and butter",
]


def _slug(voice: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", voice.lower()).strip("_")


def _decode_mp3_to_pcm16(mp3_bytes: bytes) -> np.ndarray:
    """Decode MP3 bytes to 16 kHz mono int16 via soundfile."""
    import soundfile as sf
    data, sr = sf.read(io.BytesIO(mp3_bytes), dtype="float64")
    clip = to_mono16_16k(data, sr)
    return np.asarray(clip, dtype=np.int16)


def _condition_tts_clip(samples: np.ndarray, target_peak_dbfs: float = -17.0) -> bytes:
    """Apply 120 Hz HPF, trim to speech, scale peak to XIAO speech level, center-pad to 1.2s."""
    import array
    arr = array.array("h", samples.tolist())
    # Apply exact same 120 Hz causal HPF (gain=1.0 first, then scale peak cleanly)
    hpf = np.asarray(condition_stream(arr, highpass_hz=120.0, gain=1.0), dtype=np.float32)
    peak = float(np.abs(hpf).max())
    if peak > 10.0:
        target_peak = 32767.0 * (10.0 ** (target_peak_dbfs / 20.0))
        hpf = np.clip(np.round(hpf * (target_peak / peak)), -32768, 32767)
    pcm_arr = array.array("h", hpf.astype(np.int16).tolist())
    bounds = find_speech_bounds(pcm_arr, threshold_db=-45.0)
    if bounds is not None:
        s, e = bounds
        pcm_arr = pcm_arr[s:e]
    padded = center_pad(pcm_arr, int(1.2 * SAMPLE_RATE))
    return padded.tobytes()


def _write_wav(path: Path, pcm_bytes: bytes) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return len(pcm_bytes) // 2


async def _synth_one(sem: asyncio.Semaphore, voice: str, text: str, rate: str, pitch: str, out_wav: Path) -> tuple[str, int] | None:
    import edge_tts
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
                buf = io.BytesIO()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        buf.write(chunk["data"])
                raw = buf.getvalue()
                if not raw:
                    continue
                samples = _decode_mp3_to_pcm16(raw)
                pcm = _condition_tts_clip(samples)
                n_samp = _write_wav(out_wav, pcm)
                return out_wav.name, n_samp
            except Exception:
                await asyncio.sleep(0.5 * (attempt + 1))
        return None


async def _generate_tts_pool(out_root: Path) -> tuple[list[dict], list[dict]]:
    sem = asyncio.Semaphore(8)
    pos_tasks = []
    nm_tasks = []
    pos_meta = []
    nm_meta = []

    for voice in VOICES_24:
        slug = f"tts_{_slug(voice)}"
        for idx, (rate, pitch) in enumerate(POS_VARIANTS, 1):
            wav_path = out_root / "positive" / f"{slug}_pos_{idx:02d}.wav"
            pos_meta.append((wav_path, slug))
            if not wav_path.exists():
                pos_tasks.append(_synth_one(sem, voice, "banana bread", rate, pitch, wav_path))
        for idx, phrase in enumerate(NEAR_MISS_PHRASES, 1):
            wav_path = out_root / "near_miss" / f"{slug}_nm_{idx:02d}.wav"
            nm_meta.append((wav_path, slug))
            if not wav_path.exists():
                nm_tasks.append(_synth_one(sem, voice, phrase, "+0%", "+0Hz", wav_path))

    print(f"Synthesizing {len(pos_tasks)} TTS positives + {len(nm_tasks)} TTS near-misses across {len(VOICES_24)} voices...")
    if pos_tasks:
        await asyncio.gather(*pos_tasks)
    if nm_tasks:
        await asyncio.gather(*nm_tasks)

    pos_rows = []
    for wav_path, slug in pos_meta:
        if wav_path.exists():
            with wave.open(str(wav_path), "rb") as wf:
                n = wf.getnframes()
            pos_rows.append({"file": wav_path.name, "label": "positive", "session": slug, "samples": n})

    nm_rows = []
    for wav_path, slug in nm_meta:
        if wav_path.exists():
            with wave.open(str(wav_path), "rb") as wf:
                n = wf.getnframes()
            nm_rows.append({"file": wav_path.name, "label": "near_miss", "session": slug, "samples": n})

    return pos_rows, nm_rows


def _copy_bucket(src_dir: Path, dst_dir: Path, label: str, allow_prefix: tuple[str, ...] | None = None) -> list[dict]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_manifest = src_dir / "manifest.csv"
    rows: list[dict] = []
    with src_manifest.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fname = r["file"]
            if allow_prefix is not None and not fname.startswith(allow_prefix):
                continue
            src_wav = src_dir / fname
            if not src_wav.exists():
                continue
            dst_wav = dst_dir / fname
            if not dst_wav.exists():
                shutil.copy2(src_wav, dst_wav)
            rows.append({
                "file": fname,
                "label": label,
                "session": r["session"],
                "samples": int(r["samples"]),
            })
    return rows


def _write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "label", "session", "samples"])
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-kws", type=Path, default=Path(r"E:\embedded voice model\data\kws"))
    ap.add_argument("--out-kws", type=Path, default=REPO_ROOT / "data" / "kws_si")
    args = ap.parse_args()

    pos_xiao = _copy_bucket(args.src_kws / "positive", args.out_kws / "positive", "positive")
    nm_xiao = _copy_bucket(args.src_kws / "near_miss", args.out_kws / "near_miss", "near_miss")
    own_neg = _copy_bucket(args.src_kws / "own_neg", args.out_kws / "own_neg", "own_neg")
    other_neg = _copy_bucket(
        args.src_kws / "other_neg", args.out_kws / "other_neg", "other_neg",
        allow_prefix=("librispeech_",),
    )
    noise = _copy_bucket(args.src_kws / "noise", args.out_kws / "noise", "noise")

    tts_pos, tts_nm = asyncio.run(_generate_tts_pool(args.out_kws))

    _write_manifest(args.out_kws / "positive" / "manifest.csv", pos_xiao + tts_pos)
    _write_manifest(args.out_kws / "near_miss" / "manifest.csv", nm_xiao + tts_nm)
    _write_manifest(args.out_kws / "own_neg" / "manifest.csv", own_neg)
    _write_manifest(args.out_kws / "other_neg" / "manifest.csv", other_neg)
    _write_manifest(args.out_kws / "noise" / "manifest.csv", noise)

    print(
        f"Dataset ready at {args.out_kws}:\n"
        f"  positive  : {len(pos_xiao)} XIAO + {len(tts_pos)} TTS = {len(pos_xiao)+len(tts_pos)}\n"
        f"  near_miss : {len(nm_xiao)} XIAO + {len(tts_nm)} TTS = {len(nm_xiao)+len(tts_nm)}\n"
        f"  own_neg   : {len(own_neg)}\n"
        f"  other_neg : {len(other_neg)} (LibriSpeech only, 0 banana bread)\n"
        f"  noise     : {len(noise)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
