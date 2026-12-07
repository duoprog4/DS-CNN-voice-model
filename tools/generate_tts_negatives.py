#!/usr/bin/env python3
"""Generate synthetic-voice hard negatives (other_neg) with TTS.

Synthetic voices saying "banana bread" (and near-misses) are tagged
session = tts_<voice> so they never leak across splits.

Backends:
  edge  - Microsoft Edge neural voices via `edge-tts` (needs network)
  sapi  - Windows SAPI via PowerShell (offline)
  auto  - try edge, fall back to sapi

Usage:
  python tools/generate_tts_negatives.py --out data/kws/other_neg
"""
import argparse
import asyncio
import io
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fetch_public_data import to_mono16_16k, write_clips
from trim_clips import SAMPLE_RATE, center_pad, find_speech_bounds

EDGE_VOICES = [
    "en-US-GuyNeural", "en-US-JennyNeural", "en-US-AriaNeural",
    "en-US-DavisNeural", "en-US-AmberNeural", "en-US-AndrewNeural",
    "en-GB-RyanNeural", "en-GB-SoniaNeural", "en-GB-LibbyNeural",
    "en-AU-NatashaNeural", "en-AU-WilliamNeural", "en-IN-NeerjaNeural",
    "en-IN-PrabhatNeural", "en-CA-ClaraNeural", "en-CA-LiamNeural",
    "en-IE-ConnorNeural",
]
RATES = ["-10%", "+0%", "+10%"]

# "banana bread" is weighted heavily: it is the hard negative that matters.
PHRASES = (["banana bread"] * 6 + [
    "banana split", "garlic bread", "banana", "bread", "bandana bread",
    "banana bed", "banana peel", "bread and butter",
    "I bought a banana", "Please slice the bread",
])


def plan_jobs(voices, phrases, rates, max_clips):
    """Round-robin (voice, text, rate) jobs, up to max_clips."""
    jobs = []
    i = 0
    while len(jobs) < max_clips:
        for vi, voice in enumerate(voices):
            text = phrases[(i + vi) % len(phrases)]
            rate = rates[(i // len(phrases) + vi) % len(rates)]
            jobs.append((voice, text, rate))
            if len(jobs) >= max_clips:
                break
        i += 1
        if i > max_clips * 4:
            break
    return jobs


def voice_id(voice):
    return voice.replace(" ", "_").replace("-", "_").lower()


def generate(out_dir, synth, jobs, fixed_ms=1200, overwrite=False):
    """synth(voice, text, rate) -> (float samples, sample_rate)."""
    counters = {}
    items = []
    for voice, text, rate in jobs:
        vid = voice_id(voice)
        counters[vid] = counters.get(vid, 0) + 1
        name = f"tts_{vid}_{counters[vid]:03d}.wav"
        if os.path.exists(os.path.join(out_dir, name)) and not overwrite:
            items.append((name, f"tts_{vid}", None))
            continue
        try:
            data, sr = synth(voice, text, rate)
        except Exception as e:  # noqa: BLE001 - skip a failed voice/phrase
            print(f"Skipped {voice} {text!r}: {e}")
            continue
        clip = to_mono16_16k(data, sr)
        bounds = find_speech_bounds(clip)
        if bounds is None:
            print(f"Skipped {voice} {text!r}: silent output")
            continue
        clip = center_pad(clip[bounds[0]:bounds[1]],
                          SAMPLE_RATE * fixed_ms // 1000)
        items.append((name, f"tts_{vid}", lambda c=clip: c))
    return write_clips(items, out_dir, "other_neg", overwrite)


def edge_synth(voice, text, rate):
    import edge_tts
    import soundfile as sf

    async def run():
        audio = b""
        comm = edge_tts.Communicate(text, voice, rate=rate)
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
        return audio

    audio = asyncio.run(run())
    if not audio:
        raise RuntimeError("no audio returned")
    return sf.read(io.BytesIO(audio), dtype="float64")


def sapi_voices():
    cmd = ("Add-Type -AssemblyName System.Speech;"
           "(New-Object System.Speech.Synthesis.SpeechSynthesizer)"
           ".GetInstalledVoices() | % { $_.VoiceInfo.Name }")
    res = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                         capture_output=True, text=True, timeout=60)
    return [v.strip() for v in res.stdout.splitlines() if v.strip()]


def sapi_synth(voice, text, rate):
    import soundfile as sf

    speed = {"-10%": -1, "+0%": 0, "+10%": 1}.get(rate, 0)
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "out.wav")
        cmd = ("Add-Type -AssemblyName System.Speech;"
               "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
               f"$s.SelectVoice('{voice}');$s.Rate={speed};"
               f"$s.SetOutputToWaveFile('{wav}');$s.Speak('{text}');$s.Dispose()")
        subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       check=True, capture_output=True, timeout=60)
        return sf.read(wav, dtype="float64")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join("data", "kws", "other_neg"))
    ap.add_argument("--backend", choices=["auto", "edge", "sapi"], default="auto")
    ap.add_argument("--max-clips", type=int, default=300)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    backend = args.backend
    if backend in ("auto", "edge"):
        try:
            edge_synth(EDGE_VOICES[0], "banana bread", "+0%")
            backend = "edge"
        except Exception as e:  # noqa: BLE001
            if backend == "edge":
                print(f"edge-tts failed: {e}")
                sys.exit(1)
            print(f"edge-tts unavailable ({e}); falling back to SAPI")
            backend = "sapi"
    if backend == "edge":
        voices, synth = EDGE_VOICES, edge_synth
    else:
        voices, synth = sapi_voices(), sapi_synth
        if not voices:
            print("No SAPI voices installed.")
            sys.exit(1)
    print(f"Backend: {backend}, {len(voices)} voice(s)")
    jobs = plan_jobs(voices, PHRASES, RATES, args.max_clips)
    print("TTS:", generate(args.out, synth, jobs, overwrite=args.overwrite))


if __name__ == "__main__":
    main()
