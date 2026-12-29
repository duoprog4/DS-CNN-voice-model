# Scope

> **Status:** capture stage done. The task pivoted on 2026-12-06 from speaker ID to **speaker-dependent key-phrase detection** ("banana bread", owner's voice only). The training pipeline, model, TFLite deployment, and on-device inference are **not yet implemented** — this document describes the intended end state.

## Overview

Detect one fixed key phrase — **"banana bread"** — spoken by the device owner, running on-device on a Seeed Studio XIAO ESP32S3 Sense via TensorFlow Lite Micro (int8), developed through VS Code + PlatformIO. The output is a binary "phrase detected" signal, not a speaker embedding.

This is a deliberate simplification of the original speaker-ID plan: one phrase, one speaker, binary classifier. It drops the 128-d embedding + cosine-similarity architecture in favor of a small end-to-end detector.

## In Scope

- One fixed phrase, owner's voice only (speaker-dependent)
- Binary log-mel window classifier: phrase vs everything else
- Training pipeline (Python): trimmed clips → log-mel (40 bins, 25 ms / 10 ms) → small depthwise-separable CNN → sigmoid
- Data buckets: positives, owner's other speech, other speakers (including other speakers saying the phrase), noise/silence, near-miss phrases
- Float32 export → int8 post-training quantization → TFLite Micro on ESP32-S3
- Streaming inference: sliding window + temporal smoothing
- Validation: recall at false-accepts-per-hour on held-out sessions

## Out of Scope

- Speaker identification / verification (the original 128-d embedding + cosine plan)
- Speaker-independent keyword spotting (working for any voice)
- Multiple phrases, command vocabularies, dialogue
- On-device training or enrollment updates (enrollment is offline)
- General-purpose audio embeddings for similarity search

## Architecture

```
Raw audio (16 kHz mono)
  → energy trim → fixed 1.2 s window
  → log-mel spectrogram (40 bins, 25 ms window, 10 ms hop) → [1, 120, 40]
  → DS-CNN (depthwise-separable convs + stride downsampling)
  → global average pooling → dense → sigmoid
  → phrase probability → 2-of-3 window smoothing → trigger
```

## Hardware / Toolchain

- Board: Seeed Studio XIAO ESP32S3 Sense (ESP32-S3R8, 240 MHz, 8 MB flash, 8 MB octal PSRAM, onboard OV2640 camera + SD slot) (~512 KB internal SRAM, 8 MB PSRAM, 8 MB flash)
- Framework: Arduino or ESP-IDF via PlatformIO
- Runtime: TFLite Micro (int8 quantized `.tflite` embedded as C array)
- Mic: onboard PDM MEMS microphone (MEMSensing MSM261D3526H1CPM) on the XIAO ESP32S3 Sense expansion board — GPIO42 CLK, GPIO41 DATA
- Memory strategy: keep the int8 model and peak tensors small enough for ~512 KB internal SRAM; use 8 MB PSRAM for audio buffers and log-mel rings; 8 MB flash holds the .tflite
- Capture path: `firmware/src/main.cpp` + `tools/capture_serial.py` (done); dataset trimming via `tools/trim_clips.py`

## Risks / Open Questions

- "Banana" and "bread" are common individual words — near-miss negatives are mandatory or the detector fires on ordinary speech
- Media (cooking shows, YouTube) contains the exact phrase — expect some false accepts with TV/radio in the room; add media negatives and tune the threshold
- One-speaker training can overfit session acoustics — split by session, vary mic distance/noise, augment aggressively
- Other people saying "banana bread" must be negatives; otherwise the model has never seen the phrase in another voice and will likely accept it
- Int8 quantization may shift the operating point — re-check recall/FA after conversion, not just accuracy
- Streaming latency: 1.2 s window, inference every 100–200 ms; smoothing adds 100–200 ms

## Dataset Requirements (owner's voice, single phrase)

| Bucket | Content | Target count |
|---|---|---|
| `positive` | Owner saying "banana bread" | 100–200 clips |
| `own_neg` | Owner saying other sentences, numbers, names | 200–500 clips |
| `other_neg` | Other speakers (including other people saying the phrase), LibriSpeech / VCTK | 1,000–3,000 clips |
| `noise` | ESC-50 / FSD50K, room tone, TV, wind | 500–1,000 clips |
| `near_miss` | "banana" alone, "bread" alone, "banana split", fragments, slow two-part phrase | 100–200 clips |

- Minimum viable: one pilot session (20 positives + 20 own negatives) just to validate capture and tooling
- Robust: 5+ positive sessions across different days/times, 2+ distances per session, normal/quiet/loud/fast styles
- Other-speaker negatives are required even though the target is owner-only: positives are one voice, so the model must not learn "is this the owner?" from the other voices alone — own-voice negatives force it to key on the phrase
- Other people saying "banana bread" are especially valuable hard negatives (should score low, not high)
- Split by session: never put clips from one session in both train and test

## Validation Protocol

- Window-level: recall on positive windows and false accepts per hour on negative audio, using the same 1.2 s window / 100 ms hop as the device
- Stream-level: trigger when at least 2 of the last 3 windows are above threshold; measure latency from phrase end to trigger
- Acceptance gate (tune from data): recall ≥ 0.95 at ≤ 1 false accept/hour on a held-out session
- Final validation on the target hardware, not host-side alone