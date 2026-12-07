# Embedded Voice Embedding — 2-Stage Wake Word + Speaker Verification (XIAO ESP32-S3)

Offline, 2-stage speaker-verified wake-word pipeline running on a Seeed Studio XIAO ESP32-S3 Sense:

```
PDM Mic (16 kHz)
  └─► BiquadHpf (120 Hz + 4x gain)
        └─► LogMelExtractor (120×40 int8 ring buffer, 5.6 ms / 10 frames)
              ├─► Stage 1 (always-on, every 100 ms): DS-CNN Wake Word ("banana bread", 36.7 KiB int8, 64.6 ms)
              │     └─► 2-of-3 TriggerLatch
              └─► Stage 2 (on wake trigger only): SpeakerEmbedder (64-D int8 embedding)
                    └─► Cosine similarity vs enrolled owner voiceprint (3–5 clips)
                          └─► Verified trigger (LED + USB serial event)
```

## Layout

- `embedding/` — Speaker embedding network (`SpeakerEmbedder` + `ArcFaceHead`), multi-speaker dataset/sampler, training loop, EER/minDCF/cosine evaluation, speaker enrollment (`enroll.py` → JSON + C header), and Colab notebook.
- `training/` — Shared exact log-mel DSP (`features.py`), audio augmentation (`augment.py`), Stage-1 KWS model + TFLite int8 / C-header exporters.
- `firmware/` — PlatformIO project (`[env:seeed_xiao_esp32s3]` raw capture + `[env:kws_detect]` ESP-NN accelerated streaming inference) seeded from `embedded-voice-model@v1.0-banana-bread`.
- `runs/kws_v1/` — Verified Stage-1 `"banana bread"` int8 model (`36.7 KiB`, `0.9545` test recall @ `0.000 FA/h`, `max |p_host - p_dev| = 0.0117` on ESP32-S3).
- `tools/` — Capture, segmentation, DSP parity tests (`test_firmware_dsp_parity.py`), and live hardware verification (`verify_device.py`).
- `EMBEDDING_SPEC.md` — Architecture, TFLite Micro deployment constraints, enrollment protocol, and validation gates.
- `V1_LESSONS_LEARNED.md` — All 16 ML/DSP/TFLM/ESP-NN bugs discovered and fixed in v1 so they never recur here.

## Quick Verification

```powershell
# Run all unit tests (embedding + training + tools + C++ DSP parity)
python -m pytest embedding training tools -q
```
