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
- `firmware/` — PlatformIO project (`[env:seeed_xiao_esp32s3]` raw capture, `[env:kws_detect]` Stage-1 only, and `[env:kws_embed]` full 2-stage KWS + SpeakerEmbedder + NVS voiceprint with live `'M'` mic enrollment, `'R'` NVS reset, `'E'` binary enroll, `'V'` Stage-2 parity, and `'W'` full 2-stage parity).
- `runs/kws_si/` — Verified **speaker-independent** Stage-1 `"banana bread"` int8 model (`36.7 KiB`, trained on owner XIAO clips + 47 Edge Neural TTS voices; `95.45%` owner `session_03` recall & `95.24%` unseen-voice recall @ `thr = 0.60`, `0%` FA on `tts_near_miss`/`own_neg`/`other_neg`/`noise`).
- `runs/emb01/` — Verified Stage-2 `SpeakerEmbedder` int8 model (`41.9 KiB`, `64-D`, zero-shot owner `EER = 8.75%`, open-set unseen `EER = 8.40%`, `AUC = 0.9693`) + enrolled 5-clip multi-session owner voiceprint (`threshold = 0.65`).
- `runs/kws_v1/` — Legacy owner-only Stage-1 baseline (`36.7 KiB`).
- `tools/` — Dataset builder (`build_si_kws_dataset.py`), Stage-1 breakdown (`eval_si_stage1.py`), DSP parity tests (`test_firmware_dsp_parity.py`), and live 2-stage hardware verification (`verify_2stage_device.py`).
- `EMBEDDING_SPEC.md` — Architecture, TFLite Micro deployment constraints, enrollment protocol, and validation gates.
- `V1_LESSONS_LEARNED.md` — All 16 ML/DSP/TFLM/ESP-NN bugs discovered and fixed in v1 so they never recur here.

## Live Hardware Verification (XIAO ESP32-S3, `COM4`)

Verified via `tools/verify_2stage_device.py --port COM4` (`runs/kws_si/device_2stage_validation.json`, 40 test clips):

- **Parity:** `max |kws_host - kws_dev| = 0.0156` (`< 0.02` PASS), `max |cos_host - cos_dev| = 0.0136` (`< 0.02` PASS)
- **Stage 1 (Speaker-Independent KWS, `64.6 ms`):** `10/10` (`100%`) owner `session_03`, `10/10` (`100%`) unseen TTS `"banana bread"` voices, `0/20` (`0%`) negatives (`near_miss`/`own_neg`/`other_neg`/`noise`)
- **Stage 2 (Speaker Verification, `108.1 ms`, `cos >= 0.65`):** `10/10` (`100%`) owner accepted (`0.697–0.859`), `10/10` (`100%`) unseen TTS speakers rejected (`0.359–0.646`)
- **Footprint (`[env:kws_embed]`):** RAM `53.9%` (`176.6 KB / 320 KB`), Flash `15.8%` (`529.1 KB / 3.3 MB`), Stage-2 arena in PSRAM (`149.6 KB`, 0 B internal SRAM)

## Quick Verification

```powershell
# Run all unit tests (embedding + training + tools + C++ DSP parity)
python -m pytest embedding training tools -q

# Flash 2-stage firmware & verify on live XIAO ESP32-S3
pio run -d firmware -e kws_embed -t upload --upload-port COM4
python tools/verify_2stage_device.py --port COM4 --metrics none --kws-thr 0.60
```

## Serial Commands

- **R** Resets embedded voice centroid back to Authors
- **M** Prompts user to enroll new voiceprint printing `=== LIVE MIC ENROLLMENT (5 clips) ===` and then walking the user through recording three clips for their voiceprint
