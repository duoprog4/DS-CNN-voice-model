# TODO — "banana bread" key-phrase detector

> Ordered work list per `training-spec.md` §8 and `scope.md`. Checkboxes are trackable in-repo.
> Current state: **Stages 1–5 DONE & Stage 6 hardware parity/latency verified on live XIAO ESP32-S3 (`COM4`)**; only live acoustic room/TV audit remains.

## Stage 1 — Capture (DONE)

- [x] Firmware: PDM mic → PCM stream over USB serial (`firmware/src/main.cpp`)
- [x] Host tool: frame parser + WAV writer + manifest (`tools/capture_serial.py`)
- [x] Wire protocol agreed both sides (`'U' + uint32 LE count + int16 LE payload + uint16 LE checksum + 'E'`)
- [x] Parser round-trip tests (`tools/test_capture_serial.py`) — 12 cases pass
- [x] Firmware sanity (constant consistency, buffer size, `I2S.read() == -1` only invalid marker)
- [x] PlatformIO build (RAM 6.8% / Flash 9.8%; audio buffer in PSRAM)
- [x] Static analysis clean

## Stage 2 — Dataset (BLOCKER)

- [x] Lock phrase: **"banana bread"**, owner's voice only
- [x] Trim/label tool: `tools/trim_clips.py` (energy trim, 1.2 s center-pad, per-bucket manifests)
- [x] Trim tool tests (`tools/test_trim_clips.py`) — 8 cases pass
- [x] Segmentation tool: `tools/segment_utterances.py` (stitch frames, split on energy, label)
- [x] Segmentation tests (`tools/test_segment_utterances.py`) — 14 cases pass
- [x] Gap guard: capture writes `capture_status.txt`; segmentation refuses sessions with dropped frames
- [x] Capture tool: read timeout raised to 6 s (was printing phantom "dropped frame" messages)
- [x] Pilot session: 20 positives (`session_03`) + 20 own negatives (`neg_01`) captured with 0 dropped frames, segmented at -30 dBFS, and levels verified
- [x] 100–200 positives across 5+ sessions (255 positives across 7 sessions `session_02`–`08`, 299 near-misses across 7 sessions `near_01`–`07`, 293 own_neg across 5 sessions `neg_01`–`05`, all HPF-conditioned at 120 Hz + 4x gain, 0 anomalies)
- [x] 200–500 owner negatives, including "banana"/"bread" sentences (205 clips across `neg_01`–`neg_04`)
- [x] 2 other speakers saying "banana bread" + other sentences (`imp_01`: 27 clips, `imp_02`: 31 clips, both 0 dropped frames)
- [x] Public speech pool for `other_neg`: 2,000 LibriSpeech dev-clean clips (40 speakers) + 262 TTS voices (`tools/fetch_public_data.py`, `tools/generate_tts_negatives.py`)
- [x] Noise pool: 1,000 ESC-50 clips in `data/kws/noise` (room tone/TV still optional)
- [x] 100–200 near-miss clips (105 clips across `near_01`, `near_02`, `near_03`)
- [x] Split/hash tooling: `tools/make_splits.py` (writes `data/kws/splits.json`, SHA-256); re-run after new sessions
- [x] Choose final held-out positive sessions (`val=session_05`, `test=session_03`, `manifest_sha256=b7e8fc86...`)
- Tools added: `tools/record_prompts.py` (prompt banks), `tools/dataset_audit.py`, live level meter in `capture_serial.py`

## Stage 3 — Training

- [x] Env: Python 3.15, PyTorch 2.15, numpy, scipy, soundfile (`requirements.txt`)
- [x] Log-mel extraction (40 bins, 25 ms / 10 ms, 1.2 s → `[120, 40]`), exact librosa Slaney parity (`training/features.py`)
- [x] Dataset/dataloader with bucket sampling and session splits (`training/dataset.py`)
- [x] Model: 4× depthwise-separable blocks → GAP → dense → sigmoid (10,748 params, `training/model.py`)
- [x] Loss: BCE with `pos_weight`; batch mix 1 positive : 4–8 negatives (`training/train.py`)
- [x] Augmentation: gain, noise mixing, speed, pitch, time shift, SpecAugment (train only, `training/augment.py`)
- [x] Early stop on validation recall at fixed false-accept rate (`training/train.py`, `training/evaluate.py`)
- [x] Acceptance gate: recall ≥ 0.95 at ≤ 1 FA/hour on held-out session (`dscnn-20261207T080755Z-seed42`, 23,153 params, `test window` 0.955 @ 0.000 FA/h, `test stream` 0.955 @ 0.000 FA/h, PASS)
- [x] Record manifest hash, hyperparameters, per-bucket metrics, model version (`metrics.json`)

## Stage 4 — Export & Quantization (DONE)

- [x] Float32 `.tflite`, fixed input `[1, 120, 40]` (`runs/exp01/model_fp32.tflite`, `95.7 KiB`, max abs diff vs PyTorch `1.55e-06`)
- [x] Int8 post-training quantization, 200–500 representative clips across all buckets (`runs/exp01/model_int8.tflite`, `36.7 KiB`, 300 stratified clips, per-tensor `FULLY_CONNECTED` for TFLM compatibility)
- [x] Re-check window and stream metrics after quantization; reject if recall drops > 2 points (`runs/exp01/export_metrics.json`: `PASS`, `0.0000` recall drop, test window & stream `0.9545` @ `0.000 FA/h`, val-tuned threshold `0.886719`)

## Stage 5 — Deployment (ESP32-S3 + TFLite Micro) (DONE)

- [x] Convert int8 `.tflite` → C array; embed in firmware (`training/export_c_headers.py` → `firmware/include/model_data.h`, `dsp_config.h`, `mel_filterbank.h`)
- [x] Add TFLite Micro dependency in PlatformIO (`nickjgniklu/ESP_TF@^2.1.2` with ESP-NN S3 SIMD in `[env:kws_detect]`, preserving `[env:seeed_xiao_esp32s3]` capture firmware)
- [x] Size tensor arena (target < 200 KB internal SRAM; PSRAM for audio buffers) — `100,556 / 118,784 B` (98.2 KiB actual); RAM `49.1%` (`160,948 / 327,680 B`), Flash `14.0%` (`466,439 B`)
- [x] Port log-mel to C **exactly matching training** (filterbank table, dB scale, frame offsets) — `firmware/include/kws_dsp.h`, `firmware/src/kws_dsp.cpp` (radix-4×5 FFT + sparse float mel; `max_abs <= 2.8e-6`, `cosine = 1.000000`)
- [x] Streaming: 1.2 s ring buffer, feature frame every 10 ms, inference every 100–200 ms (`firmware/src/kws_main.cpp`, 120×40 circular int8 ring, 100 ms hop)
- [x] Trigger logic: 2-of-3 windows above threshold, latch and re-arm (`kws::TriggerLatch`, parity-tested against `simulate_stream_triggers`)
- [x] Serial debug output: timestamp + probability for each inference (`KWS,<ms>,<prob>,<trig>,<feat_us>,<inf_us>` + `DETECTED: banana bread` banner + LED pulse)

## Stage 6 — On-Device Validation (Hardware Parity & Latency PASSED)

- [x] Feature parity: host vs device log-mel cosine ≥ 0.999 / max abs diff < 1e-3 (`tools/test_firmware_dsp_parity.py`: `max_abs <= 2.8e-6`, `cosine = 1.000000`; bit-identical `q_sum = -56261` on ESP32-S3)
- [x] Probability parity: `|p_host − p_device| < 0.02` on identical input (`tools/verify_device.py --port COM4 --per-bucket 0` → `runs/exp01/device_validation.json`: **`max_diff = 0.011719`**, 35/42 clips `0.00000` bit-exact)
- [x] End-to-end recall/FA on held-out session matches host numbers (42/42 held-out test clips — all 22 positives + 20 negatives across all 4 negative buckets — matched host classification 100% on ESP32-S3 silicon)
- [ ] False-accept audit with TV/YouTube playing (contains "banana bread") — live room test with board on `COM4`
- [x] Latency < 100 ms/window; peak SRAM within budget (**`70.17 ms`** per 100 ms hop = `5.60 ms` feat + `64.57 ms` inf; tensor arena `98.2 KiB` / RAM `49.1%`)

## Notes / Open Questions

- Other people saying "banana bread" must be negatives — the target is owner-only
- TV/media false accepts are the realistic failure case; collect media negatives if needed
- One-speaker training overfits session acoustics — session splits and augmentation are not optional
- Int8 may shift the threshold — freeze the operating point after quantization
- Consider a second phrase later; the pipeline generalizes, but this scope is one phrase only