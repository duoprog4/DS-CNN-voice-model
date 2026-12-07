# Stage-2 Voice Embedding Spec — XIAO ESP32-S3

> Builds directly on `embedded-voice-model@v1.0-banana-bread` (`runs/kws_v1/`).
> Goal: decouple **what was said** (Stage-1 wake word `"banana bread"`) from **who said it** (Stage-2 speaker embedding + enrolled voiceprint cosine similarity) so any new user can enroll with 3–5 recordings without retraining the neural network.

## 1. Two-Stage On-Device Architecture

1. **Shared Front-End (already verified bit-exact on ESP32-S3):**
   - PDM 16 kHz mono → `BiquadHpf` (causal 2nd-order Butterworth 120 Hz + `4×` gain) → `LogMelExtractor` (40 Slaney mel bins, 25 ms / 10 ms, `120 × 40` circular int8 ring buffer, `5.60 ms` per 10 frames).
2. **Stage 1 — Always-On Wake Word (`runs/kws_v1/model_int8.tflite`):**
   - Runs every 100 ms (`64.6 ms`, `36.7 KiB` flash, `98.2 KiB` tensor arena).
   - 2-of-3 `TriggerLatch` gates Stage 2 so the embedder only runs when `"banana bread"` is detected (near-zero average compute overhead).
3. **Stage 2 — Speaker Embedder (`embedding/model.py`):**
   - Takes the **exact same `120 × 40` int8 log-mel ring buffer** already populated by Stage 1 (zero extra FFTs!).
   - Architecture (applying v1 Lesson #5 — replace rank-1 `in_channels=1` DW conv with full `ConvStemBlock(1, 24)`):
     - `ConvStemBlock(1 -> 24)` + 3× `DepthwiseSeparableBlock(24 -> 48 -> 64 -> 96)`
     - Temporal/spatial pooling → `Linear(192 -> 64)` → `BatchNorm1d(64)` → L2 normalize (on-device C++ L2 norm after int8 dequantize to avoid TFLM `RSQRT`/`L2_NORM` quirks!)
     - Training-only `ArcFaceHead(64, num_speakers, s=30.0, m=0.25)`
   - Budget: `< 60 KB` int8 `.tflite`, `< 150 KB` SRAM arena (can share or sequentially swap arena with Stage 1!), `< 100 ms` one-shot inference after wake trigger.
4. **Enrollment & Verification (`embedding/enroll.py`):**
   - **Offline or on-device enrollment:** capture 3–5 clean utterances of the owner, compute embeddings, average and L2-normalize into a 64-float (`256 B`) centroid stored in NVS flash (or baked via `owner_voiceprint.h`).
   - **Runtime decision:** `cos = dot(emb_norm, centroid) >= kSpeakerThreshold` → fire verified detection (LED + serial event `VERIFIED,<ms>,<kws_prob>,<cos_sim>`).

## 2. Hard TFLite Micro Constraints (Learned from v1)

Carry forward every hardware lesson from `V1_LESSONS_LEARNED.md`:
1. **No rank-1 `in_channels=1` depthwise stem:** Use standard `Conv2d(1, C0, 3×3)` for Block 0.
2. **Per-tensor `FULLY_CONNECTED` quantization:** Always set `converter._experimental_disable_per_channel_quantization_for_dense_layers = True` when exporting int8 `.tflite` with TF 2.16+.
3. **Avoid unsupported/buggy TFLM/ESP-NN ops:**
   - Replace `StatisticsPooling` (`sqrt(var)`) if int8 TFLM lacks `SQRT`/`REDUCE_MEAN` precision — verify exact TFLM op list & real-silicon parity (`max_cos_diff < 0.01`).
   - Keep `AveragePool2D` on TFLM's reference int8 kernel if padded `out_w == 1` triggers the ESP-NN S3 assembly bug (v1 Bug #16).
   - Perform final L2-normalization and cosine similarity in C++ float32 (`64` floats = `< 2 µs`).
4. **No large stack arrays:** Keep all DSP and embedding buffers in static BSS or PSRAM (Arduino `loopTask` stack is only `8 KB`).

## 3. Roadmap for Project 2

- [x] **Phase 1 — Architecture & TFLM-Safe Export Check:** Upgraded `embedding/model.py` Block 0 to `ConvStemBlock(1, 24)` (`24,960` params for 64-D), replaced `statistics_pooling` with pure-int8 `avg_max_pooling` + `forward_raw()`, built `embedding/export_tflite.py` (7 pure TFLM ops, `< 60 KiB` int8, uniform per-tensor `FULLY_CONNECTED` scales), and added the open-set + cross-session + binary `Voiceprint` validation harness (`embedding/validate_enrollment.py`, **477 passed**).
- [ ] **Phase 2 — Multi-Speaker Training Dataset:** Prepare LibriSpeech (train-clean-100 / dev-clean) + VoxCeleb/CommonVoice + XIAO owner/impostor sessions (`embedding/dataset.py`), keeping held-out impostors + owner test sessions strictly disjoint.
- [ ] **Phase 3 — Train & Evaluate Embedder:** Train `SpeakerEmbedder + ArcFaceHead` on Colab T4 (`embedding/train_embedding_colab.ipynb`); gate on EER (`<= 5%` on XIAO impostors saying `"banana bread"`) and verification recall (`>= 95%` at `<= 1%` FAR on impostors).
- [ ] **Phase 4 — Int8 Quantization & Enrollment:** Quantize embedder (`< 60 KB` int8), verify cosine parity vs PyTorch (`>= 0.99`), enroll owner centroid (`3–5` clips via `embedding/enroll.py`).
- [ ] **Phase 5 — 2-Stage ESP32-S3 Firmware + NVS On-Device Enrollment:** Integrate Stage-2 embedder into `[env:kws_embed]` in `firmware/`, support on-device `'E'` enroll command stored in ESP32 NVS flash, and validate live on `COM4` (`|cos_host - cos_device| < 0.02`, total latency `< 150 ms`).
