# Bugs Found and Fixed — "Banana Bread" DS-CNN Training & Data Pipeline

This document records the 12 bugs and fixes discovered chronologically during the
key-phrase detector debugging session. The work began at a model that learned
nothing (`val_recall = 0.000`, `test recall = 0.000`) and ended at a model that
separates positives from every negative bucket on the fixed 100 ms grid and in
simulated streaming (`val_auc = 1.000`, `min_bucket_auc = 1.000`, 100% stream
recall on both `val` and `test`, 0 dataset anomalies, 341 passing unit tests).

## Quick Summary

| # | Category | Bug | Files Changed |
|---|----------|-----|---------------|
| 1 | Sampler / training | Tiny epochs from `BalancedBatchSampler` (10 batches/epoch) | `training/dataset.py`, `training/train.py`, `training/test_dataset.py` |
| 2 | Metrics / early stop | Misleading global AUC + 0-FA validation cliff | `training/train.py` |
| 3 | Augmentation | 100% noise mixing, double ±400 ms shift, duplicate worker RNG, `KeyError: 'snr_db'` | `training/dataset.py`, `training/train.py`, `training/test_dataset.py` |
| 4 | Model / augmentation | Rank-1 first-layer bottleneck + heavy augmentations | `training/model.py`, `training/test_model.py`, `training/train.py` |
| 5 | Colab notebook | Skipping re-extraction of updated code & dataset | `training/train_colab.ipynb` |
| 6 | Data / splits | Session/volume imbalance, tiny `positive`/`near_miss` train splits | `tools/make_splits.py`, `data/kws/` |
| 7 | Hardware / DSP | Sub-100 Hz XIAO PDM rumble & low speech level | `tools/segment_utterances.py`, `tools/test_segment_utterances.py`, `data/kws/` |
| 8 | Model | Global average pooling destroying temporal phrase order | `training/model.py`, `training/test_model.py` |
| 9 | Data / loss | Short `< 450 ms` fragments + sigmoid saturation (`pos_weight=4.0`) | `tools/segment_utterances.py`, `training/train.py`, `training/train_colab.ipynb` |
| 10 | Prompt bank | Exact spoken homophone `"banana bred"` in `near_miss` | `tools/record_prompts.py`, `data/kws/near_miss/`, `data/kws/manifest.csv` |
| 11 | Stream eval | 0.4 s concatenation gap synthesizing `"banana bread"` + unshifted negatives | `training/train.py`, `training/dataset.py`, `training/test_dataset.py` |
| 12 | Window eval | Single geometric `_center_window` misalignment | `training/train.py` |

---

## 1. Severe undertraining from tiny epochs (`BalancedBatchSampler`)

**Symptom.** 19 epochs barely moved `train_loss` (`0.9835 -> 0.8877`); `val_recall = 0.000`, `test recall = 0.000`. The model never converged.

**Root cause.** `BalancedBatchSampler` sized each epoch to `ceil(num_positives / pos_per_batch)` = `ceil(46 / 5) = 10` batches/epoch. That is only 190 total gradient steps before early stopping, and only ~4% of the `other_neg` pool and ~10% of the `noise` pool were visited per epoch because the per-bucket queues were reset every epoch. The model saw a tiny, repeating slice of the negatives and never learned a generalizable boundary.

**Fix.** Added a `batches_per_epoch` parameter to `BalancedBatchSampler` (`training/dataset.py`) and a `--steps-per-epoch` CLI flag (default `0` = auto `max(ceil(n_pos/pos_per_batch), ceil(n_neg/neg_per_batch))`, ~93–102 batches/epoch) in `training/train.py`. Added unit tests covering the override and auto-sizing in `training/test_dataset.py`.

**Impact / Verification.** Epochs now cover the full negative pool; `train_loss` dropped steadily and per-bucket AUCs began separating. The sampler is reproducible per seed and per epoch (`test_sampler_set_epoch_resets_sequence`, `test_sampler_batches_per_epoch_override`).

---

## 2. Misleading global AUC + 0-FA validation cliff causing premature early stopping

**Symptom.** Global `val_auc` hit `0.970` on Epoch 1 before the model learned anything while `val_recall` stayed `0.000`; early stopping halted training at Epoch 19, freezing a useless checkpoint.

**Root cause.** The `val` split held only `0.665 h` of negative audio (`< 1.0 h`), so a `<= 1.0 FA/h` budget required **0** false accepts out of ~24,000 windows. `other_neg` (73.5% of val windows) separated trivially and inflated the global AUC, while `near_miss` and `own_neg` sat near `0.50–0.60`. The global AUC masked the buckets that actually mattered, and the 0-FA cliff made early stopping trigger on a noise floor.

**Fix.** Added `per_bucket_auc`, `min_bucket_auc`, and `score_summary` diagnostics in `training/train.py`; added a `--min-epochs` flag; changed checkpoint tie-breaking to prioritize `min_bucket_auc` before global `auc`.

**Impact / Verification.** Checkpoint selection now tracks the hardest bucket rather than the easy one, preventing premature stops on a saturated global AUC. The `min_bucket_auc` tie-breaker is visible in every epoch log line.

---

## 3. Dataset augmentation bugs (100% noise mixing, double ±400 ms shift, duplicate worker RNG, `KeyError: 'snr_db'`)

**Symptom.** The model never saw clean speech; positives could be shifted ±400 ms; multi-worker DataLoader duplicated RNG streams; adding `p_noise < 1.0` crashed `default_collate` with `KeyError: 'snr_db'`.

**Root cause.** `KwsDataset._add_noise()` mixed ESC-50 noise into 100% of clips including `"noise"` clips (double-noising the noise bucket). `KwsDataset._sample_start` shifted positives ±200 ms and `AugmentPipeline` shifted them ±200 ms again (cumulative ±400 ms). No `worker_init_fn` was passed to `DataLoader`, so each worker shared the dataset's RNG stream. PyTorch `default_collate` required identical keys in every `meta` dict in a batch, so a batch mixing a noise-mixed clip (with `snr_db`/`noise`) and a clean clip (without) crashed.

**Fix.** Added `p_noise` to `KwsDataset` (`training/dataset.py`) and skipped noise-on-noise clips; disabled `AugmentPipeline` time shift (`p_time_shift=0.0`) in `training/train.py`; added top-level `_worker_init_fn` and a custom `_collate_batch` in `training/train.py`; added tests in `training/test_dataset.py`.

**Impact / Verification.** Clean speech is now seen, positives shift at most ±200 ms, workers get distinct RNG streams, and mixed-key batches collate cleanly. `test_noise_probability_and_skip_noise_bucket` and `test_augment_receives_meta_and_only_runs_on_train` cover the new behaviour.

---

## 4. Rank-1 first-layer bottleneck in `DSCNN` + overly heavy augmentations

**Symptom.** After 1,200+ steps, `train_loss` stalled at `0.70` and `min_auc` stalled around `0.60`.

**Root cause.** Block 0 in `training/model.py` was `DepthwiseSeparableBlock(1, 16)`, running `Conv2d(1, 1, 3x3) -> Conv2d(1, 16, 1x1)` — forcing the entire spectrogram through a single 3x3 filter (a rank-1 bottleneck). Simultaneously, heavy stacked augmentations (`gain -20..+10 dB`, `p_noise=0.6`, `speed`, `pitch`, `SpecAugment p=0.8` with 2x8 freq / 2x15 time masks) suppressed convergence; disabling augmentation dropped loss from `0.76 -> 0.15` in 8 epochs.

**Fix.** Replaced Block 0 with `ConvStemBlock(1, 16)` (standard `Conv2d(1, 16, 3x3) -> BN -> ReLU -> MaxPool2d(2, 2)`) in `training/model.py` (updating `training/test_model.py`), and moderated `AugmentPipeline` settings + `--p-noise 0.4` in `training/train.py`.

**Impact / Verification.** The stem now exposes 16 independent spatial filters instead of one; `train_loss` dropped below 0.20 within a few epochs and `min_auc` climbed past 0.80.

---

## 5. Colab notebook skipping re-extraction of updated code & dataset (`train_colab.ipynb`)

**Symptom.** Re-running in an existing Colab runtime silently reused stale `training/` scripts or stale `data/kws/` files, so fixes never reached the runtime.

**Root cause.** Cell 2 gated extraction on `if not os.path.exists(.../training/train.py)`, so once extracted, neither the code nor the dataset was ever refreshed.

**Fix.** Updated Cell 2 in `training/train_colab.ipynb` to compare the `manifest.csv` SHA-256 inside `banana_bread_colab.zip` against `/content/workspace/data/kws/manifest.csv`, re-extracting the full archive on dataset changes and always refreshing `training/`.

**Impact / Verification.** Every re-run picks up the latest code and dataset; the manifest hash check ties the runtime to the exact split shipped in the zip.

---

## 6. Severe session/volume imbalance and tiny `positive` / `near_miss` training splits

**Symptom.** `other_neg` (`1.000`) and `noise` (`0.999`) separated cleanly, but `val near_miss` plateaued at `0.50–0.60`.

**Root cause.** `train` had only 46 positives (2 sessions) and 34 `near_miss` clips from 1 single session (`near_03`), with 7–19 dB session-to-session loudness differences. The model could learn loudness/room shortcuts instead of phonetic structure, so held-out near-misses from other sessions failed.

**Fix.** Recorded `session_06`–`08`, `near_04`–`07`, and `neg_05` on the `Goop Book`, transferred over Rex, and regenerated session splits (`tools/make_splits.py`).

**Impact / Verification.** `train` positives grew from 46 to 188 across 5 sessions (203 after HPF re-segmentation & cleanup) and `near_miss` from 34 (1 session) to 174 across 5 sessions (214 after HPF re-segmentation & homophone removal), removing the single-session shortcut and giving the model diverse phonetic realizations across varied rooms and distances.

---

## 7. Sub-100 Hz XIAO PDM mic rumble (98%–99.9% of raw energy) & low speech level (major hardware/DSP root cause)

**Symptom.** Even with 5x more data, `val near_miss` stayed at `0.503` (and dipped to `0.207`); `dataset_audit.py` flagged 49 merged `> 2.5 s` anomalies; mel timelines showed flat middles with DC edge spikes.

**Root cause.** Spectral analysis of raw XIAO ESP32-S3 PDM recordings showed 98%–99.9% of signal energy was `< 100 Hz` PDM drift/rumble (`-25 to -30 dBFS`), while actual `300–4000 Hz` speech sat at `-47 to -37 dBFS` (~50 dB SNR above a `-85 dBFS` floor). This caused `segment_utterances.py` to cut on rumble rather than speech, flooded the low mel bins (`FMIN=20 Hz`), and caused `KwsDataset._add_noise` to scale ESC-50 noise to the loud rumble (drowning the speech).

**Fix.** Added `condition_stream()` (causal 2nd-order Butterworth `120 Hz` HPF biquad + fixed `4x` / `+12 dB` linear gain, matching the future ESP32-S3 C firmware) to `tools/segment_utterances.py` + test in `tools/test_segment_utterances.py`, and re-segmented all 21 raw XIAO sessions.

**Impact / Verification.** Anomalies dropped **49 -> 0**, `val own_neg` AUC jumped to `1.000`, and `val near_miss` jumped `0.503 -> 0.870+`. The HPF also aligns the offline pipeline with the on-device firmware conditioning.

---

## 8. Global average pooling (`AdaptiveAvgPool2d(1)`) destroying temporal phrase order

**Symptom.** Even on HPF-cleaned audio, `DSCNN` with `AdaptiveAvgPool2d(1)` and a ~460 ms conv receptive field could not reliably tell `"banana"` followed by `"bread"` from single-word or reversed/partial near-misses.

**Root cause.** `AdaptiveAvgPool2d(1)` collapses the entire time axis into a single slot, erasing the temporal order that distinguishes `"banana bread"` from `"bread banana"` or partial phrases.

**Fix.** Replaced `AdaptiveAvgPool2d(1)` in `training/model.py` with TFLite-Micro-native `AvgPool2d(kernel_size=(3, 2), stride=(2, 2), padding=(1, 0), count_include_pad=False)` (`[B, 64, 7, 2] -> [B, 64, 4, 1]`, 23,153 params / ~23 KB int8), preserving 4 ordered temporal slots. Updated `training/test_model.py`.

**Impact / Verification.** `test near_miss` AUC jumped to `0.997–0.999` and `val near_miss` to `0.94–0.96`; the model now distinguishes word order and partial phrases.

---

## 9. Short `< 450 ms` non-phrase fragments in `positive` + sigmoid saturation (`pos_weight=4.0`, no label smoothing)

**Symptom.** `val_recall` jumped erratically (`0.229 -> 0.000 -> 0.171 -> 0.000`), `thr` saturated at `0.9998`, and `val positive` had `pos_min = 0.465`.

**Root cause.** Segmenting `positive` with `min_speech_ms=250` let 58 short `< 450 ms` clicks/breaths/fragments into `train positive` and 8 into `val positive` (`session_05`). Meanwhile `pos_weight=4.0` on already-oversampled batches pushed logits into float32 sigmoid saturation (`0.9998`) and under-penalized false accepts, so the threshold tuned on a saturated logit collapsed recall.

**Fix.** Re-segmented `positive` sessions with `--min-speech-ms 450 --min-silence-ms 700` (0 fragments in `val`), added `--label-smoothing 0.05` in `training/train.py`, and set `--pos-weight 1.0 --label-smoothing 0.05 --weight-decay 1e-3` in `training/train_colab.ipynb`.

**Impact / Verification.** No sub-450 ms fragments remain in `val positive`; logits stay in the usable sigmoid range (`thr` no longer pins at `0.9998`); recall stabilizes across epochs.

---

## 10. Exact spoken homophone `"banana bred"` inside `near_miss` prompt bank & recordings

**Symptom.** Held-out `TEST min_bucket_auc` hit `1.000`, yet `val` froze `threshold = 0.9703` due to 1 single `near_miss` clip (`per_bucket_false_clips: {'near_miss': 1}`), crushing recall.

**Root cause.** `tools/record_prompts.py` included `"banana bred"` (a 100% spoken homophone of `"banana bread"`, `/bəˈnænə brɛd/`) twice in `_near_miss()`. A 7-fold out-of-fold scan + manual listening check confirmed `near_04_utt_006.wav` (`val`) and `near_03_utt_019.wav` (`train`) were literally spoken `"banana bread"` (while keeping `near_07_utt_006.wav`, which was `"banana"` + sigh).

**Fix.** Replaced `"banana bred"` with `"banana shed"` in `tools/record_prompts.py` and removed the two confirmed homophone clips from `data/kws/near_miss` and its manifest.

**Impact / Verification.** `val` reached `auc = 1.000, min_auc = 1.000` (`near_miss` max `0.285`, `own_neg` max `0.234`) and `val`/`test` stream recall hit `100%`. The threshold no longer collapsed on a single mislabeled clip.

---

## 11. Stream concatenation gap (`0.4 s`) synthesizing `"banana bread"` + unshifted training negatives

**Symptom.** `test near_miss` had `window neg_max = 0.187` yet `test stream` fired 8 FAs above `0.648` (`val` had `window neg_max = 0.285` yet fired 14 FAs).

**Root cause.** `STREAM_GAP_S = 0.4` was shorter than the `1.2 s` window, so `_build_stream_audio` let a single `1.2 s` window straddle Clip A (`"banana"`) + Clip B (`"bread"`) to synthesize `"banana bread"`. Also, `KwsDataset._sample_start` never time-shifted `near_miss` or short negatives during training, leaving the model untrained on off-center near-miss positions.

**Fix.** Changed `STREAM_GAP_S = 1.2` in `training/train.py`, added `neg_shift_ms` (`--neg-shift-ms 300.0`) to `KwsDataset` (`training/dataset.py`), and added `test_neg_shift_ms_shifts_train_near_miss_only` in `training/test_dataset.py`.

**Impact / Verification.** No `1.2 s` stream window can straddle two adjacent negative clips; near-misses and short negatives are trained at off-center positions (`test_neg_shift_ms_shifts_train_near_miss_only` passes; 341 total unit tests green). Confirmed in Colab run `dscnn-20261207T080755Z-seed42`: **0 stream FAs** across 38,000 `val` windows (1.06 h) and 35,798 `test` windows (0.99 h) — `fa/h = 0.000` in every bucket.

---

## 12. Single geometric `_center_window` misalignment in `_window_metrics`

**Symptom.** `val stream` and `test stream` both hit `100%` recall (52/52 positives) at `thr = 0.648`, yet `window` got only `70%` (`val`) / `68%` (`test`) (`pos_min = 0.064`), causing checkpoint selection to roll back from Epoch 35 (`min_auc = 1.000`) to Epoch 24.

**Root cause.** 17/30 `val` positives were `> 1.2 s` (up to `2.08 s`) with speech center-of-mass up to `367 ms` off-center (`194 ms` on `test`), so scoring only the single geometric `_center_window` clipped the phrase and under-scored positives whose speech was off-center.

**Fix.** Updated `_positive_window_features` and `_window_metrics` in `training/train.py` to pad positive clips by `±0.2 s`, score them across the fixed `100 ms` grid, and take each clip's peak grid probability.

**Impact / Verification.** Positives are now evaluated on the same fixed `100 ms` grid as negatives (`training-spec.md` §2.1). Confirmed in Colab run `dscnn-20261207T080755Z-seed42` (best epoch 37, frozen threshold `0.876066`): **`val window` recall = `0.967` (29/30) at `0.000 FA/h`**, **`test window` recall = `0.955` (21/22) at `0.000 FA/h`**, and **`test stream` recall = `0.955` (21/22) at `0.000 FA/h`** — **`acceptance: PASS (window=True, stream=True)`**.

---

## Final State — Stage 3 Acceptance PASSED

- **Model version:** `dscnn-20261207T080755Z-seed42` (`23,153` params / ~23 KB int8, best epoch 37, frozen threshold `0.876066`, `manifest_sha256 = b7e8fc86...`)
- **Held-out Test:**
  - `per_bucket_auc`: `near_miss=1.000`, `noise=1.000`, `other_neg=1.000`, `own_neg=1.000`
  - `score_summary`: `pos_min=0.8555`, `pos_median=0.9925`, `neg_max=0.7521` (`near_miss=0.5187`, `noise=0.6805`, `own_neg=0.7184`, `other_neg=0.7521`) — clean `+0.103` margin between the lowest test positive and the highest of all 22,489 test negatives
  - `test window`: **recall = `0.955` (21/22), `fa/h = 0.000`** (`0` FAs in every bucket)
  - `test stream`: **recall = `0.955` (21/22), `fa/h = 0.000`** (`0` FAs across 35,798 windows / 0.99 h)
- **Validation:** `val window` recall = `0.967` (29/30) at `0.000 FA/h`; `val stream` = `0.000 FA/h` across 38,000 windows (1.06 h)
- **Acceptance gate:** **`PASS (window=True, stream=True)`**
- **Dataset audit & tests:** `0` anomalies; `341 passed` (`python -m pytest tools training -q`)

---

## 13. Reference TFLite Micro & naive DFT exceeded `< 100 ms` on-device latency (`744 ms/hop`)

**Symptom.** Initial live flash of `[env:kws_detect]` using `Chirale_TensorFLowLite@2.0.0` + naive `20×20` DFT + `double` mel accumulation ran at `feat_us = 134.9 ms` (10 frames) and `inf_us = 608.7 ms` (`743.6 ms` total per 100 ms hop — 7.4× over the `< 100 ms` budget).

**Root cause.** `Chirale_TensorFLowLite` links unoptimized portable C++ reference kernels (no ESP32-S3 PIE SIMD), and `LogMelExtractor::compute_frame` executed dense `20×20` inner loops plus `40×201` software-emulated `double` mel MACs (ESP32-S3 has single-precision hardware FPU only).

**Fix.** Switched `[env:kws_detect]` in `firmware/platformio.ini` to Espressif's ESP-NN accelerated `nickjgniklu/ESP_TF@^2.1.2` with `-DESP_NN -DCONFIG_NN_OPTIMIZED -DARCH_ESP32_S3 -O2`, and optimized `LogMelExtractor` in `firmware/include/kws_dsp.h` and `firmware/src/kws_dsp.cpp` with radix-(4×5) 20-pt sub-DFTs and precomputed sparse `float` mel support ranges (`mel_start_` / `mel_end_`).

**Impact / Verification.** Feature time (10 frames) dropped **`134.9 ms → 5.60 ms`** (24× speedup) while preserving `max_abs <= 2.8e-6`, `cosine = 1.000000` parity; int8 inference dropped **`608.7 ms → 64.57 ms`** (9.4× speedup); total per 100 ms hop is **`70.17 ms` (`< 100 ms` PASS)**.

---

## 14. ESP32-S3 `loopTask` 8 KB stack overflow in `LogMelExtractor::compute_window`

**Symptom.** Sending a test clip over `'T'` triggered `Guru Meditation Error: Stack canary watchpoint triggered (loopTask)` immediately inside `compute_window()`.

**Root cause.** `compute_window()` (`frame[400]`, 1.6 KB) called `compute_frame()` (`w[400]`, `t_re[20][20]`, `t_im[20][20]`, `power[201]`, 5.6 KB), consuming `> 7.2 KB` on Arduino ESP32's default `8 KB` `loopTask` stack.

**Fix.** Moved the five scratch arrays into `mutable` BSS member buffers on `LogMelExtractor` (`firmware/include/kws_dsp.h`, `firmware/src/kws_dsp.cpp`).

**Impact / Verification.** `loopTask` stack usage dropped to `< 400 B`; 42 consecutive test clips ran with zero resets (`RAM 49.1%`, `166.7 KB` internal SRAM free).

---

## 15. TensorFlow 2.22 per-channel `FULLY_CONNECTED` quantization silently corrupted `fc1` on TFLite Micro

**Symptom.** Even with bit-identical int8 input tensors (`q_sum = -56261` on host and device), on-device probabilities diverged severely from host (`diff = 0.664`).

**Root cause.** TensorFlow 2.22 enables per-channel quantization for `Dense` (`FULLY_CONNECTED`) weights by default (`fc1` had 64 distinct scales). TFLite Micro's `fully_connected_common.cc` only implements per-tensor scaling (`filter->params.scale`), silently applying a wrong scalar scale to all 64 `fc1` channels with no runtime error.

**Fix.** Set `converter._experimental_disable_per_channel_quantization_for_dense_layers = True` in `training/export_tflite.py`, re-exported `runs/exp01/model_int8.tflite` (`36.7 KiB`, Stage 4 gate `PASS`), regenerated `firmware/include/model_data.h`, and added a regression assertion in `training/test_export_tflite.py` verifying uniform per-tensor scales on all `FULLY_CONNECTED` weight tensors.

**Impact / Verification.** `fc1` scales became uniform across all 64 channels; negative clips dropped from `~0.20–0.54` to `0.0000–0.0234` and `session_03_utt_015` jumped from `0.7422` to `0.9805`.

---

## 16. `esp_nn_avg_pool_s8_esp32s3` assembly bug on padded `[1, 7, 2, 64] -> [1, 4, 1, 64]`

**Symptom.** After fixing Bug 15, `session_03_utt_009` still diverged (`host = 0.9883`, `dev = 0.0820`) despite bit-identical int8 input tensors.

**Root cause.** Enabling `preserve_all_tensors = true` and comparing intermediate tensor sums `T21..T37` between host and ESP32-S3 showed exact agreement across all 12 Conv/DepthwiseConv/MaxPool layers (`T32 sum = -95,205` vs host `-95,185`), with divergence starting strictly at Op 12 `AVERAGE_POOL_2D` (`T33 sum = -12,092` vs host `-27,115`) where `esp_nn_avg_pool_s8_esp32s3` mishandles `pad_h = 1` with `out_w = 1`.

**Fix.** Registered TFLite Micro's exact reference int8 `AveragePoolingEvalQuantized<int8_t>` via `resolver.AddAveragePool2D(ref_avg_pool)` directly in `firmware/src/kws_main.cpp` (~20 µs on 896 bytes, keeping all 18 ESP-NN SIMD kernels active on Conv2D, DepthwiseConv2D, MaxPool2D, and FullyConnected).

**Impact / Verification.** Live 42-clip hardware validation (`tools/verify_device.py --port COM4 --per-bucket 0`, saved to `runs/exp01/device_validation.json`) passed every Stage 6 gate:
- **Probability parity:** `max |p_host - p_dev| = 0.011719` (`< 0.02` **PASS**; **35/42 clips `0.00000` bit-exact**, including 20/20 negatives)
- **Latency:** `5.60 ms` (10 frames log-mel) + `64.57 ms` (int8 inference) = **`70.17 ms`** per 100 ms hop (`< 100 ms` **PASS**)
- **Memory:** tensor arena **`100,556 / 118,784 B`** (98.2 KiB, `< 200 KB` **PASS**); RAM `49.1%` (`160,948 / 327,680 B`); Flash `14.0%` (`466,439 / 3,342,336 B`)
- **Tests:** `348 passed` in `.venv_export` (TF 2.22), `346 passed, 2 skipped` in Python 3.15; both PlatformIO environments (`seeed_xiao_esp32s3` and `kws_detect`) build cleanly.