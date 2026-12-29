# Training & Deployment Spec — "banana bread" key-phrase detector

> Speaker-dependent key-phrase detection: one fixed phrase, owner's voice only, binary classifier on XIAO ESP32-S3 via TFLite Micro (int8). Capture is done (`firmware/`, `tools/capture_serial.py`); trimming/labelling is `tools/trim_clips.py`. See `scope.md` for rationale, `Generating Data.md` for the recording plan.

## 1. Dataset

### 1.1 Buckets

| Bucket | Content | Target |
|---|---|---|
| `positive` | Owner saying "banana bread" | 100–200 clips |
| `own_neg` | Owner saying other sentences/numbers/names | 200–500 clips |
| `other_neg` | Other speakers, including other people saying the phrase; LibriSpeech/VCTK | 1,000–3,000 clips |
| `noise` | ESC-50/FSD50K, room tone, TV, wind | 500–1,000 clips |
| `near_miss` | "banana", "bread", "banana split", fragments, paused "banana ... bread" | 100–200 clips |

Record positives on the target hardware. `other_neg` and `noise` may come from public datasets, but sample some TV/YouTube audio containing "banana bread" if available — that is the realistic failure case.

### 1.2 Format

- 16 kHz, mono, 16-bit PCM WAV (fixed by the capture pipeline)
- Clips trimmed to speech with 100 ms padding, center-padded to 1.2 s when shorter (`tools/trim_clips.py`)
- Clips longer than 1.2 s are allowed; training takes 1.2 s windows from them
- Raw capture is continuous 3 s frames; `tools/segment_utterances.py` stitches a session and splits it into one phrase per clip

### 1.3 Splits

- Split **by session** for positives: hold out 1–2 whole sessions for test
- Split by speaker for public speech: no speaker in both train and test
- Split by source file for noise
- Never augment validation/test data
- Keep a manifest hash with every run so the split is reproducible

## 2. Features

- Log-mel: 40 bins, 25 ms window (400 samples), 10 ms hop (160 samples), n_fft = 400, fmin = 20 Hz, fmax = 8000 Hz
- 1.2 s input = 19200 samples = 120 frames
- Framing: librosa `center=True`, then keep the first 120 frames (equivalent on device to padding 200 zeros on each side and taking 120 windows at offsets `0, 160, ..., 119*160`)
- Power → dB: `10*log10(max(mel, 1e-10))`, clamp to `[-100, 0]`, scale to `(x + 100) / 100`
- **Do not per-clip normalize loudness at inference** — use the fixed dB scale so absolute level is preserved; loudness variation is an augmentation, not a normalization
- Bake the mel filterbank into the firmware as a lookup table; parity with librosa is a deployment test

### 2.1 Window sampling

- Positive windows: random shift ±200 ms so the phrase is not always centered; if the clip is longer than 1.2 s, random crop that still contains the phrase
- Near-miss windows: center the near-miss phrase like a positive
- Other speech/noise windows: random 1.2 s crops; include clips that contain "banana" or "bread" separately
- Test windows: fixed grid at 100 ms hop, no random shift

## 3. Model

- Input `[1, 120, 40]` float32 (int8 after quantization)
- Four depthwise-separable blocks: 3×3 depthwise → BN → ReLU → 1×1 pointwise → BN → ReLU → 2×2 max-pool (or stride-2 conv)
- Channels: 16 → 32 → 48 → 64
- Global average pooling → dense 64 → dense 1 → sigmoid
- Target: < 100k parameters, < 100 KB int8, well under 100 ms inference on the S3
- No embedding head, no cosine similarity — direct binary output

## 4. Training

- Loss: `BCEWithLogits`, `pos_weight` for class imbalance
- Batch composition: 1 positive : 4–8 negatives, mixing all buckets; include near-misses and other-speaker phrase clips in every batch
- Augmentation (training only):
  - Random gain −20 to +10 dB
  - Additive noise at 5–20 dB SNR (use the noise pool)
  - Speed perturbation 0.9–1.1×
  - Pitch shift ±2 semitones
  - Time shift within the 1.2 s window
  - SpecAugment: 1–2 frequency masks (≤ 8 bins), 1–2 time masks (≤ 15 frames)
- Early stop on the validation metric, not plain accuracy
- Log: data manifest hash, split, hyperparameters, per-bucket counts, metrics, model version

### 4.1 Acceptance gate

- Window-level: recall ≥ 0.95 at ≤ 1 false accept per hour on held-out sessions
- Stream-level (2-of-3 at 100 ms hop): same recall target; report false accepts/hour
- Report per-bucket false accepts, especially `near_miss`, `own_neg`, and other speakers saying the phrase
- Tune the threshold on validation, then freeze it; do not tune on test

## 5. Export & Quantization

1. Export float32 TFLite with fixed input `[1, 120, 40]`
2. Int8 post-training quantization, representative dataset of 200–500 clips stratified across all buckets
3. Re-run window and stream metrics on the quantized model
4. Reject if recall drops more than 2 points at the same false-accept rate, or if near-miss false accepts rise sharply

## 6. Deployment

1. Convert the int8 `.tflite` to a C array and embed it in flash
2. Add TFLite Micro to PlatformIO; size the tensor arena for peak inference (target < 200 KB internal SRAM)
3. Port preprocessing to C: PDM ring buffer (reuse the capture path) → 120×40 log-mel **exactly matching training** (same filterbank, dB scale, frame offsets)
4. Streaming: keep a 1.2 s ring buffer; compute one feature frame every 10 ms; run inference every 100–200 ms; require 2 of 3 consecutive windows above threshold; latch until probability drops and re-arm
5. Output detection events over the existing USB serial path (timestamp, probability) for host-side threshold tuning

## 7. On-Device Validation

- Feature parity: host vs device log-mel on identical PCM (max abs diff < 1e-3 before quantization; cosine ≥ 0.999)
- Probability parity: same input, `|p_host − p_device| < 0.02`
- End-to-end: replay held-out session audio (or live speech) and confirm recall/FA match host numbers within tolerance
- Latency: report feature time + inference time; target < 100 ms per window
- Peak SRAM and arena usage within budget

## 8. Order of Work

Capture (done) → trim/label tooling (done) → pilot session → full dataset → training → quantize → deploy → on-device validation