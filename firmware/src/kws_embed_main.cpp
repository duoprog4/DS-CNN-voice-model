// ---------------------------------------------------------------------------
// 2-Stage wake word + speaker embedding pipeline.
//   Stage 1: int8 DSCNN "banana bread" KWS (always-on, 100 ms hop, SRAM arena).
//   Stage 2: int8 SpeakerEmbedder 64-D (runs ONLY on Stage-1 trigger or 'V'/'E').
// Verification: cosine similarity vs enrolled owner voiceprint (NVS or default).
// Hardware pins and DSP constants match firmware/src/main.cpp and dsp_config.h.
// ---------------------------------------------------------------------------

#include <Arduino.h>
#include <ESP_I2S.h>
#include "esp_heap_caps.h"
#include <cstring>
#include <cmath>
#include <cstdlib>

#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/kernels/pooling.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Workaround for ESP-NN S3 assembly bug in esp_nn_avg_pool_s8 on padded
// [1, 7, 2, 64] -> [1, 4, 1, 64] (pad_h=1, out_w=1): use TFLM's exact reference
// int8 AveragePool2D kernel while keeping ESP-NN on all Conv2D, DepthwiseConv2D,
// MaxPool2D, and FullyConnected ops. (Carried forward verbatim from kws_main.cpp.)
static void* RefAvgPoolInit(TfLiteContext* ctx, const char*, size_t) {
    return ctx->AllocatePersistentBuffer(ctx, sizeof(tflite::OpDataPooling));
}
static TfLiteStatus RefAvgPoolEval(TfLiteContext* ctx, TfLiteNode* node) {
    auto* params = reinterpret_cast<TfLitePoolParams*>(node->builtin_data);
    const auto* data = static_cast<const tflite::OpDataPooling*>(node->user_data);
    const TfLiteEvalTensor* input =
        tflite::micro::GetEvalInput(ctx, node, tflite::kPoolingInputTensor);
    TfLiteEvalTensor* output =
        tflite::micro::GetEvalOutput(ctx, node, tflite::kPoolingOutputTensor);
    tflite::AveragePoolingEvalQuantized<int8_t>(ctx, node, params, data, input, output);
    return kTfLiteOk;
}

#include "dsp_config.h"
#include "kws_dsp.h"
#include "model_data.h"
#include "embedder_data.h"
#include "owner_voiceprint.h"
#include "voiceprint_store.h"

// --- Hardware (identical pins to main.cpp) ---------------------------------
static constexpr int kPinClk = 42;
static constexpr int kPinData = 41;
static I2SClass g_i2s;

// --- Stage 1: KWS (internal SRAM arena) ------------------------------------
static constexpr size_t kKwsArenaSize = 116 * 1024;
alignas(16) static uint8_t g_kws_arena[kKwsArenaSize];
static tflite::MicroInterpreter* g_kws_interp = nullptr;
static TfLiteTensor* g_kws_in = nullptr;
static TfLiteTensor* g_kws_out = nullptr;

// --- Stage 2: SpeakerEmbedder (PSRAM arena, 0 bytes internal SRAM) ---------
static constexpr size_t kEmbArenaSize = 184 * 1024;
static uint8_t* g_emb_arena = nullptr;  // heap_caps_aligned_alloc in setup()
static tflite::MicroInterpreter* g_emb_interp = nullptr;
static TfLiteTensor* g_emb_in = nullptr;
static TfLiteTensor* g_emb_out = nullptr;

// --- Streaming DSP state (static, no heap fragmentation) -------------------
static kws::BiquadHpf g_hpf;
static kws::LogMelExtractor g_mel;
static kws::TriggerLatch g_latch(kws::kTriggerThreshold, kws::kTriggerMinHits,
                                kws::kTriggerWindowSize);

static float g_pcm_win[kws::kWinLength] = {0};
// Shared float mel ring (120 * 40 * 4 = 19,200 bytes BSS). Storing unquantized
// floats avoids any double-quantization error if Stage 1 and Stage 2 ever have
// different input scales.
static float g_mel_ring[kws::kNumFrames][kws::kNumMels];
static int g_ring_head = 0;
static int g_frames_collected = 0;
static int g_frames_since_infer = 0;
static uint32_t g_feat_us_accum = 0;
static constexpr int kInferHopFrames = 10;  // 10 * 10 ms = 100 ms inference hop

// --- Voiceprint (loaded in setup) ------------------------------------------
static kws::VoiceprintRecord g_voiceprint;
static bool g_voiceprint_from_nvs = false;

// --- Optional PSRAM buffers for serial test/enroll mode --------------------
static float* g_test_audio = nullptr;  // 19200 float32 = 76,800 bytes
static float* g_test_mel = nullptr;    // 120 * 40 float32 = 19,200 bytes

// --- Enrollment accumulation (BSS, tiny) -----------------------------------
static float g_sum_emb[kws::kEmbDim] = {0};
static float g_clip_emb[kws::kEmbDim] = {0};

// --- LED (XIAO ESP32-S3 user LED is active-low) ----------------------------
static uint32_t g_led_off_ms = 0;

// ---------------------------------------------------------------------------
// Quantize the shared float mel ring into a tensor's int8 input buffer.
// ---------------------------------------------------------------------------
static void quantize_ring_to_input(TfLiteTensor* tensor) {
    const float scale = tensor->params.scale;
    const int32_t zp = tensor->params.zero_point;
    for (int f = 0; f < kws::kNumFrames; ++f) {
        const int src = (g_ring_head + f) % kws::kNumFrames;
        for (int m = 0; m < kws::kNumMels; ++m) {
            tensor->data.int8[f * kws::kNumMels + m] =
                kws::LogMelExtractor::quantize_mel(g_mel_ring[src][m], scale, zp);
        }
    }
}

// ---------------------------------------------------------------------------
// Dequantize the embedder int8 output (64 values) into a float32 buffer and
// L2-normalize it. Returns the Invoke() status.
// ---------------------------------------------------------------------------
static TfLiteStatus dequantize_embedding(float* out_emb, int emb_dim) {
    const float scale = g_emb_out->params.scale;
    const int32_t zp = g_emb_out->params.zero_point;
    for (int i = 0; i < emb_dim; ++i) {
        out_emb[i] = (static_cast<float>(g_emb_out->data.int8[i]) - zp) * scale;
    }
    kws::l2_normalize(out_emb, emb_dim);
    return kTfLiteOk;
}

// ---------------------------------------------------------------------------
// Stage 2 from the shared mel ring: quantize -> Invoke -> dequantize -> L2-norm.
// ---------------------------------------------------------------------------
static void run_embedder_from_ring(float* out_emb64, uint32_t* out_inf_us) {
    quantize_ring_to_input(g_emb_in);
    uint32_t t_inf = micros();
    const TfLiteStatus st = g_emb_interp->Invoke();
    *out_inf_us = micros() - t_inf;
    if (st != kTfLiteOk) {
        return;
    }
    dequantize_embedding(out_emb64, kws::kEmbDim);
}

// ---------------------------------------------------------------------------
// Generic block receiver: reads `want` bytes into `dst` in 1024-byte chunks,
// sending a 'K' ACK after each full block (same protocol as kws_main.cpp).
// Returns the number of bytes actually received.
// ---------------------------------------------------------------------------
static size_t recv_block(float* dst, size_t want, uint32_t timeout_ms) {
    size_t got = 0;
    uint32_t last_rx = millis();
    constexpr size_t kBlockBytes = 1024;
    while (got < want && (millis() - last_rx) < timeout_ms) {
        const size_t target = (got + kBlockBytes < want) ? (got + kBlockBytes) : want;
        while (got < target && (millis() - last_rx) < timeout_ms) {
            const int avail = Serial.available();
            if (avail > 0) {
                const size_t chunk = static_cast<size_t>(avail) < (target - got)
                                         ? static_cast<size_t>(avail)
                                         : (target - got);
                const size_t n = Serial.readBytes(reinterpret_cast<char*>(dst) + got, chunk);
                got += n;
                if (n > 0) last_rx = millis();
            } else {
                delayMicroseconds(100);
            }
        }
        if (got == target) {
            Serial.write('K');
            Serial.flush();
        }
    }
    return got;
}

// ---------------------------------------------------------------------------
// 'V' — Stage-2 Embedder serial parity test.
// ---------------------------------------------------------------------------
static void handle_serial_vtest() {
    Serial.read();  // consume 'V'

    if (!g_test_audio || !g_test_mel) {
        Serial.println("VTEST unavailable: PSRAM buffers not allocated");
        return;
    }

    Serial.println("READY");
    Serial.flush();

    const size_t want = static_cast<size_t>(kws::kWindowSamples) * sizeof(float);
    const size_t got = recv_block(g_test_audio, want, 3000);
    if (got != want) {
        Serial.printf("VTEST aborted: got %u of %u bytes\n",
                      static_cast<unsigned>(got), static_cast<unsigned>(want));
        return;
    }

    uint32_t t_feat = micros();
    g_mel.compute_window(g_test_audio, g_test_mel);
    uint32_t feat_us = micros() - t_feat;

    // Quantize the float mel window into the embedder int8 input.
    const float scale = g_emb_in->params.scale;
    const int32_t zp = g_emb_in->params.zero_point;
    for (int f = 0; f < kws::kNumFrames; ++f) {
        for (int m = 0; m < kws::kNumMels; ++m) {
            g_emb_in->data.int8[f * kws::kNumMels + m] =
                kws::LogMelExtractor::quantize_mel(
                    g_test_mel[f * kws::kNumMels + m], scale, zp);
        }
    }

    uint32_t t_inf = micros();
    const TfLiteStatus st = g_emb_interp->Invoke();
    uint32_t inf_us = micros() - t_inf;
    if (st != kTfLiteOk) {
        Serial.println("Invoke failed");
        return;
    }

    float emb[kws::kEmbDim];
    dequantize_embedding(emb, kws::kEmbDim);
    const float cos = kws::cosine_dot(emb, g_voiceprint.centroid, g_voiceprint.emb_dim);

    Serial.printf("VTEST,%.6f,%lu,%lu", cos,
                  static_cast<unsigned long>(feat_us),
                  static_cast<unsigned long>(inf_us));
    for (int i = 0; i < kws::kEmbDim; ++i) {
        Serial.printf(",%.5f", emb[i]);
    }
    Serial.println();
}

// ---------------------------------------------------------------------------
// 'W' — Full 2-stage serial verification (KWS + Embedder parity test).
// Protocol: READY -> host sends 76,800 float32 samples -> device runs Stage 1
// and Stage 2 -> prints WTEST,<kws_prob>,<cos_sim>,<feat_us>,<kws_inf_us>,<emb_inf_us>.
// ---------------------------------------------------------------------------
static void handle_serial_wtest() {
    Serial.read();  // consume 'W'

    if (!g_test_audio || !g_test_mel) {
        Serial.println("WTEST unavailable: PSRAM buffers not allocated");
        return;
    }

    Serial.println("READY");
    Serial.flush();

    const size_t want = static_cast<size_t>(kws::kWindowSamples) * sizeof(float);
    const size_t got = recv_block(g_test_audio, want, 3000);
    if (got != want) {
        Serial.printf("WTEST aborted: got %u of %u bytes\n",
                      static_cast<unsigned>(got), static_cast<unsigned>(want));
        return;
    }

    uint32_t t_feat = micros();
    g_mel.compute_window(g_test_audio, g_test_mel);
    uint32_t feat_us = micros() - t_feat;

    // --- Stage 1: KWS inference -------------------------------------------
    const float kws_scale = g_kws_in->params.scale;
    const int32_t kws_zp = g_kws_in->params.zero_point;
    for (int f = 0; f < kws::kNumFrames; ++f) {
        for (int m = 0; m < kws::kNumMels; ++m) {
            g_kws_in->data.int8[f * kws::kNumMels + m] =
                kws::LogMelExtractor::quantize_mel(
                    g_test_mel[f * kws::kNumMels + m], kws_scale, kws_zp);
        }
    }

    uint32_t t_kws = micros();
    const TfLiteStatus kws_st = g_kws_interp->Invoke();
    uint32_t kws_inf_us = micros() - t_kws;
    if (kws_st != kTfLiteOk) {
        Serial.println("WTEST aborted: KWS Invoke failed");
        return;
    }
    const float kws_prob = kws::LogMelExtractor::dequantize_prob(
        g_kws_out->data.int8[0], g_kws_out->params.scale, g_kws_out->params.zero_point);

    // --- Stage 2: SpeakerEmbedder inference -------------------------------
    const float emb_scale = g_emb_in->params.scale;
    const int32_t emb_zp = g_emb_in->params.zero_point;
    for (int f = 0; f < kws::kNumFrames; ++f) {
        for (int m = 0; m < kws::kNumMels; ++m) {
            g_emb_in->data.int8[f * kws::kNumMels + m] =
                kws::LogMelExtractor::quantize_mel(
                    g_test_mel[f * kws::kNumMels + m], emb_scale, emb_zp);
        }
    }

    uint32_t t_emb = micros();
    const TfLiteStatus emb_st = g_emb_interp->Invoke();
    uint32_t emb_inf_us = micros() - t_emb;
    if (emb_st != kTfLiteOk) {
        Serial.println("WTEST aborted: Embedder Invoke failed");
        return;
    }
    dequantize_embedding(g_clip_emb, kws::kEmbDim);
    const float cos_sim = kws::cosine_dot(g_clip_emb, g_voiceprint.centroid, g_voiceprint.emb_dim);

    Serial.printf("WTEST,%.6f,%.6f,%lu,%lu,%lu\n",
                  kws_prob, cos_sim,
                  static_cast<unsigned long>(feat_us),
                  static_cast<unsigned long>(kws_inf_us),
                  static_cast<unsigned long>(emb_inf_us));
}

// ---------------------------------------------------------------------------
// 'E' — Enroll a new owner voiceprint from serial float32 clips.
// Protocol: READY -> host sends uint8 n_clips (1..10) -> for each clip the
// device sends "CLIP" and receives 76,800 bytes (1024-byte 'K' ACKs) -> embed
// & accumulate -> average & L2-normalize -> NVS save -> ENROLLED,<n_clips>.
// ---------------------------------------------------------------------------
static void handle_serial_enroll() {
    Serial.read();  // consume 'E'

    if (!g_test_audio || !g_test_mel) {
        Serial.println("ENROLL unavailable: PSRAM buffers not allocated");
        return;
    }

    Serial.println("READY");
    Serial.flush();

    // Read the clip count (1 byte).
    uint32_t last_rx = millis();
    while (Serial.available() < 1 && (millis() - last_rx) < 3000) {
        delayMicroseconds(100);
    }
    if (Serial.available() < 1) {
        Serial.println("ENROLL aborted: no clip count");
        return;
    }
    uint8_t n_clips = static_cast<uint8_t>(Serial.read());
    if (n_clips < 1 || n_clips > 10) {
        Serial.printf("ENROLL aborted: bad clip count %u (need 1..10)\n",
                      static_cast<unsigned>(n_clips));
        return;
    }

    std::memset(g_sum_emb, 0, sizeof(g_sum_emb));
    const size_t clip_bytes = static_cast<size_t>(kws::kWindowSamples) * sizeof(float);

    for (uint8_t c = 0; c < n_clips; ++c) {
        Serial.println("CLIP");
        Serial.flush();
        const size_t got = recv_block(g_test_audio, clip_bytes, 5000);
        if (got != clip_bytes) {
            Serial.printf("ENROLL aborted: clip %u got %u of %u bytes\n",
                          static_cast<unsigned>(c + 1),
                          static_cast<unsigned>(got),
                          static_cast<unsigned>(clip_bytes));
            return;
        }
        g_mel.compute_window(g_test_audio, g_test_mel);

        const float scale = g_emb_in->params.scale;
        const int32_t zp = g_emb_in->params.zero_point;
        for (int f = 0; f < kws::kNumFrames; ++f) {
            for (int m = 0; m < kws::kNumMels; ++m) {
                g_emb_in->data.int8[f * kws::kNumMels + m] =
                    kws::LogMelExtractor::quantize_mel(
                        g_test_mel[f * kws::kNumMels + m], scale, zp);
            }
        }
        const TfLiteStatus st = g_emb_interp->Invoke();
        if (st != kTfLiteOk) {
            Serial.println("ENROLL aborted: embedder Invoke failed");
            return;
        }
        dequantize_embedding(g_clip_emb, kws::kEmbDim);
        for (int i = 0; i < kws::kEmbDim; ++i) {
            g_sum_emb[i] += g_clip_emb[i];
        }
    }

    // Average and L2-normalize into the centroid.
    const float inv = 1.0f / static_cast<float>(n_clips);
    for (int i = 0; i < kws::kEmbDim; ++i) {
        g_voiceprint.centroid[i] = g_sum_emb[i] * inv;
    }
    kws::l2_normalize(g_voiceprint.centroid, kws::kEmbDim);
    g_voiceprint.num_clips = n_clips;
    g_voiceprint_from_nvs = true;

    if (!kws::voiceprint_nvs_save(g_voiceprint)) {
        Serial.println("ENROLL: NVS save failed (centroid kept in RAM only)");
    }
    Serial.printf("ENROLLED,%u\n", static_cast<unsigned>(n_clips));
}

// ---------------------------------------------------------------------------
// 'M' — Live mic enrollment directly in the serial monitor (5 clips -> NVS).
// ---------------------------------------------------------------------------
static void handle_serial_mic_enroll() {
    Serial.read();  // consume 'M' / 'm'
    while (Serial.available() > 0 && (Serial.peek() == '\r' || Serial.peek() == '\n')) {
        Serial.read();
    }

    if (!g_test_audio || !g_test_mel) {
        Serial.println("MIC ENROLL unavailable: PSRAM buffers not allocated");
        return;
    }

    constexpr int kLiveClips = 5;
    std::memset(g_sum_emb, 0, sizeof(g_sum_emb));
    Serial.println("=== LIVE MIC ENROLLMENT (5 clips) ===");
    Serial.println("Say \"banana bread\" when prompted (press 'X' to cancel).");

    int c = 0;
    while (c < kLiveClips) {
        if (Serial.available() > 0) {
            const int ch = Serial.read();
            if (ch == 'X' || ch == 'x') {
#ifdef LED_BUILTIN
                digitalWrite(LED_BUILTIN, HIGH);
#endif
                Serial.println("MIC ENROLL cancelled");
                return;
            }
        }

        Serial.printf("Clip %d/%d: get ready...\n", c + 1, kLiveClips);
        Serial.flush();

        // Drain stale I2S audio for 700 ms while keeping HPF warm.
        const uint32_t warm_end = millis() + 700;
        while (millis() < warm_end) {
            const int s = g_i2s.read();
            if (s != -1) {
                (void)g_hpf.process_float(static_cast<int16_t>(s));
            } else {
                delay(1);
            }
        }

        Serial.printf("Clip %d/%d: SPEAK NOW (1.2s)...\n", c + 1, kLiveClips);
        Serial.flush();
#ifdef LED_BUILTIN
        digitalWrite(LED_BUILTIN, LOW);  // LED on while recording
#endif

        double sq_sum = 0.0;
        for (int i = 0; i < kws::kWindowSamples; ++i) {
            int s = g_i2s.read();
            while (s == -1) {
                delay(1);
                s = g_i2s.read();
            }
            const float v = g_hpf.process_float(static_cast<int16_t>(s));
            g_test_audio[i] = v;
            sq_sum += static_cast<double>(v) * v;
        }
#ifdef LED_BUILTIN
        digitalWrite(LED_BUILTIN, HIGH);  // LED off
#endif

        const float rms = static_cast<float>(std::sqrt(sq_sum / kws::kWindowSamples));
        if (rms < 0.005f) {
            Serial.printf("Clip %d/%d too quiet (rms=%.4f), retrying...\n",
                          c + 1, kLiveClips, rms);
            continue;
        }

        g_mel.compute_window(g_test_audio, g_test_mel);
        const float scale = g_emb_in->params.scale;
        const int32_t zp = g_emb_in->params.zero_point;
        for (int f = 0; f < kws::kNumFrames; ++f) {
            for (int m = 0; m < kws::kNumMels; ++m) {
                g_emb_in->data.int8[f * kws::kNumMels + m] =
                    kws::LogMelExtractor::quantize_mel(
                        g_test_mel[f * kws::kNumMels + m], scale, zp);
            }
        }

        const uint32_t t0 = micros();
        const TfLiteStatus st = g_emb_interp->Invoke();
        const uint32_t emb_us = micros() - t0;
        if (st != kTfLiteOk) {
            Serial.println("MIC ENROLL aborted: embedder Invoke failed");
            return;
        }

        dequantize_embedding(g_clip_emb, kws::kEmbDim);
        for (int i = 0; i < kws::kEmbDim; ++i) {
            g_sum_emb[i] += g_clip_emb[i];
        }
        ++c;
        Serial.printf("Clip %d/%d captured (rms=%.4f, emb=%lu ms)\n",
                      c, kLiveClips, rms, static_cast<unsigned long>(emb_us / 1000));
    }

    const float inv = 1.0f / static_cast<float>(kLiveClips);
    for (int i = 0; i < kws::kEmbDim; ++i) {
        g_voiceprint.centroid[i] = g_sum_emb[i] * inv;
    }
    kws::l2_normalize(g_voiceprint.centroid, kws::kEmbDim);
    g_voiceprint.num_clips = kLiveClips;
    g_voiceprint_from_nvs = true;

    if (kws::voiceprint_nvs_save(g_voiceprint)) {
        Serial.printf("=== ENROLLED %d LIVE CLIPS -> SAVED TO NVS (thr=%.4f) ===\n",
                      kLiveClips, g_voiceprint.threshold);
    } else {
        Serial.println("MIC ENROLL: NVS save failed (centroid kept in RAM only)");
    }

    g_latch.reset();
    g_frames_collected = 0;
    g_frames_since_infer = 0;
}

// ---------------------------------------------------------------------------
// 'R' — Reset the voiceprint to the baked default.
// ---------------------------------------------------------------------------
static void handle_serial_reset() {
    Serial.read();  // consume 'R'
    kws::voiceprint_nvs_clear();
    kws::voiceprint_load_default(&g_voiceprint);
    g_voiceprint_from_nvs = false;
    Serial.println("VOICEPRINT RESET");
}

// ---------------------------------------------------------------------------
// 'K' — Query or live-tune Stage-1 KWS trigger threshold (RAM only, e.g. K0.50).
// ---------------------------------------------------------------------------
static void handle_serial_kws_threshold() {
    Serial.read();  // consume 'K' / 'k'
    char buf[24];
    size_t len = 0;
    const uint32_t t_start = millis();
    while (len + 1 < sizeof(buf) && (millis() - t_start) < 150) {
        if (Serial.available() > 0) {
            const int ch = Serial.read();
            if (ch == '\n' || ch == '\r') {
                break;
            }
            buf[len++] = static_cast<char>(ch);
        } else {
            delay(2);
        }
    }
    buf[len] = '\0';

    char* p = buf;
    while (*p == ' ' || *p == '\t' || *p == '=') {
        ++p;
    }
    if (*p == '\0') {
        Serial.printf("KWS_THR=%.4f\n", g_latch.threshold());
        return;
    }

    char* endptr = nullptr;
    const float val = std::strtof(p, &endptr);
    if (endptr == p || !std::isfinite(val) || val < 0.05f || val > 0.99f) {
        Serial.printf("KWS_THR invalid (use 0.05..0.99, current=%.4f)\n",
                      g_latch.threshold());
        return;
    }

    g_latch.set_threshold(val);
    Serial.printf("KWS_THR=%.4f\n", g_latch.threshold());
}

// ---------------------------------------------------------------------------
void setup() {
    Serial.setRxBufferSize(4096);
    Serial.begin(115200);
    while (!Serial && millis() < 3000) {
        delay(10);
    }

    g_i2s.setPinsPdmRx(kPinClk, kPinData);
    if (!g_i2s.begin(I2S_MODE_PDM_RX, kws::kSampleRate, I2S_DATA_BIT_WIDTH_16BIT,
                     I2S_SLOT_MODE_MONO)) {
        Serial.println("I2S PDM RX init failed");
        while (true) {
            delay(1000);
        }
    }

#ifdef LED_BUILTIN
    pinMode(LED_BUILTIN, OUTPUT);
    digitalWrite(LED_BUILTIN, HIGH);  // active-low: HIGH = off
#endif

    // --- Stage 1: KWS interpreter (internal SRAM arena) --------------------
    const tflite::Model* kws_model = tflite::GetModel(kws::kModelData);
    if (kws_model == nullptr || kws_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("KWS model load failed: bad schema version");
        while (true) {
            delay(1000);
        }
    }
    static tflite::MicroMutableOpResolver<7> kws_resolver;
    const TFLMRegistration ref_avg_pool = tflite::micro::RegisterOp(
        RefAvgPoolInit, tflite::PoolingPrepare, RefAvgPoolEval);
    if (kws_resolver.AddReshape() != kTfLiteOk ||
        kws_resolver.AddConv2D() != kTfLiteOk ||
        kws_resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        kws_resolver.AddMaxPool2D() != kTfLiteOk ||
        kws_resolver.AddAveragePool2D(ref_avg_pool) != kTfLiteOk ||
        kws_resolver.AddFullyConnected() != kTfLiteOk ||
        kws_resolver.AddLogistic() != kTfLiteOk) {
        Serial.println("KWS op resolver registration failed");
        while (true) {
            delay(1000);
        }
    }
    static tflite::MicroInterpreter kws_static_interpreter(kws_model, kws_resolver,
                                                            g_kws_arena, kKwsArenaSize);
    g_kws_interp = &kws_static_interpreter;
    if (g_kws_interp->AllocateTensors() != kTfLiteOk) {
        Serial.println("KWS AllocateTensors failed");
        while (true) {
            delay(1000);
        }
    }
    g_kws_in = g_kws_interp->input(0);
    g_kws_out = g_kws_interp->output(0);
    if (g_kws_in->type != kTfLiteInt8 || g_kws_out->type != kTfLiteInt8 ||
        g_kws_in->bytes != static_cast<size_t>(kws::kNumFrames * kws::kNumMels)) {
        Serial.println("KWS tensor layout mismatch");
        while (true) {
            delay(1000);
        }
    }

    // --- Stage 2: SpeakerEmbedder interpreter (PSRAM arena) ---------------
    g_emb_arena = static_cast<uint8_t*>(
        heap_caps_aligned_alloc(16, kEmbArenaSize, MALLOC_CAP_SPIRAM));
    if (g_emb_arena == nullptr) {
        Serial.println("Embedder PSRAM arena alloc failed (need PSRAM)");
        while (true) {
            delay(1000);
        }
    }
    const tflite::Model* emb_model = tflite::GetModel(kws::kEmbedderModelData);
    if (emb_model == nullptr || emb_model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Embedder model load failed: bad schema version");
        while (true) {
            delay(1000);
        }
    }
    static tflite::MicroMutableOpResolver<7> emb_resolver;
    if (emb_resolver.AddReshape() != kTfLiteOk ||
        emb_resolver.AddConv2D() != kTfLiteOk ||
        emb_resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        emb_resolver.AddMaxPool2D() != kTfLiteOk ||
        emb_resolver.AddAveragePool2D(ref_avg_pool) != kTfLiteOk ||
        emb_resolver.AddConcatenation() != kTfLiteOk ||
        emb_resolver.AddFullyConnected() != kTfLiteOk) {
        Serial.println("Embedder op resolver registration failed");
        while (true) {
            delay(1000);
        }
    }
    static tflite::MicroInterpreter emb_static_interpreter(emb_model, emb_resolver,
                                                           g_emb_arena, kEmbArenaSize);
    g_emb_interp = &emb_static_interpreter;
    if (g_emb_interp->AllocateTensors() != kTfLiteOk) {
        Serial.println("Embedder AllocateTensors failed");
        while (true) {
            delay(1000);
        }
    }
    g_emb_in = g_emb_interp->input(0);
    g_emb_out = g_emb_interp->output(0);
    if (g_emb_in->type != kTfLiteInt8 || g_emb_out->type != kTfLiteInt8 ||
        g_emb_in->bytes != static_cast<size_t>(kws::kNumFrames * kws::kNumMels) ||
        g_emb_out->bytes != static_cast<size_t>(kws::kEmbDim)) {
        Serial.println("Embedder tensor layout mismatch");
        while (true) {
            delay(1000);
        }
    }

    // --- Voiceprint: NVS first, baked default as fallback ------------------
    g_voiceprint_from_nvs = kws::voiceprint_nvs_load(&g_voiceprint);
    if (!g_voiceprint_from_nvs) {
        kws::voiceprint_load_default(&g_voiceprint);
    }

    // --- Optional PSRAM buffers for serial test/enroll mode ---------------
    g_test_audio = static_cast<float*>(
        heap_caps_malloc(kws::kWindowSamples * sizeof(float), MALLOC_CAP_SPIRAM));
    g_test_mel = static_cast<float*>(
        heap_caps_malloc(kws::kNumFrames * kws::kNumMels * sizeof(float),
                         MALLOC_CAP_SPIRAM));

    // --- Startup banner ----------------------------------------------------
    Serial.printf("KWS model=%s sha=%s\n", kws::kModelVersion, kws::kManifestSha256);
    Serial.printf("EMBED model=%s\n", kws::kEmbedderVersion);
    Serial.printf("kws arena=%lu/%lu bytes | emb arena=%lu/%lu bytes\n",
                  static_cast<unsigned long>(g_kws_interp->arena_used_bytes()),
                  static_cast<unsigned long>(kKwsArenaSize),
                  static_cast<unsigned long>(g_emb_interp->arena_used_bytes()),
                  static_cast<unsigned long>(kEmbArenaSize));
    Serial.printf("voiceprint source=%s num_clips=%u threshold=%.4f\n",
                  g_voiceprint_from_nvs ? "NVS" : "default",
                  static_cast<unsigned>(g_voiceprint.num_clips),
                  g_voiceprint.threshold);
    Serial.printf("kws threshold=%.4f (min_hits=%d/%d)\n",
                  g_latch.threshold(), kws::kTriggerMinHits, kws::kTriggerWindowSize);
    Serial.printf("in scale=%.9f zp=%d | out scale=%.9f zp=%d\n",
                  g_kws_in->params.scale, static_cast<int>(g_kws_in->params.zero_point),
                  g_kws_out->params.scale, static_cast<int>(g_kws_out->params.zero_point));
    Serial.printf("emb in scale=%.9f zp=%d | emb out scale=%.9f zp=%d\n",
                  g_emb_in->params.scale, static_cast<int>(g_emb_in->params.zero_point),
                  g_emb_out->params.scale, static_cast<int>(g_emb_out->params.zero_point));
    Serial.printf("psram test buffers: audio=%p mel=%p\n", g_test_audio, g_test_mel);
    Serial.println("Commands: M=live mic enroll (5 clips -> NVS), R=reset NVS, K<thr>=set KWS thr");
    Serial.println("KWS+EMBED ready");
}

// ---------------------------------------------------------------------------
void loop() {
    // Non-blocking LED off timer.
#ifdef LED_BUILTIN
    if (g_led_off_ms != 0 && millis() >= g_led_off_ms) {
        digitalWrite(LED_BUILTIN, HIGH);
        g_led_off_ms = 0;
    }
#endif

    // Serial commands take priority over streaming.
    while (Serial.available() > 0) {
        const int pk = Serial.peek();
        if (pk == 'V') { handle_serial_vtest(); return; }
        if (pk == 'W') { handle_serial_wtest(); return; }
        if (pk == 'E') { handle_serial_enroll(); return; }
        if (pk == 'M' || pk == 'm') { handle_serial_mic_enroll(); return; }
        if (pk == 'R' || pk == 'r') { handle_serial_reset(); return; }
        if (pk == 'K' || pk == 'k') { handle_serial_kws_threshold(); return; }
        Serial.read();  // discard stray whitespace/newlines
    }

    // Capture one 160-sample hop (10 ms) before shifting the 400-sample window.
    int16_t raw_hop[kws::kHopLength];
    for (int i = 0; i < kws::kHopLength; ++i) {
        int s = g_i2s.read();
        while (s == -1) {  // -1 = no sample yet; 0 is a valid sample
            delay(1);
            if (Serial.available() > 0) {
                const int pk = Serial.peek();
                if (pk == 'V') { handle_serial_vtest(); return; }
                if (pk == 'W') { handle_serial_wtest(); return; }
                if (pk == 'E') { handle_serial_enroll(); return; }
                if (pk == 'M' || pk == 'm') { handle_serial_mic_enroll(); return; }
                if (pk == 'R' || pk == 'r') { handle_serial_reset(); return; }
                if (pk == 'K' || pk == 'k') { handle_serial_kws_threshold(); return; }
                Serial.read();
            }
            s = g_i2s.read();
        }
        raw_hop[i] = static_cast<int16_t>(s);
    }
    std::memmove(g_pcm_win, g_pcm_win + kws::kHopLength,
                 (kws::kWinLength - kws::kHopLength) * sizeof(float));
    for (int i = 0; i < kws::kHopLength; ++i) {
        g_pcm_win[kws::kWinLength - kws::kHopLength + i] =
            g_hpf.process_float(raw_hop[i]);
    }

    // One 40-mel frame -> shared float ring (unquantized).
    float mel_row[kws::kNumMels];
    uint32_t t0 = micros();
    g_mel.compute_frame(g_pcm_win, mel_row);
    g_feat_us_accum += (micros() - t0);
    for (int m = 0; m < kws::kNumMels; ++m) {
        g_mel_ring[g_ring_head][m] = mel_row[m];
    }
    g_ring_head = (g_ring_head + 1) % kws::kNumFrames;
    if (g_frames_collected < kws::kNumFrames) {
        ++g_frames_collected;
    }
    ++g_frames_since_infer;

    // Stage 1 inference every 10 frames (100 ms) once the ring is full.
    if (g_frames_collected < kws::kNumFrames || g_frames_since_infer < kInferHopFrames) {
        return;
    }
    g_frames_since_infer = 0;

    quantize_ring_to_input(g_kws_in);
    uint32_t t_inf = micros();
    const TfLiteStatus st = g_kws_interp->Invoke();
    uint32_t inf_us = micros() - t_inf;
    if (st != kTfLiteOk) {
        Serial.println("Invoke failed");
        g_feat_us_accum = 0;
        return;
    }

    const float prob = kws::LogMelExtractor::dequantize_prob(
        g_kws_out->data.int8[0], g_kws_out->params.scale, g_kws_out->params.zero_point);
    const bool triggered = g_latch.update(prob);

    Serial.printf("KWS,%lu,%.4f,%d,%lu,%lu\n",
                  static_cast<unsigned long>(millis()), prob, triggered ? 1 : 0,
                  static_cast<unsigned long>(g_feat_us_accum),
                  static_cast<unsigned long>(inf_us));
    g_feat_us_accum = 0;

    // Stage 2: speaker verification only on a Stage-1 trigger.
    if (triggered) {
        float emb[kws::kEmbDim];
        uint32_t emb_inf_us = 0;
        run_embedder_from_ring(emb, &emb_inf_us);
        const float cos_sim =
            kws::cosine_dot(emb, g_voiceprint.centroid, g_voiceprint.emb_dim);
        const bool verified = (cos_sim >= g_voiceprint.threshold);

        Serial.printf("VERIFY,%lu,%.4f,%.4f,%d,%lu\n",
                      static_cast<unsigned long>(millis()), prob, cos_sim,
                      verified ? 1 : 0,
                      static_cast<unsigned long>(emb_inf_us));

        if (verified) {
            Serial.printf("VERIFIED: banana bread (owner, cos=%.4f)\n", cos_sim);
#ifdef LED_BUILTIN
            digitalWrite(LED_BUILTIN, LOW);  // active-low: LOW = on
            g_led_off_ms = millis() + 300;
#endif
        } else {
            Serial.printf("REJECTED: impostor (cos=%.4f < thr=%.4f)\n",
                          cos_sim, g_voiceprint.threshold);
            // LED stays OFF on rejection.
        }
    }
}