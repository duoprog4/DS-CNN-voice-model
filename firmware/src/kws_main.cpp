// ---------------------------------------------------------------------------
// KWS streaming main: PDM capture -> HPF -> log-mel -> int8 DSCNN -> latch.
// Hardware pins and DSP constants match firmware/src/main.cpp and dsp_config.h.
// ---------------------------------------------------------------------------

#include <Arduino.h>
#include <ESP_I2S.h>
#include "esp_heap_caps.h"
#include <cstring>
#include <cmath>

#include <ESP_TF.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/kernels/pooling.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Workaround for ESP-NN S3 assembly bug in esp_nn_avg_pool_s8 on padded
// [1, 7, 2, 64] -> [1, 4, 1, 64] (pad_h=1, out_w=1): use TFLM's exact reference
// int8 AveragePool2D kernel (~20 us on 896 bytes) while keeping ESP-NN on all
// Conv2D, DepthwiseConv2D, MaxPool2D, and FullyConnected ops.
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

// --- Hardware (identical pins to main.cpp) ---------------------------------
static constexpr int kPinClk = 42;
static constexpr int kPinData = 41;
static I2SClass g_i2s;

// --- TFLite Micro ----------------------------------------------------------
static constexpr size_t kTensorArenaSize = 116 * 1024;
alignas(16) static uint8_t g_tensor_arena[kTensorArenaSize];
static tflite::MicroInterpreter* g_interpreter = nullptr;
static TfLiteTensor* g_input = nullptr;
static TfLiteTensor* g_output = nullptr;

// --- Streaming DSP state (static, no heap fragmentation) -------------------
static kws::BiquadHpf g_hpf;
static kws::LogMelExtractor g_mel;
static kws::TriggerLatch g_latch(kws::kTriggerThreshold, kws::kTriggerMinHits,
                                kws::kTriggerWindowSize);

static float g_pcm_win[kws::kWinLength] = {0};
static int8_t g_mel_ring[kws::kNumFrames][kws::kNumMels];  // 4,800 bytes
static int g_ring_head = 0;
static int g_frames_collected = 0;
static int g_frames_since_infer = 0;
static uint32_t g_feat_us_accum = 0;
static constexpr int kInferHopFrames = 10;  // 10 * 10 ms = 100 ms inference hop

// --- Optional PSRAM buffers for the serial test mode -----------------------
static float* g_test_audio = nullptr;
static float* g_test_mel = nullptr;

// --- LED (XIAO ESP32-S3 user LED is active-low) ----------------------------
static uint32_t g_led_off_ms = 0;

// ---------------------------------------------------------------------------
// Serial test mode: 'T' + raw float32 window -> one-shot feature/infer timing.
// ---------------------------------------------------------------------------
static void handle_serial_test() {
    Serial.read();  // consume 'T'

    if (!g_test_audio || !g_test_mel) {
        Serial.println("TEST unavailable: PSRAM buffers not allocated");
        return;
    }

    Serial.println("READY");
    Serial.flush();

    const size_t want = static_cast<size_t>(kws::kWindowSamples) * sizeof(float);
    size_t got = 0;
    uint32_t last_rx = millis();
    constexpr size_t kBlockBytes = 1024;
    while (got < want && (millis() - last_rx) < 3000) {
        const size_t target = (got + kBlockBytes < want) ? (got + kBlockBytes) : want;
        while (got < target && (millis() - last_rx) < 3000) {
            const int avail = Serial.available();
            if (avail > 0) {
                const size_t chunk = static_cast<size_t>(avail) < (target - got)
                                         ? static_cast<size_t>(avail)
                                         : (target - got);
                const size_t n = Serial.readBytes(reinterpret_cast<char*>(g_test_audio) + got, chunk);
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
    if (got != want) {
        Serial.printf("TEST aborted: got %u of %u bytes\n",
                      static_cast<unsigned>(got), static_cast<unsigned>(want));
        return;
    }

    uint32_t t_feat = micros();
    g_mel.compute_window(g_test_audio, g_test_mel);
    uint32_t feat_us = micros() - t_feat;

    int32_t in_sum = 0;
    for (int f = 0; f < kws::kNumFrames; ++f) {
        for (int m = 0; m < kws::kNumMels; ++m) {
            int8_t qv = kws::LogMelExtractor::quantize_mel(
                g_test_mel[f * kws::kNumMels + m],
                g_input->params.scale,
                g_input->params.zero_point);
            g_input->data.int8[f * kws::kNumMels + m] = qv;
            in_sum += qv;
        }
    }

    uint32_t t_inf = micros();
    const TfLiteStatus st = g_interpreter->Invoke();
    uint32_t inf_us = micros() - t_inf;
    if (st != kTfLiteOk) {
        Serial.println("Invoke failed");
        return;
    }

    const float prob = kws::LogMelExtractor::dequantize_prob(
        g_output->data.int8[0], g_output->params.scale, g_output->params.zero_point);
    Serial.printf("TEST,%.6f,%lu,%lu,%ld\n", prob,
                  static_cast<unsigned long>(feat_us),
                  static_cast<unsigned long>(inf_us),
                  static_cast<long>(in_sum));
}

static void handle_serial_qtest() {
    Serial.read();  // consume 'Q'
    Serial.println("READY");
    Serial.flush();
    const size_t want = static_cast<size_t>(kws::kNumFrames * kws::kNumMels);
    size_t got = 0;
    uint32_t last_rx = millis();
    constexpr size_t kBlockBytes = 512;
    while (got < want && (millis() - last_rx) < 3000) {
        const size_t target = (got + kBlockBytes < want) ? (got + kBlockBytes) : want;
        while (got < target && (millis() - last_rx) < 3000) {
            const int avail = Serial.available();
            if (avail > 0) {
                const size_t chunk = static_cast<size_t>(avail) < (target - got)
                                         ? static_cast<size_t>(avail)
                                         : (target - got);
                const size_t n = Serial.readBytes(reinterpret_cast<char*>(g_input->data.int8) + got, chunk);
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
    if (got != want) {
        Serial.printf("QTEST aborted: got %u of %u\n", static_cast<unsigned>(got), static_cast<unsigned>(want));
        return;
    }
    uint32_t t_inf = micros();
    const TfLiteStatus st = g_interpreter->Invoke();
    uint32_t inf_us = micros() - t_inf;
    if (st != kTfLiteOk) {
        Serial.println("Invoke failed");
        return;
    }
    const float prob = kws::LogMelExtractor::dequantize_prob(
        g_output->data.int8[0], g_output->params.scale, g_output->params.zero_point);
    Serial.printf("QTEST,%.6f,%lu\n", prob, static_cast<unsigned long>(inf_us));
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

    // Tensor arena in internal SRAM.
    const tflite::Model* model = tflite::GetModel(kws::kModelData);
    if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.println("Model load failed: bad schema version");
        while (true) {
            delay(1000);
        }
    }

    static tflite::MicroMutableOpResolver<7> resolver;
    const TFLMRegistration ref_avg_pool = tflite::micro::RegisterOp(
        RefAvgPoolInit, tflite::PoolingPrepare, RefAvgPoolEval);
    if (resolver.AddReshape() != kTfLiteOk ||
        resolver.AddConv2D() != kTfLiteOk ||
        resolver.AddDepthwiseConv2D() != kTfLiteOk ||
        resolver.AddMaxPool2D() != kTfLiteOk ||
        resolver.AddAveragePool2D(ref_avg_pool) != kTfLiteOk ||
        resolver.AddFullyConnected() != kTfLiteOk ||
        resolver.AddLogistic() != kTfLiteOk) {
        Serial.println("Op resolver registration failed");
        while (true) {
            delay(1000);
        }
    }

    static tflite::MicroInterpreter static_interpreter(model, resolver,
                                                       g_tensor_arena,
                                                       kTensorArenaSize);
    g_interpreter = &static_interpreter;
    if (g_interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("AllocateTensors failed");
        while (true) {
            delay(1000);
        }
    }

    g_input = g_interpreter->input(0);
    g_output = g_interpreter->output(0);
    if (g_input->type != kTfLiteInt8 || g_output->type != kTfLiteInt8 ||
        g_input->bytes != static_cast<size_t>(kws::kNumFrames * kws::kNumMels)) {
        Serial.println("Tensor layout mismatch");
        while (true) {
            delay(1000);
        }
    }

    // Optional PSRAM buffers for serial test mode (nullptr if unavailable).
    g_test_audio = static_cast<float*>(
        heap_caps_malloc(kws::kWindowSamples * sizeof(float), MALLOC_CAP_SPIRAM));
    g_test_mel = static_cast<float*>(
        heap_caps_malloc(kws::kNumFrames * kws::kNumMels * sizeof(float),
                         MALLOC_CAP_SPIRAM));

    Serial.printf("KWS model=%s sha=%s\n", kws::kModelVersion, kws::kManifestSha256);
    Serial.printf("arena=%lu/%lu bytes\n",
                  static_cast<unsigned long>(g_interpreter->arena_used_bytes()),
                  static_cast<unsigned long>(kTensorArenaSize));
    Serial.printf("trigger thr=%.6f minhits=%d window=%d\n",
                  kws::kTriggerThreshold, kws::kTriggerMinHits, kws::kTriggerWindowSize);
    Serial.printf("in scale=%.9f zp=%d | out scale=%.9f zp=%d\n",
                  g_input->params.scale, static_cast<int>(g_input->params.zero_point),
                  g_output->params.scale, static_cast<int>(g_output->params.zero_point));
    Serial.printf("psram test buffers: audio=%p mel=%p\n", g_test_audio, g_test_mel);
    Serial.println("KWS ready");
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

    // Serial test commands take priority over streaming.
    if (Serial.available() > 0) {
        const int pk = Serial.peek();
        if (pk == 'T') { handle_serial_test(); return; }
        if (pk == 'Q') { handle_serial_qtest(); return; }
    }

    // Capture one 160-sample hop (10 ms) before shifting the 400-sample window.
    int16_t raw_hop[kws::kHopLength];
    for (int i = 0; i < kws::kHopLength; ++i) {
        int s = g_i2s.read();
        while (s == -1) {  // -1 = no sample yet; 0 is a valid sample
            delay(1);
            if (Serial.available() > 0 && Serial.peek() == 'T') {
                handle_serial_test();
                return;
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

    // One 40-mel frame -> quantized ring buffer.
    float mel_row[kws::kNumMels];
    uint32_t t0 = micros();
    g_mel.compute_frame(g_pcm_win, mel_row);
    g_feat_us_accum += (micros() - t0);

    for (int m = 0; m < kws::kNumMels; ++m) {
        g_mel_ring[g_ring_head][m] =
            kws::LogMelExtractor::quantize_mel(mel_row[m], g_input->params.scale,
                                              g_input->params.zero_point);
    }
    g_ring_head = (g_ring_head + 1) % kws::kNumFrames;
    if (g_frames_collected < kws::kNumFrames) {
        ++g_frames_collected;
    }
    ++g_frames_since_infer;

    // Inference every 10 frames (100 ms) once the ring is full.
    if (g_frames_collected < kws::kNumFrames || g_frames_since_infer < kInferHopFrames) {
        return;
    }
    g_frames_since_infer = 0;

    for (int f = 0; f < kws::kNumFrames; ++f) {
        const int src = (g_ring_head + f) % kws::kNumFrames;
        std::memcpy(g_input->data.int8 + f * kws::kNumMels, g_mel_ring[src],
                    kws::kNumMels);
    }

    uint32_t t_inf = micros();
    const TfLiteStatus st = g_interpreter->Invoke();
    uint32_t inf_us = micros() - t_inf;
    if (st != kTfLiteOk) {
        Serial.println("Invoke failed");
        g_feat_us_accum = 0;
        return;
    }

    const float prob = kws::LogMelExtractor::dequantize_prob(
        g_output->data.int8[0], g_output->params.scale, g_output->params.zero_point);
    const bool triggered = g_latch.update(prob);

    Serial.printf("KWS,%lu,%.4f,%d,%lu,%lu\n",
                  static_cast<unsigned long>(millis()), prob, triggered ? 1 : 0,
                  static_cast<unsigned long>(g_feat_us_accum),
                  static_cast<unsigned long>(inf_us));
    g_feat_us_accum = 0;

    if (triggered) {
        Serial.printf("DETECTED: banana bread (ms=%lu, prob=%.4f)\n",
                      static_cast<unsigned long>(millis()), prob);
#ifdef LED_BUILTIN
        digitalWrite(LED_BUILTIN, LOW);  // active-low: LOW = on
        g_led_off_ms = millis() + 300;
#endif
    }
}
