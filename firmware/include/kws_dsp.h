#pragma once

#include <cstdint>

namespace kws {

// ---------------------------------------------------------------------------
// BiquadHpf: causal 2nd-order Butterworth 120 Hz HPF + fixed kPdmGain.
// Exact match to tools/segment_utterances.py::condition_stream.
// ---------------------------------------------------------------------------
class BiquadHpf {
public:
    void reset();
    int16_t process_pcm(int16_t raw);
    float process_float(int16_t raw);

private:
    double x1_ = 0.0, x2_ = 0.0, y1_ = 0.0, y2_ = 0.0;
};

// ---------------------------------------------------------------------------
// LogMelExtractor: periodic-Hann window + 20x20 Cooley-Tukey 400-point FFT
// + mel filterbank projection + log clamp. Exact match to
// training/features.py::extract_log_mel.
// ---------------------------------------------------------------------------
class LogMelExtractor {
public:
    LogMelExtractor();

    void compute_frame(const float* frame400, float* mel40) const;
    void compute_window(const float* audio19200, float* mel_120x40) const;

    static int8_t quantize_mel(float val, float scale, int32_t zero_point);
    static float dequantize_prob(int8_t q, float scale, int32_t zero_point);

private:
    float hann_[400];
    float tw_cos_[20][20];
    float tw_sin_[20][20];
    float tw20_cos_[5][4];   // cos(-2*pi*m*p / 20) for m=0..4, p=0..3
    float tw20_sin_[5][4];   // sin(-2*pi*m*p / 20)
    float cos5_[5][5];       // cos(-2*pi*q*m / 5) for q=0..4, m=0..4
    float sin5_[5][5];       // sin(-2*pi*q*m / 5)
    int mel_start_[40];
    int mel_end_[40];

    // Scratch buffers in BSS rather than loopTask's 8 KB FreeRTOS stack.
    mutable float w_[400];
    mutable float t_re_[20][20];
    mutable float t_im_[20][20];
    mutable float power_[201];
    mutable float frame_buf_[400];

    void dft20_real(const float* in, int stride, float* out_re, float* out_im) const;
    void dft20_complex(const float* in_re, const float* in_im, float* out_re, float* out_im) const;
};

// ---------------------------------------------------------------------------
// TriggerLatch: sliding-window min-hits latch with latch-clear-on-below.
// Exact match to training/evaluate.py::simulate_stream_triggers.
// ---------------------------------------------------------------------------
class TriggerLatch {
public:
    TriggerLatch(float threshold, int min_hits = 2, int window_size = 3);

    void reset();
    void set_threshold(float threshold);
    float threshold() const;
    bool update(float prob);
    bool is_latched() const;

private:
    float threshold_;
    int min_hits_;
    int window_size_;
    bool latched_ = false;
    int count_ = 0;
    bool hits_[8];
};

}  // namespace kws