#include "kws_dsp.h"
#include "dsp_config.h"
#include "mel_filterbank.h"

#include <cmath>
#include <cstring>

namespace kws {

// Portable pi (M_PI is a POSIX extension, not standard C++).
constexpr double kPi = 3.14159265358979323846;

// ===========================================================================
// BiquadHpf
// ===========================================================================
void BiquadHpf::reset() {
    x1_ = 0.0;
    x2_ = 0.0;
    y1_ = 0.0;
    y2_ = 0.0;
}

int16_t BiquadHpf::process_pcm(int16_t raw) {
    double x0 = static_cast<double>(raw);
    double y0 = kHpfB0 * x0 + kHpfB1 * x1_ + kHpfB2 * x2_
                - kHpfA1 * y1_ - kHpfA2 * y2_;
    x2_ = x1_;
    x1_ = x0;
    y2_ = y1_;
    y1_ = y0;

    long scaled = lround(y0 * static_cast<double>(kPdmGain));
    if (scaled > 32767) scaled = 32767;
    else if (scaled < -32768) scaled = -32768;
    return static_cast<int16_t>(scaled);
}

float BiquadHpf::process_float(int16_t raw) {
    return static_cast<float>(process_pcm(raw)) / 32768.0f;
}

// ===========================================================================
// LogMelExtractor
// ===========================================================================
LogMelExtractor::LogMelExtractor() {
    // Periodic Hann window (sym=False), 400 points.
    for (int n = 0; n < 400; ++n) {
        hann_[n] = 0.5f * (1.0f - cosf(2.0f * static_cast<float>(kPi) * n / 400.0f));
    }

    // Radix-4x5 twiddle tables for the 20-point DFT.
    // tw20_cos_[m][p] = cos(-2*pi*m*p / 20), m=0..4, p=0..3
    // tw20_sin_[m][p] = sin(-2*pi*m*p / 20)
    for (int m = 0; m < 5; ++m) {
        for (int p = 0; p < 4; ++p) {
            double ang = -2.0 * kPi * m * p / 20.0;
            tw20_cos_[m][p] = static_cast<float>(cos(ang));
            tw20_sin_[m][p] = static_cast<float>(sin(ang));
        }
    }
    // cos5_[q][m] = cos(-2*pi*q*m / 5), q=0..4, m=0..4
    // sin5_[q][m] = sin(-2*pi*q*m / 5)
    for (int q = 0; q < 5; ++q) {
        for (int m = 0; m < 5; ++m) {
            double ang = -2.0 * kPi * q * m / 5.0;
            cos5_[q][m] = static_cast<float>(cos(ang));
            sin5_[q][m] = static_cast<float>(sin(ang));
        }
    }

    // Mel filterbank support ranges: first and one-past-last non-zero bin.
    for (int row = 0; row < 40; ++row) {
        int first = -1, last = -1;
        for (int b = 0; b <= 200; ++b) {
            if (MEL_FILTERBANK[row][b] > 0.0f) {
                if (first < 0) first = b;
                last = b;
            }
        }
        mel_start_[row] = (first >= 0) ? first : 0;
        mel_end_[row] = (last >= 0) ? last + 1 : 0;
    }

    // tw_cos_[n2][k1] = cos(-2*pi*n2*k1 / 400)
    // tw_sin_[n2][k1] = sin(-2*pi*n2*k1 / 400)
    for (int n2 = 0; n2 < 20; ++n2) {
        for (int k1 = 0; k1 < 20; ++k1) {
            double ang = -2.0 * kPi * n2 * k1 / 400.0;
            tw_cos_[n2][k1] = static_cast<float>(cos(ang));
            tw_sin_[n2][k1] = static_cast<float>(sin(ang));
        }
    }
}

void LogMelExtractor::dft20_real(const float* in, int stride, float* out_re, float* out_im) const {
    // Radix-4x5 decomposition of a 20-point real DFT. Output index k = 4*q + p.
    float v_re[5][4], v_im[5][4];
    for (int m = 0; m < 5; ++m) {
        float a0 = in[m * stride];
        float a1 = in[(5 + m) * stride];
        float a2 = in[(10 + m) * stride];
        float a3 = in[(15 + m) * stride];
        float s02 = a0 + a2, d02 = a0 - a2;
        float s13 = a1 + a3, d13 = a1 - a3;
        float ur[4], ui[4];
        ur[0] = s02 + s13; ui[0] = 0.0f;
        ur[1] = d02;       ui[1] = -d13;
        ur[2] = s02 - s13; ui[2] = 0.0f;
        ur[3] = d02;       ui[3] = d13;
        for (int p = 0; p < 4; ++p) {
            float tc = tw20_cos_[m][p], ts = tw20_sin_[m][p];
            v_re[m][p] = ur[p] * tc - ui[p] * ts;
            v_im[m][p] = ur[p] * ts + ui[p] * tc;
        }
    }
    for (int p = 0; p < 4; ++p) {
        for (int q = 0; q < 5; ++q) {
            float sr = 0.0f, si = 0.0f;
            for (int m = 0; m < 5; ++m) {
                float c = cos5_[q][m], s = sin5_[q][m];
                sr += v_re[m][p] * c - v_im[m][p] * s;
                si += v_re[m][p] * s + v_im[m][p] * c;
            }
            out_re[4 * q + p] = sr;
            out_im[4 * q + p] = si;
        }
    }
}

void LogMelExtractor::dft20_complex(const float* in_re, const float* in_im, float* out_re, float* out_im) const {
    // Radix-4x5 decomposition of a 20-point complex DFT. Output index k = 4*q + p.
    float v_re[5][4], v_im[5][4];
    for (int m = 0; m < 5; ++m) {
        float a0r = in_re[m], a0i = in_im[m];
        float a1r = in_re[5 + m], a1i = in_im[5 + m];
        float a2r = in_re[10 + m], a2i = in_im[10 + m];
        float a3r = in_re[15 + m], a3i = in_im[15 + m];
        float s02r = a0r + a2r, d02r = a0r - a2r;
        float s02i = a0i + a2i, d02i = a0i - a2i;
        float s13r = a1r + a3r, d13r = a1r - a3r;
        float s13i = a1i + a3i, d13i = a1i - a3i;
        float ur[4], ui[4];
        ur[0] = s02r + s13r; ui[0] = s02i + s13i;
        ur[1] = d02r + d13i; ui[1] = d02i - d13r;
        ur[2] = s02r - s13r; ui[2] = s02i - s13i;
        ur[3] = d02r - d13i; ui[3] = d02i + d13r;
        for (int p = 0; p < 4; ++p) {
            float tc = tw20_cos_[m][p], ts = tw20_sin_[m][p];
            v_re[m][p] = ur[p] * tc - ui[p] * ts;
            v_im[m][p] = ur[p] * ts + ui[p] * tc;
        }
    }
    for (int p = 0; p < 4; ++p) {
        for (int q = 0; q < 5; ++q) {
            float sr = 0.0f, si = 0.0f;
            for (int m = 0; m < 5; ++m) {
                float c = cos5_[q][m], s = sin5_[q][m];
                sr += v_re[m][p] * c - v_im[m][p] * s;
                si += v_re[m][p] * s + v_im[m][p] * c;
            }
            out_re[4 * q + p] = sr;
            out_im[4 * q + p] = si;
        }
    }
}

void LogMelExtractor::compute_frame(const float* frame400, float* mel40) const {
    // Apply periodic Hann window.
    for (int i = 0; i < 400; ++i) {
        w_[i] = frame400[i] * hann_[i];
    }

    // Stage 1: 20-point DFT on each column, twiddle, store transposed (contiguous rows).
    float col_re[20], col_im[20];
    for (int col = 0; col < 20; ++col) {
        dft20_real(w_ + col, 20, col_re, col_im);
        for (int r = 0; r < 20; ++r) {
            float tc = tw_cos_[col][r], ts = tw_sin_[col][r];
            t_re_[r][col] = col_re[r] * tc - col_im[r] * ts;
            t_im_[r][col] = col_re[r] * ts + col_im[r] * tc;
        }
    }

    // Stage 2: 20-point DFT on each row, produce power bins 0..200.
    float row_re[20], row_im[20];
    for (int r = 0; r < 20; ++r) {
        dft20_complex(t_re_[r], t_im_[r], row_re, row_im);
        for (int k2 = 0; k2 <= 10; ++k2) {
            int k = 20 * k2 + r;
            if (k < 201) {
                power_[k] = row_re[k2] * row_re[k2] + row_im[k2] * row_im[k2];
            }
        }
    }

    // Mel projection over precomputed support ranges.
    for (int m = 0; m < 40; ++m) {
        float acc = 0.0f;
        for (int b = mel_start_[m]; b < mel_end_[m]; ++b) {
            acc += power_[b] * MEL_FILTERBANK[m][b];
        }
        float mel = (acc > kAmin) ? acc : kAmin;
        float db = 10.0f * log10f(mel);
        if (db < kDbFloor) db = kDbFloor;
        if (db > kDbCeil) db = kDbCeil;
        mel40[m] = (db - kDbFloor) / (kDbCeil - kDbFloor);
    }
}

void LogMelExtractor::compute_window(const float* audio19200, float* mel_120x40) const {
    for (int f = 0; f < 120; ++f) {
        int center = f * 160;
        for (int i = 0; i < 400; ++i) {
            int src_idx = center + i - 200;
            if (src_idx < 0 || src_idx >= 19200) {
                frame_buf_[i] = 0.0f;
            } else {
                frame_buf_[i] = audio19200[src_idx];
            }
        }
        compute_frame(frame_buf_, mel_120x40 + f * 40);
    }
}

int8_t LogMelExtractor::quantize_mel(float val, float scale, int32_t zero_point) {
    float qf = val / scale + static_cast<float>(zero_point);
    int q = static_cast<int>(lroundf(qf));
    if (q > 127) q = 127;
    else if (q < -128) q = -128;
    return static_cast<int8_t>(q);
}

float LogMelExtractor::dequantize_prob(int8_t q, float scale, int32_t zero_point) {
    return (static_cast<float>(q) - static_cast<float>(zero_point)) * scale;
}

// ===========================================================================
// TriggerLatch
// ===========================================================================
TriggerLatch::TriggerLatch(float threshold, int min_hits, int window_size)
    : threshold_(threshold), min_hits_(min_hits), window_size_(window_size) {
    if (window_size_ > 8) window_size_ = 8;
    if (window_size_ < 1) window_size_ = 1;
    std::memset(hits_, 0, sizeof(hits_));
}

void TriggerLatch::reset() {
    latched_ = false;
    count_ = 0;
    std::memset(hits_, 0, sizeof(hits_));
}

void TriggerLatch::set_threshold(float threshold) {
    if (threshold <= 0.0f) {
        threshold = 0.01f;
    } else if (threshold > 1.0f) {
        threshold = 1.0f;
    }
    threshold_ = threshold;
    reset();
}

float TriggerLatch::threshold() const {
    return threshold_;
}

bool TriggerLatch::update(float prob) {
    bool above = (prob >= threshold_);

    if (latched_) {
        if (!above) {
            latched_ = false;
            count_ = 0;
            std::memset(hits_, 0, sizeof(hits_));
            return false;
        }
        return false;
    }

    // Sliding window: overwrite oldest slot.
    hits_[count_ % window_size_] = above;
    ++count_;

    // Sum hits in window.
    int sum = 0;
    for (int i = 0; i < window_size_; ++i) {
        sum += hits_[i] ? 1 : 0;
    }

    if (sum >= min_hits_) {
        latched_ = true;
        count_ = 0;
        std::memset(hits_, 0, sizeof(hits_));
        return true;
    }
    return false;
}

bool TriggerLatch::is_latched() const {
    return latched_;
}

}  // namespace kws