#pragma once

#include <cstdint>

namespace kws {

constexpr int kSampleRate = 16000;
constexpr int kWindowSamples = 19200;
constexpr int kWinLength = 400;
constexpr int kHopLength = 160;
constexpr int kNumFrames = 120;
constexpr int kNumMels = 40;
constexpr int kNumFftBins = 201;
constexpr float kDbFloor = -100.0f;
constexpr float kDbCeil = 0.0f;
constexpr float kAmin = 1e-10f;
constexpr float kHpfCutoffHz = 120.0f;
constexpr float kPdmGain = 4.0f;
constexpr float kHpfB0 = 0.967227283f;
constexpr float kHpfB1 = -1.93445457f;
constexpr float kHpfB2 = 0.967227283f;
constexpr float kHpfA1 = -1.93338023f;
constexpr float kHpfA2 = 0.935528905f;

}  // namespace kws
