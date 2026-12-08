#pragma once

#include <cstdint>

namespace kws {

constexpr int kDefaultVoiceprintDim = 64;
constexpr int kDefaultVoiceprintClips = 1;
constexpr float kDefaultVoiceprintThreshold = 0.65f;

static const float kDefaultVoiceprintCentroid[64] = {
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125, -0.125, 0.125,
    -0.125, 0.125, -0.125, 0.125,
};

}  // namespace kws
