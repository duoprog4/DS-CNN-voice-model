#pragma once

#include <cstddef>
#include <cstdint>

namespace kws {

// Binary record layout (little-endian), matching embedding/validate_enrollment.py::Voiceprint:
//   uint32 magic | uint16 emb_dim | uint16 num_clips | float threshold
//   float centroid[emb_dim]
//   uint32 crc32 (IEEE 802.3 over everything preceding it)
constexpr uint32_t kVoiceprintMagic = 0x56505431u;  // "VPT1"
constexpr int kMaxVoiceprintDim = 64;
constexpr size_t kVoiceprintBlobBytes = 12 + 4 * kMaxVoiceprintDim + 4;  // 272 bytes

struct VoiceprintRecord {
    uint16_t emb_dim = kMaxVoiceprintDim;
    uint16_t num_clips = 0;
    float threshold = 0.65f;
    float centroid[kMaxVoiceprintDim] = {0.0f};
};

// Pure portable functions (host g++ -std=c++17, no Arduino required).
uint32_t voiceprint_crc32(const uint8_t* data, size_t len);
bool l2_normalize(float* vec, int dim);
float cosine_dot(const float* a, const float* b, int dim);
bool voiceprint_serialize(const VoiceprintRecord& rec, uint8_t* out_buf, size_t out_cap, size_t* out_len);
bool voiceprint_deserialize(const uint8_t* buf, size_t len, VoiceprintRecord* out_rec);
void voiceprint_load_default(VoiceprintRecord* out_rec);

#ifdef ARDUINO
// ESP32 NVS persistence (namespace "kws_vp", blob key "owner").
bool voiceprint_nvs_load(VoiceprintRecord* out_rec);
bool voiceprint_nvs_save(const VoiceprintRecord& rec);
bool voiceprint_nvs_clear();
#endif

}  // namespace kws
