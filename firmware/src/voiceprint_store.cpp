#include "voiceprint_store.h"
#include "owner_voiceprint.h"

#include <cmath>
#include <cstring>

#ifdef ARDUINO
#include <Preferences.h>
#endif

namespace kws {

uint32_t voiceprint_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            uint32_t mask = crc & 1u;
            crc = (crc >> 1) ^ (0xEDB88320u * mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

bool l2_normalize(float* vec, int dim) {
    if (vec == nullptr || dim <= 0) return false;
    double sum = 0.0;
    for (int i = 0; i < dim; ++i) {
        if (!std::isfinite(vec[i])) return false;
        sum += static_cast<double>(vec[i]) * vec[i];
    }
    if (!std::isfinite(sum) || sum <= 1e-24) return false;  // 1e-12 squared
    float norm = static_cast<float>(std::sqrt(sum));
    for (int i = 0; i < dim; ++i) vec[i] /= norm;
    return true;
}

float cosine_dot(const float* a, const float* b, int dim) {
    if (a == nullptr || b == nullptr || dim <= 0) return 0.0f;
    double dot = 0.0;
    for (int i = 0; i < dim; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
    }
    if (dot > 1.0) dot = 1.0;
    if (dot < -1.0) dot = -1.0;
    return static_cast<float>(dot);
}

static void put_u32(uint8_t* buf, uint32_t v) {
    buf[0] = static_cast<uint8_t>(v & 0xFFu);
    buf[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    buf[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    buf[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

static void put_u16(uint8_t* buf, uint16_t v) {
    buf[0] = static_cast<uint8_t>(v & 0xFFu);
    buf[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

static void put_f32(uint8_t* buf, float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    put_u32(buf, bits);
}

static uint32_t get_u32(const uint8_t* buf) {
    return static_cast<uint32_t>(buf[0]) |
           (static_cast<uint32_t>(buf[1]) << 8) |
           (static_cast<uint32_t>(buf[2]) << 16) |
           (static_cast<uint32_t>(buf[3]) << 24);
}

static uint16_t get_u16(const uint8_t* buf) {
    return static_cast<uint16_t>(static_cast<uint16_t>(buf[0]) |
                                 (static_cast<uint16_t>(buf[1]) << 8));
}

static float get_f32(const uint8_t* buf) {
    uint32_t bits = get_u32(buf);
    float v;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

bool voiceprint_serialize(const VoiceprintRecord& rec, uint8_t* out_buf, size_t out_cap, size_t* out_len) {
    if (out_buf == nullptr || out_len == nullptr) return false;
    if (rec.emb_dim <= 0 || rec.emb_dim > kMaxVoiceprintDim) return false;
    const size_t need = 12 + 4 * rec.emb_dim + 4;
    if (out_cap < need) return false;

    put_u32(out_buf, kVoiceprintMagic);
    put_u16(out_buf + 4, rec.emb_dim);
    put_u16(out_buf + 6, rec.num_clips);
    put_f32(out_buf + 8, rec.threshold);
    for (int i = 0; i < rec.emb_dim; ++i) {
        put_f32(out_buf + 12 + 4 * i, rec.centroid[i]);
    }
    uint32_t crc = voiceprint_crc32(out_buf, need - 4);
    put_u32(out_buf + need - 4, crc);
    *out_len = need;
    return true;
}

bool voiceprint_deserialize(const uint8_t* buf, size_t len, VoiceprintRecord* out_rec) {
    if (buf == nullptr || out_rec == nullptr) return false;
    if (len < 16) return false;
    if (get_u32(buf) != kVoiceprintMagic) return false;

    const uint16_t emb_dim = get_u16(buf + 4);
    if (emb_dim == 0 || emb_dim > kMaxVoiceprintDim) return false;
    if (len != static_cast<size_t>(12 + 4 * emb_dim + 4)) return false;

    const uint32_t stored_crc = get_u32(buf + len - 4);
    if (voiceprint_crc32(buf, len - 4) != stored_crc) return false;

    VoiceprintRecord rec;
    rec.emb_dim = emb_dim;
    rec.num_clips = get_u16(buf + 6);
    rec.threshold = get_f32(buf + 8);
    if (!std::isfinite(rec.threshold)) return false;

    for (int i = 0; i < emb_dim; ++i) {
        rec.centroid[i] = get_f32(buf + 12 + 4 * i);
        if (!std::isfinite(rec.centroid[i])) return false;
    }

    if (!l2_normalize(rec.centroid, emb_dim)) return false;

    *out_rec = rec;
    return true;
}

void voiceprint_load_default(VoiceprintRecord* out_rec) {
    if (out_rec == nullptr) return;
    out_rec->emb_dim = kDefaultVoiceprintDim;
    out_rec->num_clips = kDefaultVoiceprintClips;
    out_rec->threshold = kDefaultVoiceprintThreshold;
    for (int i = 0; i < kDefaultVoiceprintDim; ++i) {
        out_rec->centroid[i] = kDefaultVoiceprintCentroid[i];
    }
    l2_normalize(out_rec->centroid, kDefaultVoiceprintDim);
}

#ifdef ARDUINO

bool voiceprint_nvs_load(VoiceprintRecord* out_rec) {
    if (out_rec == nullptr) return false;
    Preferences prefs;
    if (!prefs.begin("kws_vp", true)) return false;
    size_t len = prefs.getBytesLength("owner");
    if (len == 0) {
        prefs.end();
        return false;
    }
    bool ok = false;
    if (len <= kVoiceprintBlobBytes) {
        uint8_t buf[kVoiceprintBlobBytes];
        if (prefs.getBytes("owner", buf, len) == len) {
            ok = voiceprint_deserialize(buf, len, out_rec);
        }
    }
    prefs.end();
    return ok;
}

bool voiceprint_nvs_save(const VoiceprintRecord& rec) {
    uint8_t buf[kVoiceprintBlobBytes];
    size_t len = 0;
    if (!voiceprint_serialize(rec, buf, sizeof(buf), &len)) return false;
    Preferences prefs;
    if (!prefs.begin("kws_vp", false)) return false;
    bool ok = prefs.putBytes("owner", buf, len) == len;
    prefs.end();
    return ok;
}

bool voiceprint_nvs_clear() {
    Preferences prefs;
    if (!prefs.begin("kws_vp", false)) return false;
    prefs.remove("owner");
    prefs.end();
    return true;
}
#endif

}  // namespace kws
