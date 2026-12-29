# Live IRL Test Summary — XIAO ESP32-S3 (`COM4`, 2026-12-15)

Total live capture: **493.7 s (~8.2 min)** across **4,658 KWS hops** and **20 Stage-2 verifications**.

| Round | Log File | Duration | Hops | Stage-1 Triggers | Stage-2 VERIFIED | Stage-2 REJECTED | Cosine Range | Peak KWS Prob |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Owner Positives** | `round1_owner_pos.log` | 76.5 s | 707 | 19 | **9** (47.4%) | 10 (52.6%) | `0.5623 – 0.8002` (mean `0.6583`) | `0.9609` |
| **2. Near-Misses** | `round2_nearmiss.log` | 276.0 s | 2,618 | **0** | 0 | 0 | — | `0.4766` |
| **3. Free Speech / Noise** | `round3_speech.log` | 141.2 s | 1,333 | 1 | **0** | 1 (caught!) | `0.4383` | `0.6094` |

## Live On-Chip Latency (4,658 hops / 20 Stage-2 runs)
- **LogMel (10-frame hop):** `7.30 – 7.36 ms` mean
- **Stage-1 KWS (`DSCNN`):** `65.38 – 65.41 ms` mean (`66.14 ms` max)
- **Stage-2 Embedder (`SpeakerEmbedder`):** `109.24 – 109.25 ms` mean (`109.25 ms` max)
- **Per-hop total (always-on):** `~72.7 ms` per `100 ms` hop

## Key Takeaways (IRL vs Dec 7–8 Benchmarks)
1. **Latency matches almost identically:** KWS `65.4 ms` (vs `64.6 ms`), Embedder `109.2 ms` (vs `108.1 ms`), LogMel `7.3 ms` (vs `5.6 ms` — slightly higher in the full 2-stage firmware loop).
2. **End-to-end false accepts = 0 across ~7 min of negatives:** Near-misses had **0** Stage-1 triggers (`max prob 0.4766`). The 1 borderline free-speech KWS trigger (`0.6094`) was rejected by Stage 2 (`cos = 0.4383`).
3. **Owner Stage-2 verification was the main IRL bottleneck (9/19 = 47.4% @ `thr = 0.65`):** All 10 rejected owner triggers scored `0.562 – 0.628`, right below `0.65` (well above the `0.438` false-trigger score). Re-enrolling live via `'M'` in your current room/mic position (or nudging the threshold from `0.65` to `~0.60`) would immediately lift owner acceptance while keeping false accepts rejected.

## Post-`'M'` Live Re-Enrollment Comparison (`round1_after_enroll.log`)
- **Enrolled:** 5 live clips via `'M'` (`rms = 0.0207 – 0.0277`, `emb = 109 ms`, saved to NVS @ `thr = 0.6500`).
- **Before `'M'` (baked voiceprint):** `9 / 19` (`47.4%`) VERIFIED — cosine `0.5623 – 0.8002` (mean `0.6583`).
- **After `'M'` (live NVS voiceprint):** **`13 / 13` (`100.0%`) VERIFIED** — cosine **`0.9107 – 0.9574`** (mean **`0.9383`**, **+0.280** mean cosine lift).
- **Live Latency:** LogMel `7.30 ms` | Stage-1 KWS `65.41 ms` | Stage-2 Embedder `109.24 ms`.

## Round 4: YouTube Impostor Test (`round4_impostor_yt.log`)
- **Duration:** `163.6 s` (`1,558` hops)
- **Stage-1 KWS Triggers:** **`0`** (peak `kws_prob = 0.5234`, `0` hops >= `0.60`)
- **End-to-End False Accepts:** **`0`**
- **Note:** Stage-1 KWS itself filtered out the YouTube playback (peaking at `0.5234` vs `0.60` threshold, likely due to speaker playback coloration / continuous narration / background audio), so Stage 2 was never invoked.
