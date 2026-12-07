#!/usr/bin/env python3
"""Host-vs-C parity test for firmware/src/kws_dsp.cpp (training-spec.md §7).

Compiles firmware/src/kws_dsp.cpp into a tiny host executable with g++ (skipped
if g++ is unavailable) and verifies:
1. BiquadHpf parity against tools/segment_utterances.py::condition_stream
2. LogMelExtractor parity against training/features.py::extract_log_mel
   on real data/kws WAV clips (spec §7: max abs diff < 1e-3, cosine >= 0.999)
3. TriggerLatch parity against training/evaluate.py::simulate_stream_triggers
"""
from __future__ import annotations

import array
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.segment_utterances import condition_stream
from training.dataset import read_audio_float32
from training.evaluate import simulate_stream_triggers
from training.features import WINDOW_SAMPLES, extract_log_mel

_HARNESS_CPP = r"""
#include "kws_dsp.h"
#include "dsp_config.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc < 2) return 2;
    const char* mode = argv[1];
    if (std::strcmp(mode, "mel") == 0) {
        std::vector<float> audio(kws::kWindowSamples);
        if (std::fread(audio.data(), sizeof(float), audio.size(), stdin) != audio.size()) return 3;
        kws::LogMelExtractor ext;
        std::vector<float> mel(kws::kNumFrames * kws::kNumMels);
        ext.compute_window(audio.data(), mel.data());
        std::fwrite(mel.data(), sizeof(float), mel.size(), stdout);
        return 0;
    }
    if (std::strcmp(mode, "hpf") == 0) {
        int32_t n = 0;
        if (std::fread(&n, sizeof(int32_t), 1, stdin) != 1 || n < 0) return 3;
        std::vector<int16_t> in(static_cast<size_t>(n));
        if (std::fread(in.data(), sizeof(int16_t), in.size(), stdin) != in.size()) return 3;
        kws::BiquadHpf hpf;
        std::vector<int16_t> out(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) out[i] = hpf.process_pcm(in[i]);
        std::fwrite(out.data(), sizeof(int16_t), out.size(), stdout);
        return 0;
    }
    if (std::strcmp(mode, "latch") == 0) {
        float thr = 0.5f;
        int32_t min_hits = 2, win_size = 3, n = 0;
        if (std::fread(&thr, sizeof(float), 1, stdin) != 1) return 3;
        if (std::fread(&min_hits, sizeof(int32_t), 1, stdin) != 1) return 3;
        if (std::fread(&win_size, sizeof(int32_t), 1, stdin) != 1) return 3;
        if (std::fread(&n, sizeof(int32_t), 1, stdin) != 1 || n < 0) return 3;
        std::vector<float> probs(static_cast<size_t>(n));
        if (std::fread(probs.data(), sizeof(float), probs.size(), stdin) != probs.size()) return 3;
        kws::TriggerLatch latch(thr, min_hits, win_size);
        std::vector<int32_t> triggers;
        for (int32_t i = 0; i < n; ++i) {
            if (latch.update(probs[i])) triggers.push_back(i);
        }
        int32_t count = static_cast<int32_t>(triggers.size());
        std::fwrite(&count, sizeof(int32_t), 1, stdout);
        if (count > 0) std::fwrite(triggers.data(), sizeof(int32_t), triggers.size(), stdout);
        return 0;
    }
    return 4;
}
"""


@pytest.fixture(scope="module")
def dsp_harness(tmp_path_factory: pytest.TempPathFactory) -> Path:
    gxx = shutil.which("g++")
    if not gxx:
        pytest.skip("g++ not available on PATH")
    tmp = tmp_path_factory.mktemp("kws_dsp_parity")
    src = tmp / "harness.cpp"
    exe = tmp / ("harness.exe" if sys.platform == "win32" else "harness")
    src.write_text(_HARNESS_CPP, encoding="utf-8")
    cmd = [
        gxx,
        "-std=c++17",
        "-O2",
        f"-I{REPO_ROOT / 'firmware' / 'include'}",
        str(src),
        str(REPO_ROOT / "firmware" / "src" / "kws_dsp.cpp"),
        "-o",
        str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"g++ compile failed:\n{res.stderr}"
    return exe


def test_c_log_mel_matches_python_spec_parity(dsp_harness: Path) -> None:
    rng = np.random.default_rng(123)
    samples_list: list[np.ndarray] = [
        rng.uniform(-0.5, 0.5, size=WINDOW_SAMPLES).astype(np.float32),
        np.zeros(WINDOW_SAMPLES, dtype=np.float32),
    ]
    # Also test real clips from data/kws if present.
    for bucket in ("positive", "near_miss", "own_neg", "noise"):
        wavs = sorted((REPO_ROOT / "data" / "kws" / bucket).glob("*.wav"))
        if wavs:
            audio = read_audio_float32(wavs[0])
            if audio.size >= WINDOW_SAMPLES:
                off = (audio.size - WINDOW_SAMPLES) // 2
                samples_list.append(audio[off : off + WINDOW_SAMPLES].astype(np.float32))
            else:
                left = (WINDOW_SAMPLES - audio.size) // 2
                samples_list.append(
                    np.pad(audio, (left, WINDOW_SAMPLES - audio.size - left)).astype(np.float32)
                )

    for audio in samples_list:
        py_mel = extract_log_mel(audio)
        res = subprocess.run(
            [str(dsp_harness), "mel"],
            input=audio.astype("<f4").tobytes(),
            capture_output=True,
            check=True,
        )
        c_mel = np.frombuffer(res.stdout, dtype="<f4").reshape(120, 40)
        max_abs = float(np.abs(py_mel - c_mel).max())
        assert max_abs < 1e-3, f"max_abs_diff={max_abs} >= 1e-3"
        if np.linalg.norm(py_mel) > 0:
            cos = float(
                np.dot(py_mel.ravel(), c_mel.ravel())
                / (np.linalg.norm(py_mel) * np.linalg.norm(c_mel))
            )
            assert cos >= 0.999, f"cosine={cos} < 0.999"


def test_c_biquad_hpf_matches_python_condition_stream(dsp_harness: Path) -> None:
    t = np.arange(16000, dtype=np.float64) / 16000.0
    raw = np.round(
        3000.0
        + 2000.0 * np.sin(2.0 * np.pi * 25.0 * t)
        + 1000.0 * np.sin(2.0 * np.pi * 1000.0 * t)
    ).astype(np.int16)
    py_out = np.asarray(
        condition_stream(array.array("h", raw.tolist()), highpass_hz=120.0, gain=4.0),
        dtype=np.int16,
    )
    payload = struct.pack("<i", len(raw)) + raw.astype("<i2").tobytes()
    res = subprocess.run(
        [str(dsp_harness), "hpf"], input=payload, capture_output=True, check=True
    )
    c_out = np.frombuffer(res.stdout, dtype="<i2")
    assert c_out.shape == py_out.shape
    # Allow <= 2 LSB difference from float vs double biquad coefficients (9 sig figs).
    assert int(np.abs(py_out.astype(np.int32) - c_out.astype(np.int32)).max()) <= 2


def test_c_trigger_latch_matches_python_simulator(dsp_harness: Path) -> None:
    probs = np.array(
        [0.1, 0.95, 0.2, 0.92, 0.99, 0.99, 0.4, 0.95, 0.1, 0.96, 0.97, 0.1, 0.99],
        dtype=np.float32,
    )
    thr = 0.8984375
    py_triggers = simulate_stream_triggers(probs, thr, min_hits=2, window_size=3)
    payload = struct.pack("<fiii", thr, 2, 3, len(probs)) + probs.astype("<f4").tobytes()
    res = subprocess.run(
        [str(dsp_harness), "latch"], input=payload, capture_output=True, check=True
    )
    count = struct.unpack("<i", res.stdout[:4])[0]
    c_triggers = list(np.frombuffer(res.stdout[4:], dtype="<i4"))[:count]
    assert c_triggers == py_triggers
