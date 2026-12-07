#!/usr/bin/env python3
"""Tests for training/features.py.

Run with:  python -m pytest training/test_features.py -q

The reference implementation below is deliberately written differently from
the production code (explicit frame loop, explicit triangular filter
construction) so that a coding mistake in features.py cannot silently agree
with itself.
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import features as feat
from features import (
    FMAX,
    FMIN,
    HOP_LENGTH,
    N_FFT,
    N_FFT_BINS,
    N_FRAMES,
    N_MELS,
    SAMPLE_RATE,
    WIN_LENGTH,
    WINDOW_SAMPLES,
    build_mel_filterbank,
    extract_log_mel,
    extract_sliding_windows,
    save_filterbank_table,
)

_LOGSTEP = np.log(6.4) / 27.0


# ---------------------------------------------------------------------------
# Independent reference implementation
# ---------------------------------------------------------------------------
def _ref_hz_to_mel(frequencies):
    scalar = np.ndim(frequencies) == 0
    f = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    mels = f * 3.0 / 200.0
    log_mask = f >= 1000.0
    mels[log_mask] = 15.0 + np.log(f[log_mask] / 1000.0) / _LOGSTEP
    return float(mels[0]) if scalar else mels


def _ref_mel_to_hz(mels):
    scalar = np.ndim(mels) == 0
    m = np.atleast_1d(np.asarray(mels, dtype=np.float64))
    freqs = m * 200.0 / 3.0
    log_mask = m >= 15.0
    freqs[log_mask] = 1000.0 * np.exp(_LOGSTEP * (m[log_mask] - 15.0))
    return float(freqs[0]) if scalar else freqs


def _ref_mel_edges():
    mels = np.linspace(_ref_hz_to_mel(FMIN), _ref_hz_to_mel(FMAX), N_MELS + 2)
    return _ref_mel_to_hz(mels)


def _ref_filterbank():
    """Triangles built from explicit (left, centre, right) Hz edges."""
    edges = _ref_mel_edges()
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT_BINS)
    weights = np.zeros((N_MELS, N_FFT_BINS), dtype=np.float64)
    for band in range(N_MELS):
        left, centre, right = edges[band:band + 3]
        for bin_index, freq in enumerate(fft_freqs):
            if left < freq < centre:
                weights[band, bin_index] = (freq - left) / (centre - left)
            elif centre <= freq < right:
                weights[band, bin_index] = (right - freq) / (right - centre)
        weights[band] *= 2.0 / (right - left)   # Slaney area normalisation
    return weights.astype(np.float32)


def _ref_log_mel(audio, window=None):
    samples = np.asarray(audio, dtype=np.float64)
    if samples.size < WINDOW_SAMPLES:
        total = WINDOW_SAMPLES - samples.size
        left = total // 2
        samples = np.pad(samples, (left, total - left))
    elif samples.size > WINDOW_SAMPLES:
        start = (samples.size - WINDOW_SAMPLES) // 2
        samples = samples[start:start + WINDOW_SAMPLES]

    padded = np.pad(samples, (N_FFT // 2, N_FFT // 2))
    if window is None:
        n = np.arange(WIN_LENGTH)
        window = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / WIN_LENGTH)
    frames = np.stack([
        padded[start:start + WIN_LENGTH]
        for start in range(0, N_FRAMES * HOP_LENGTH, HOP_LENGTH)
    ])
    spectrum = np.fft.rfft(frames * window, n=N_FFT, axis=1)
    power = spectrum.real ** 2 + spectrum.imag ** 2

    mel = power @ _ref_filterbank().T
    db = 10.0 * np.log10(np.maximum(mel, 1e-10))
    db = np.clip(db, -100.0, 0.0)
    return ((db + 100.0) / 100.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Shared signals
# ---------------------------------------------------------------------------
def _tone(freq=440.0, amp=0.5, n=WINDOW_SAMPLES):
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    return amp * np.sin(2.0 * np.pi * freq * t)


def _rng_audio(seed=0, n=WINDOW_SAMPLES, amp=0.15):
    rng = np.random.default_rng(seed)
    return rng.uniform(-amp, amp, n)


# ---------------------------------------------------------------------------
# Constants and mel scale
# ---------------------------------------------------------------------------
def test_constants_match_spec():
    assert SAMPLE_RATE == 16000
    assert WINDOW_SAMPLES == 19200
    assert N_MELS == 40
    assert WIN_LENGTH == 400
    assert HOP_LENGTH == 160
    assert N_FFT == 400
    assert FMIN == 20.0
    assert FMAX == 8000.0
    assert N_FRAMES == 120
    assert N_FFT_BINS == 201


def test_slaney_mel_scale_known_values():
    assert feat._hz_to_mel(0.0) == pytest.approx(0.0)
    assert feat._hz_to_mel(60.0) == pytest.approx(0.9)
    assert feat._hz_to_mel(200.0) == pytest.approx(3.0)
    assert feat._hz_to_mel(1000.0) == pytest.approx(15.0)
    assert feat._mel_to_hz(3.0) == pytest.approx(200.0)
    assert feat._mel_to_hz(15.0) == pytest.approx(1000.0)


def test_slaney_mel_scale_round_trip():
    freqs = np.array([20.0, 100.0, 999.0, 1000.0, 3000.0, 8000.0])
    np.testing.assert_allclose(
        feat._mel_to_hz(feat._hz_to_mel(freqs)), freqs, rtol=1e-13
    )


def test_mel_frequencies_are_monotonic_and_bounded():
    edges = feat._mel_frequencies(N_MELS + 2)
    assert edges.shape == (N_MELS + 2,)
    assert np.all(np.diff(edges) > 0)
    assert edges[0] == pytest.approx(FMIN)
    assert edges[-1] == pytest.approx(FMAX)


# ---------------------------------------------------------------------------
# Filterbank
# ---------------------------------------------------------------------------
def test_filterbank_shape_and_dtype():
    filterbank = build_mel_filterbank()
    assert filterbank.shape == (N_MELS, N_FFT_BINS)
    assert filterbank.dtype == np.float32
    assert np.all(np.isfinite(filterbank))
    assert np.all(filterbank >= 0.0)


def test_filterbank_matches_independent_triangle_reference():
    np.testing.assert_allclose(
        build_mel_filterbank(), _ref_filterbank(), rtol=0.0, atol=1e-6
    )


def test_filterbank_has_no_empty_bands():
    filterbank = build_mel_filterbank()
    assert np.all(filterbank.max(axis=1) > 0.0)


def test_filterbank_band_centres_are_ordered():
    filterbank = build_mel_filterbank()
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT_BINS)
    centres = (filterbank * fft_freqs).sum(axis=1) / filterbank.sum(axis=1)
    assert np.all(np.diff(centres) > 0.0)
    assert FMIN < centres[0] < centres[-1] < FMAX


def test_filterbank_edge_bins_are_zero():
    filterbank = build_mel_filterbank()
    # fmin=20 Hz excludes DC, and fmax=8000 Hz sits exactly on the Nyquist bin.
    np.testing.assert_allclose(filterbank[:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(filterbank[:, -1], 0.0, atol=1e-12)


def test_filterbank_slaney_normalisation_peaks():
    # Slaney area normalisation scales each triangle by 2 / (right - left).
    filterbank = build_mel_filterbank()
    edges = _ref_mel_edges()
    for band in range(N_MELS):
        expected_peak = 2.0 / (edges[band + 2] - edges[band])
        assert filterbank[band].max() <= expected_peak * 1.0001


def test_filterbank_returns_independent_copies():
    first = build_mel_filterbank()
    first[:] = 123.0
    second = build_mel_filterbank()
    np.testing.assert_allclose(second, _ref_filterbank(), rtol=0.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def test_extract_shape_dtype_and_range():
    out = extract_log_mel(_rng_audio())
    assert out.shape == (N_FRAMES, N_MELS)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_extract_silence_is_all_zero():
    np.testing.assert_array_equal(
        extract_log_mel(np.zeros(WINDOW_SAMPLES, dtype=np.float32)), 0.0
    )


def test_extract_empty_audio_is_all_zero():
    out = extract_log_mel(np.array([], dtype=np.float64))
    assert out.shape == (N_FRAMES, N_MELS)
    np.testing.assert_array_equal(out, 0.0)


@pytest.mark.parametrize(
    "audio",
    [
        _tone(440.0, 0.3),
        _tone(1000.0, 0.2),
        _rng_audio(seed=1),
        np.sin(
            2.0 * np.pi * (100.0 + 3000.0 * np.arange(WINDOW_SAMPLES) / SAMPLE_RATE)
            * np.arange(WINDOW_SAMPLES) / SAMPLE_RATE
        ).astype(np.float32),
    ],
    ids=["tone440", "tone1k", "noise", "chirp"],
)
def test_extract_matches_reference_implementation(audio):
    np.testing.assert_allclose(
        extract_log_mel(audio), _ref_log_mel(audio), rtol=0.0, atol=1e-6
    )


def test_periodic_hann_window_is_used():
    window = feat._hann_window()
    n = np.arange(WIN_LENGTH)
    periodic = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / WIN_LENGTH)
    np.testing.assert_allclose(window, periodic, rtol=0.0, atol=1e-15)
    # A symmetric Hann (numpy.hanning) is a different window and must not match.
    assert not np.allclose(window, np.hanning(WIN_LENGTH), atol=1e-12)


def test_extract_differs_from_symmetric_hann_reference():
    audio = _rng_audio(seed=3)
    symmetric = _ref_log_mel(audio, window=np.hanning(WIN_LENGTH))
    assert np.max(np.abs(extract_log_mel(audio) - symmetric)) > 1e-5


def test_extract_short_input_center_pads():
    audio = _rng_audio(seed=2, n=8000)
    padded = np.pad(audio, (5600, 5600))
    np.testing.assert_array_equal(
        extract_log_mel(audio), extract_log_mel(padded)
    )
    assert extract_log_mel(audio).max() > 0.0


def test_extract_long_input_center_crops():
    audio = _rng_audio(seed=4, n=24000)
    cropped = audio[2400:2400 + WINDOW_SAMPLES]
    np.testing.assert_array_equal(
        extract_log_mel(audio), extract_log_mel(cropped)
    )


def test_extract_does_not_per_clip_normalise_loudness():
    # 0.05 -> 0.005 is exactly -20 dB, so the fixed dB scale must shift every
    # unclamped bin by 20/100 = 0.2.  A per-clip normaliser would erase this.
    loud = extract_log_mel(_tone(440.0, 0.05))
    quiet = extract_log_mel(_tone(440.0, 0.005))

    assert loud.max() > quiet.max()
    # A quiet clip must not be rescaled to fill [0, 1].
    assert quiet.max() < 0.8

    mask = (loud < 0.999) & (quiet > 0.001)
    assert mask.sum() > 20
    np.testing.assert_allclose(loud[mask] - quiet[mask], 0.2, atol=1e-4)


def test_extract_tiny_audio_clamps_to_db_floor():
    out = extract_log_mel(_tone(440.0, 1e-9))
    np.testing.assert_array_equal(out, 0.0)


def test_extract_loud_audio_clamps_to_zero_db():
    out = extract_log_mel(_tone(440.0, 4.0))
    assert out.max() == pytest.approx(1.0)
    assert out.min() >= 0.0


def test_extract_int16_matches_float():
    # Broadband noise avoids deep spectral nulls where the int16 quantisation
    # floor legitimately sits above the float -100 dB clamp.
    audio = _rng_audio(seed=11, amp=0.1)
    pcm = np.round(audio * 32768.0).astype(np.int16)
    np.testing.assert_allclose(
        extract_log_mel(pcm), extract_log_mel(audio), rtol=0.0, atol=2e-4
    )


def test_extract_python_list_of_ints_treated_as_16_bit_pcm():
    audio = (_tone(700.0, 0.25) * 10000.0).astype(int).tolist()
    np.testing.assert_array_equal(
        extract_log_mel(audio),
        extract_log_mel(np.asarray(audio, dtype=np.int16)),
    )


def test_extract_python_list_of_floats():
    audio = _tone(700.0, 0.25).tolist()
    np.testing.assert_array_equal(
        extract_log_mel(audio), extract_log_mel(np.asarray(audio))
    )


def test_extract_rejects_non_1d_audio():
    with pytest.raises(ValueError):
        extract_log_mel(np.zeros((2, 1000)))


def test_extract_rejects_complex_audio():
    with pytest.raises(TypeError):
        extract_log_mel(np.zeros(WINDOW_SAMPLES, dtype=np.complex128))


def test_extract_does_not_modify_input():
    audio = _rng_audio(seed=5)
    before = audio.copy()
    extract_log_mel(audio)
    np.testing.assert_array_equal(audio, before)


def test_extract_is_deterministic():
    audio = _rng_audio(seed=6)
    np.testing.assert_array_equal(
        extract_log_mel(audio), extract_log_mel(audio)
    )


@pytest.mark.parametrize("freq", [500.0, 1000.0, 3000.0])
def test_extract_dominant_band_tracks_tone_frequency(freq):
    filterbank = build_mel_filterbank()
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT_BINS)
    centres = (filterbank * fft_freqs).sum(axis=1) / filterbank.sum(axis=1)
    expected_band = int(np.argmin(np.abs(centres - freq)))

    out = extract_log_mel(_tone(freq, 0.01))
    assert int(np.argmax(out.mean(axis=0))) == expected_band


# ---------------------------------------------------------------------------
# Sliding windows
# ---------------------------------------------------------------------------
def test_sliding_short_audio_returns_one_centred_window():
    audio = np.arange(4000, dtype=np.float32)
    windows = extract_sliding_windows(audio)
    assert len(windows) == 1
    window = windows[0]
    assert window.dtype == np.float32
    assert window.shape == (WINDOW_SAMPLES,)
    total = WINDOW_SAMPLES - audio.size
    left = total // 2
    np.testing.assert_array_equal(window[:left], 0.0)
    np.testing.assert_array_equal(window[left:left + audio.size], audio)
    np.testing.assert_array_equal(window[left + audio.size:], 0.0)


def test_sliding_empty_audio_returns_one_zero_window():
    windows = extract_sliding_windows(np.array([], dtype=np.float32))
    assert len(windows) == 1
    np.testing.assert_array_equal(windows[0], 0.0)


def test_sliding_exact_window_is_unchanged():
    audio = _rng_audio(seed=7)
    windows = extract_sliding_windows(audio)
    assert len(windows) == 1
    np.testing.assert_array_equal(windows[0], audio)


@pytest.mark.parametrize(
    ("n", "hop", "expected"),
    [
        (WINDOW_SAMPLES, 1600, 1),
        (WINDOW_SAMPLES + 1, 1600, 1),
        (WINDOW_SAMPLES + 1600, 1600, 2),
        (22400, 1600, 3),
        (25000, 1600, 4),
        (48000, 1600, 19),
        (30000, 800, 14),
        (WINDOW_SAMPLES, 400, 1),
    ],
)
def test_sliding_window_counts_on_fixed_grid(n, hop, expected):
    audio = np.arange(n, dtype=np.float64)
    windows = extract_sliding_windows(audio, hop_samples=hop)
    assert len(windows) == expected
    assert expected == 1 + (n - WINDOW_SAMPLES) // hop
    starts = [int(window[0]) for window in windows]
    assert starts == list(range(0, n - WINDOW_SAMPLES + 1, hop))


def test_sliding_drops_incomplete_tail():
    # 1000 leftover samples are shorter than a window and are not returned.
    audio = np.arange(WINDOW_SAMPLES + 1000, dtype=np.float64)
    windows = extract_sliding_windows(audio)
    assert len(windows) == 1
    assert int(windows[0][0]) == 0


def test_sliding_returns_independent_copies():
    audio = np.ones(WINDOW_SAMPLES + 1600, dtype=np.float32)
    windows = extract_sliding_windows(audio)
    assert len(windows) == 2
    windows[0][0] = 99.0
    windows[1][0] = 42.0
    assert audio[0] == 1.0
    assert audio[1600] == 1.0
    assert windows[0][0] == 99.0
    assert windows[1][0] == 42.0


def test_sliding_preserves_int16_dtype():
    audio = np.arange(1000, dtype=np.int16)
    windows = extract_sliding_windows(audio)
    assert windows[0].dtype == np.int16
    assert windows[0][0] == 0


@pytest.mark.parametrize("bad_hop", [0, -160, -1])
def test_sliding_rejects_non_positive_hop(bad_hop):
    with pytest.raises(ValueError):
        extract_sliding_windows(np.zeros(WINDOW_SAMPLES), hop_samples=bad_hop)


@pytest.mark.parametrize("bad_hop", [1.5, 1600.0, "1600", True, None])
def test_sliding_rejects_non_integer_hop(bad_hop):
    with pytest.raises(TypeError):
        extract_sliding_windows(
            np.zeros(WINDOW_SAMPLES), hop_samples=bad_hop
        )


def test_sliding_rejects_non_1d_audio():
    with pytest.raises(ValueError):
        extract_sliding_windows(np.zeros((2, 1000)))


# ---------------------------------------------------------------------------
# Lookup table export
# ---------------------------------------------------------------------------
def test_save_csv_round_trip(tmp_path):
    path = tmp_path / "mel.csv"
    returned = save_filterbank_table(path)
    assert returned == os.fspath(path)
    loaded = np.loadtxt(path, delimiter=",")
    np.testing.assert_allclose(loaded, build_mel_filterbank(), atol=1e-8)
    assert loaded.shape == (N_MELS, N_FFT_BINS)
    text = path.read_text(encoding="utf-8")
    assert "# sr=16000" in text
    assert "n_mels=40" in text


def test_save_npy_round_trip(tmp_path):
    path = tmp_path / "mel.npy"
    save_filterbank_table(path)
    loaded = np.load(path)
    np.testing.assert_array_equal(loaded, build_mel_filterbank())


def test_save_json_round_trip(tmp_path):
    path = tmp_path / "mel.json"
    save_filterbank_table(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["sample_rate"] == SAMPLE_RATE
    assert payload["n_fft"] == N_FFT
    assert payload["n_mels"] == N_MELS
    assert payload["shape"] == [N_MELS, N_FFT_BINS]
    loaded = np.asarray(payload["filterbank"], dtype=np.float32)
    np.testing.assert_array_equal(loaded, build_mel_filterbank())


def test_save_c_header_is_valid_table(tmp_path):
    path = tmp_path / "mel_filterbank.h"
    save_filterbank_table(path)
    text = path.read_text(encoding="utf-8")
    assert "#pragma once" in text
    assert "static const float MEL_FILTERBANK[40][201]" in text
    assert "#define MEL_SAMPLE_RATE 16000" in text
    assert "#define MEL_N_MELS 40" in text
    assert "#define MEL_N_BINS 201" in text
    # 40 row initialisers + the enclosing array initialiser.
    assert text.count("{") == N_MELS + 1
    assert text.count("}") == N_MELS + 1
    assert "0.0f" in text


def test_save_unknown_extension_defaults_to_csv(tmp_path):
    path = tmp_path / "mel_table.dat"
    save_filterbank_table(path)
    loaded = np.loadtxt(path, delimiter=",")
    assert loaded.shape == (N_MELS, N_FFT_BINS)
    np.testing.assert_allclose(loaded, build_mel_filterbank(), atol=1e-8)


def test_save_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "deeper" / "mel.npy"
    save_filterbank_table(path)
    assert path.exists()
    assert np.load(path).shape == (N_MELS, N_FFT_BINS)


def test_saved_table_is_deterministic(tmp_path):
    first = tmp_path / "one.csv"
    second = tmp_path / "two.csv"
    save_filterbank_table(first)
    save_filterbank_table(second)
    assert first.read_bytes() == second.read_bytes()
