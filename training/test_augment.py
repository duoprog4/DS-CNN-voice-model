#!/usr/bin/env python3
"""Tests for ``training/augment.py``.

Run with::

    python -m pytest training/test_augment.py -q
"""

from __future__ import annotations

import numpy as np
import pytest

from training.augment import (
    AugmentPipeline,
    mix_noise,
    pitch_shift,
    random_gain,
    spec_augment,
    speed_perturb,
    time_shift,
)

SAMPLE_RATE = 16000


class FixedRng:
    """Minimal RNG stub returning fixed values for uniform/integers."""

    def __init__(self, value):
        self.value = value

    def uniform(self, low, high):
        return self.value

    def integers(self, low, high):
        return int(self.value)

    def random(self):
        return float(self.value)


def tone(freq=220.0, seconds=0.5, amp=0.5, sample_rate=SAMPLE_RATE):
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def dominant_freq(signal, sample_rate=SAMPLE_RATE):
    signal = np.asarray(signal, dtype=np.float64)
    window = np.hanning(signal.size)
    spectrum = np.abs(np.fft.rfft(signal * window))
    freqs = np.fft.rfftfreq(signal.size, 1.0 / sample_rate)
    return float(freqs[np.argmax(spectrum)])


def rms(signal):
    signal = np.asarray(signal, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(signal))))


# ---------------------------------------------------------------------------
# random_gain
# ---------------------------------------------------------------------------


def test_gain_zero_db_is_identity():
    audio = tone()
    out = random_gain(audio, 0.0, 0.0, rng=FixedRng(0.0))
    assert out.dtype == np.float32
    assert out.shape == audio.shape
    np.testing.assert_array_equal(out, audio)


def test_gain_positive_scales_amplitude():
    audio = tone(amp=0.1)
    out = random_gain(
        audio,
        6.020599913279624,
        6.020599913279624,
        rng=FixedRng(6.020599913279624),
    )
    np.testing.assert_allclose(out, audio * 2.0, rtol=1e-6, atol=1e-7)


def test_gain_negative_attenuates():
    audio = tone(amp=0.5)
    out = random_gain(audio, -20.0, -20.0, rng=FixedRng(-20.0))
    np.testing.assert_allclose(out, audio * 0.1, rtol=1e-6, atol=1e-7)


def test_gain_clips_to_unit_range():
    audio = np.ones(1000, dtype=np.float32)
    out = random_gain(audio, 10.0, 10.0, rng=FixedRng(10.0))
    assert out.max() == pytest.approx(1.0)
    assert np.all(out <= 1.0)


def test_gain_does_not_mutate_input():
    audio = tone()
    before = audio.copy()
    random_gain(audio, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(audio, before)


def test_gain_uses_requested_range():
    audio = np.ones(100, dtype=np.float32) * 0.1
    out = random_gain(audio, 0.0, 3.0, rng=FixedRng(3.0))
    np.testing.assert_allclose(out, audio * 10.0 ** (3.0 / 20.0), rtol=1e-6)


def test_gain_invalid_range_raises():
    audio = tone()
    with pytest.raises(ValueError):
        random_gain(audio, 10.0, -10.0)
    with pytest.raises(ValueError):
        random_gain(audio, np.nan, 0.0)


def test_gain_empty_input():
    out = random_gain(np.array([], dtype=np.float32))
    assert out.size == 0
    assert out.dtype == np.float32


# ---------------------------------------------------------------------------
# mix_noise
# ---------------------------------------------------------------------------


def test_mix_noise_achieves_requested_snr():
    audio = tone(freq=200.0, amp=0.05)
    noise = tone(freq=1000.0, amp=0.05)
    out = mix_noise(audio, noise, 10.0, 10.0, rng=FixedRng(10.0))

    added = out.astype(np.float64) - audio.astype(np.float64)
    measured = 20.0 * np.log10(rms(audio) / rms(added))
    assert measured == pytest.approx(10.0, abs=0.2)
    assert out.shape == audio.shape
    assert out.dtype == np.float32


@pytest.mark.parametrize("snr", [5.0, 12.5, 20.0])
def test_mix_noise_snr_values(snr):
    audio = tone(freq=300.0, amp=0.05)
    noise = tone(freq=700.0, amp=0.02)
    out = mix_noise(audio, noise, snr, snr, rng=FixedRng(snr))
    added = out.astype(np.float64) - audio.astype(np.float64)
    measured = 20.0 * np.log10(rms(audio) / rms(added))
    assert measured == pytest.approx(snr, abs=0.2)


def test_mix_noise_tiles_short_noise():
    audio = tone(amp=0.05)
    noise = tone(freq=500.0, amp=0.05, seconds=0.02)
    out = mix_noise(audio, noise, 10.0, 10.0, rng=FixedRng(10.0))
    assert out.shape == audio.shape
    added = out.astype(np.float64) - audio.astype(np.float64)
    assert rms(added) > 0.0
    measured = 20.0 * np.log10(rms(audio) / rms(added))
    assert measured == pytest.approx(10.0, abs=0.2)


def test_mix_noise_crops_long_noise():
    audio = tone(amp=0.05)
    noise = tone(freq=440.0, amp=0.05, seconds=3.0)
    out = mix_noise(audio, noise, 10.0, 10.0, rng=np.random.default_rng(3))
    assert out.shape == audio.shape
    assert np.all(np.isfinite(out))


def test_mix_noise_silent_audio_unchanged():
    audio = np.zeros(4000, dtype=np.float32)
    out = mix_noise(audio, tone(), rng=np.random.default_rng(0))
    np.testing.assert_array_equal(out, audio)


def test_mix_noise_silent_noise_unchanged():
    audio = tone()
    silence = np.zeros(4000, dtype=np.float32)
    out = mix_noise(audio, silence, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(out, audio)


def test_mix_noise_empty_noise_unchanged():
    audio = tone()
    out = mix_noise(audio, np.array([], dtype=np.float32), rng=FixedRng(0.0))
    np.testing.assert_array_equal(out, audio)


def test_mix_noise_clips_to_unit_range():
    audio = np.full(2000, 0.9, dtype=np.float32)
    noise = np.full(2000, 0.9, dtype=np.float32)
    out = mix_noise(audio, noise, 5.0, 5.0, rng=FixedRng(5.0))
    assert out.min() >= -1.0
    assert out.max() <= 1.0


def test_mix_noise_does_not_mutate_inputs():
    audio = tone(amp=0.05)
    noise = tone(freq=900.0)
    audio_before, noise_before = audio.copy(), noise.copy()
    mix_noise(audio, noise, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(audio, audio_before)
    np.testing.assert_array_equal(noise, noise_before)


def test_mix_noise_deterministic():
    audio = tone(amp=0.05)
    noise = tone(freq=900.0, seconds=2.0)
    a = mix_noise(audio, noise, rng=np.random.default_rng(42))
    b = mix_noise(audio, noise, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)


def test_mix_noise_invalid_range_raises():
    audio = tone()
    with pytest.raises(ValueError):
        mix_noise(audio, tone(), 20.0, 5.0)


# ---------------------------------------------------------------------------
# speed_perturb
# ---------------------------------------------------------------------------


def test_speed_identity():
    audio = tone()
    out = speed_perturb(audio, 1.0, 1.0, rng=FixedRng(1.0))
    np.testing.assert_array_equal(out, audio)


def test_speed_up_shortens_and_raises_pitch():
    audio = tone(freq=200.0, seconds=1.0)
    out = speed_perturb(audio, 1.1, 1.1, rng=FixedRng(1.1))
    assert len(out) == pytest.approx(len(audio) / 1.1, abs=2)
    assert dominant_freq(out) == pytest.approx(220.0, abs=4.0)
    assert out.dtype == np.float32


def test_speed_down_lengthens_and_lowers_pitch():
    audio = tone(freq=200.0, seconds=1.0)
    out = speed_perturb(audio, 0.9, 0.9, rng=FixedRng(0.9))
    assert len(out) == pytest.approx(len(audio) / 0.9, abs=2)
    assert dominant_freq(out) == pytest.approx(180.0, abs=4.0)


def test_speed_does_not_mutate_input():
    audio = tone()
    before = audio.copy()
    speed_perturb(audio, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(audio, before)


def test_speed_deterministic():
    audio = tone()
    a = speed_perturb(audio, rng=np.random.default_rng(7))
    b = speed_perturb(audio, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_speed_invalid_rates_raise():
    audio = tone()
    with pytest.raises(ValueError):
        speed_perturb(audio, 1.1, 0.9)
    with pytest.raises(ValueError):
        speed_perturb(audio, 0.0, 1.0)
    with pytest.raises(ValueError):
        speed_perturb(audio, -1.0, 1.0)


def test_speed_empty_input():
    out = speed_perturb(np.array([], dtype=np.float32))
    assert out.size == 0


# ---------------------------------------------------------------------------
# pitch_shift
# ---------------------------------------------------------------------------


def test_pitch_zero_semitones_is_identity():
    audio = tone()
    out = pitch_shift(audio, 0.0, 0.0, rng=FixedRng(0.0))
    np.testing.assert_array_equal(out, audio)


@pytest.mark.parametrize("semitones", [-2.0, -1.0, 0.5, 2.0])
def test_pitch_preserves_length_and_dtype(semitones):
    audio = tone(seconds=0.75)
    out = pitch_shift(audio, semitones, semitones, rng=FixedRng(semitones))
    assert out.shape == audio.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert np.max(np.abs(out)) <= 1.0


@pytest.mark.parametrize(
    "semitones, expected",
    [(12.0, 440.0), (-12.0, 110.0), (2.0, 246.94), (-2.0, 195.96)],
)
def test_pitch_shifts_sine_frequency(semitones, expected):
    audio = tone(freq=220.0, seconds=1.0)
    out = pitch_shift(audio, semitones, semitones, rng=FixedRng(semitones))
    assert dominant_freq(out) == pytest.approx(expected, abs=5.0)


def test_pitch_short_input():
    audio = tone(seconds=0.01)  # shorter than the WSOLA analysis frame
    out = pitch_shift(audio, 2.0, 2.0, rng=FixedRng(2.0))
    assert out.shape == audio.shape
    assert np.all(np.isfinite(out))


def test_pitch_does_not_mutate_input():
    audio = tone()
    before = audio.copy()
    pitch_shift(audio, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(audio, before)


def test_pitch_deterministic():
    audio = tone()
    a = pitch_shift(audio, rng=np.random.default_rng(11))
    b = pitch_shift(audio, rng=np.random.default_rng(11))
    np.testing.assert_array_equal(a, b)


def test_pitch_invalid_range_raises():
    audio = tone()
    with pytest.raises(ValueError):
        pitch_shift(audio, 2.0, -2.0)


def test_pitch_empty_input():
    out = pitch_shift(np.array([], dtype=np.float32))
    assert out.size == 0


# ---------------------------------------------------------------------------
# time_shift
# ---------------------------------------------------------------------------


def test_time_shift_zero_is_identity():
    audio = tone()
    out = time_shift(audio, max_shift_ms=0.0, rng=FixedRng(0.0))
    np.testing.assert_array_equal(out, audio)


def test_time_shift_positive_pads_front():
    audio = tone()
    out = time_shift(audio, 200.0, SAMPLE_RATE, rng=FixedRng(200.0))
    shift = int(200 * SAMPLE_RATE / 1000)
    assert out.shape == audio.shape
    np.testing.assert_array_equal(out[:shift], np.zeros(shift, dtype=np.float32))
    np.testing.assert_array_equal(out[shift:], audio[:-shift])


def test_time_shift_negative_pads_end():
    audio = tone()
    out = time_shift(audio, 200.0, SAMPLE_RATE, rng=FixedRng(-200.0))
    shift = int(200 * SAMPLE_RATE / 1000)
    np.testing.assert_array_equal(out[: -shift], audio[shift:])
    np.testing.assert_array_equal(out[-shift:], np.zeros(shift, dtype=np.float32))


def test_time_shift_respects_sample_rate():
    audio = tone(seconds=1.0)
    out = time_shift(audio, 100.0, 8000, rng=FixedRng(100.0))
    shift = int(100 * 8000 / 1000)
    np.testing.assert_array_equal(out[:shift], np.zeros(shift, dtype=np.float32))
    np.testing.assert_array_equal(out[shift:], audio[:-shift])


def test_time_shift_clamps_oversized_shift():
    audio = tone(seconds=0.1)
    out = time_shift(audio, 10000.0, SAMPLE_RATE, rng=FixedRng(10000.0))
    assert out.shape == audio.shape
    assert np.all(out == 0.0)


def test_time_shift_deterministic_and_informative():
    audio = tone()
    a = time_shift(audio, rng=np.random.default_rng(5))
    b = time_shift(audio, rng=np.random.default_rng(5))
    c = time_shift(audio, rng=np.random.default_rng(6))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_time_shift_does_not_mutate_input():
    audio = tone()
    before = audio.copy()
    time_shift(audio, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(audio, before)


def test_time_shift_invalid_args_raise():
    audio = tone()
    with pytest.raises(ValueError):
        time_shift(audio, max_shift_ms=-1.0)
    with pytest.raises(ValueError):
        time_shift(audio, sample_rate=0)


# ---------------------------------------------------------------------------
# spec_augment
# ---------------------------------------------------------------------------


def _mel():
    return np.ones((120, 40), dtype=np.float32)


def _zero_runs(mask):
    runs = []
    start = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def test_spec_augment_shape_dtype_and_range():
    mel = np.linspace(0.0, 1.0, 120 * 40, dtype=np.float32).reshape(120, 40)
    out = spec_augment(mel, rng=np.random.default_rng(0))
    assert out.shape == (120, 40)
    assert out.dtype == np.float32
    assert np.all((out == 0.0) | (out == mel))


def test_spec_augment_only_masks_full_rows_and_columns():
    mel = _mel()
    out = spec_augment(mel, rng=np.random.default_rng(1))

    zero_cols = np.all(out == 0.0, axis=0)
    zero_rows = np.all(out == 0.0, axis=1)
    assert zero_cols.any()
    assert zero_rows.any()

    # Every changed cell lies in a fully masked row or column.
    changed = out != mel
    assert np.all(changed[:, zero_cols])
    assert np.all(changed[zero_rows, :])


@pytest.mark.parametrize("seed", range(15))
def test_spec_augment_mask_counts_and_widths(seed):
    mel = _mel()
    out = spec_augment(
        mel,
        max_freq_masks=2,
        max_freq_width=8,
        max_time_masks=2,
        max_time_width=15,
        rng=np.random.default_rng(seed),
    )
    col_runs = _zero_runs(np.all(out == 0.0, axis=0))
    row_runs = _zero_runs(np.all(out == 0.0, axis=1))

    assert 1 <= len(col_runs) <= 2
    assert 1 <= len(row_runs) <= 2
    # Adjacent masks may merge, so validate total masked extent; the
    # single-mask test below pins down the per-mask width limit.
    assert sum(end - start for start, end in col_runs) <= 2 * 8
    assert sum(end - start for start, end in row_runs) <= 2 * 15


def test_spec_augment_single_mask_each_axis():
    out = spec_augment(
        _mel(),
        max_freq_masks=1,
        max_freq_width=4,
        max_time_masks=1,
        max_time_width=5,
        rng=np.random.default_rng(9),
    )
    col_runs = _zero_runs(np.all(out == 0.0, axis=0))
    row_runs = _zero_runs(np.all(out == 0.0, axis=1))
    assert len(col_runs) == 1
    assert len(row_runs) == 1
    assert col_runs[0][1] - col_runs[0][0] <= 4
    assert row_runs[0][1] - row_runs[0][0] <= 5


def test_spec_augment_no_masks_when_maxima_zero():
    mel = _mel()
    out = spec_augment(
        mel,
        max_freq_masks=0,
        max_time_masks=0,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(out, mel)


def test_spec_augment_zero_width_keeps_input():
    mel = _mel()
    out = spec_augment(
        mel,
        max_freq_width=0,
        max_time_width=0,
        rng=np.random.default_rng(0),
    )
    np.testing.assert_array_equal(out, mel)


def test_spec_augment_does_not_mutate_input():
    mel = np.random.default_rng(0).random((120, 40)).astype(np.float32)
    before = mel.copy()
    spec_augment(mel, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(mel, before)


def test_spec_augment_deterministic():
    mel = _mel()
    a = spec_augment(mel, rng=np.random.default_rng(21))
    b = spec_augment(mel, rng=np.random.default_rng(21))
    np.testing.assert_array_equal(a, b)


def test_spec_augment_preserves_integer_dtype():
    mel = np.ones((120, 40), dtype=np.int16)
    out = spec_augment(mel, rng=np.random.default_rng(0))
    assert out.dtype == np.int16
    assert np.all((out == 0) | (out == 1))


@pytest.mark.parametrize(
    "shape",
    [(119, 40), (120, 39), (121, 40), (40, 120), (120, 40, 1), (120 * 40,)],
)
def test_spec_augment_rejects_wrong_shape(shape):
    with pytest.raises(ValueError):
        spec_augment(np.zeros(shape, dtype=np.float32))


def test_spec_augment_rejects_negative_limits():
    with pytest.raises(ValueError):
        spec_augment(_mel(), max_freq_masks=-1)


# ---------------------------------------------------------------------------
# AugmentPipeline
# ---------------------------------------------------------------------------


def test_pipeline_disabled_audio_is_exact_noop():
    audio = tone()
    pipe = AugmentPipeline(enabled=False)
    out = pipe.apply_audio(
        audio, noise_pool=[tone(freq=1000.0)], rng=np.random.default_rng(0)
    )
    np.testing.assert_array_equal(out, audio)
    assert out is not audio


def test_pipeline_disabled_spec_is_exact_noop():
    mel = np.random.default_rng(0).random((120, 40)).astype(np.float32)
    pipe = AugmentPipeline(enabled=False)
    out = pipe.apply_spec(mel, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(out, mel)
    assert out is not mel


def test_pipeline_disabled_does_not_mutate_input():
    audio = tone()
    mel = _mel()
    before_audio, before_mel = audio.copy(), mel.copy()
    pipe = AugmentPipeline(enabled=False)
    pipe.apply_audio(audio, rng=np.random.default_rng(0))
    pipe.apply_spec(mel, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(audio, before_audio)
    np.testing.assert_array_equal(mel, before_mel)


def test_pipeline_all_probabilities_zero_is_noop():
    audio = tone()
    mel = _mel()
    pipe = AugmentPipeline(
        p_gain=0.0,
        p_noise=0.0,
        p_speed=0.0,
        p_pitch=0.0,
        p_time_shift=0.0,
        p_spec=0.0,
    )
    np.testing.assert_array_equal(
        pipe.apply_audio(audio, noise_pool=[tone()], rng=np.random.default_rng(0)),
        audio,
    )
    np.testing.assert_array_equal(pipe.apply_spec(mel, rng=np.random.default_rng(0)), mel)


def test_pipeline_audio_invariants_with_all_stages():
    audio = tone(seconds=1.2, amp=0.2)
    noise_pool = [tone(freq=800.0, seconds=0.3), tone(freq=1500.0, seconds=2.0)]
    pipe = AugmentPipeline(
        sample_rate=SAMPLE_RATE,
        p_gain=1.0,
        p_noise=1.0,
        p_speed=1.0,
        p_pitch=1.0,
        p_time_shift=1.0,
    )
    out = pipe.apply_audio(audio, noise_pool=noise_pool, rng=np.random.default_rng(2))
    assert out.shape == audio.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert out.min() >= -1.0
    assert out.max() <= 1.0
    assert not np.array_equal(out, audio)


def test_pipeline_speed_and_pitch_keep_window_length():
    audio = tone(seconds=0.8)
    pipe = AugmentPipeline(
        p_gain=0.0,
        p_noise=0.0,
        p_speed=1.0,
        p_pitch=1.0,
        p_time_shift=0.0,
        speed_range=(1.1, 1.1),
        pitch_range=(2.0, 2.0),
    )
    out = pipe.apply_audio(audio, rng=FixedRng(1.0))
    assert out.shape == audio.shape


def test_pipeline_audio_deterministic():
    audio = tone(amp=0.1)
    noise_pool = [tone(freq=1000.0)]
    pipe = AugmentPipeline(p_gain=0.5, p_noise=0.5, p_speed=0.5, p_pitch=0.5)
    a = pipe.apply_audio(audio, noise_pool=noise_pool, rng=np.random.default_rng(3))
    b = pipe.apply_audio(audio, noise_pool=noise_pool, rng=np.random.default_rng(3))
    np.testing.assert_array_equal(a, b)


def test_pipeline_spec_invariants():
    mel = np.ones((120, 40), dtype=np.float32)
    pipe = AugmentPipeline(p_spec=1.0)
    out = pipe.apply_spec(mel, rng=np.random.default_rng(0))
    assert out.shape == (120, 40)
    assert out.dtype == np.float32
    assert not np.array_equal(out, mel)
    assert np.all((out == 0.0) | (out == 1.0))
    assert np.all(out == 0.0, axis=1).any()
    assert np.all(out == 0.0, axis=0).any()


def test_pipeline_spec_probability_zero():
    mel = _mel()
    pipe = AugmentPipeline(p_spec=0.0)
    out = pipe.apply_spec(mel, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(out, mel)


def test_pipeline_empty_audio():
    pipe = AugmentPipeline()
    out = pipe.apply_audio(np.array([], dtype=np.float32), rng=np.random.default_rng(0))
    assert out.size == 0
    assert out.dtype == np.float32


def test_pipeline_rejects_invalid_probability():
    with pytest.raises(ValueError):
        AugmentPipeline(p_gain=1.5)
    with pytest.raises(ValueError):
        AugmentPipeline(p_spec=-0.1)


def test_pipeline_rejects_invalid_ranges():
    with pytest.raises(ValueError):
        AugmentPipeline(gain_db=(10.0, -10.0))
    with pytest.raises(ValueError):
        AugmentPipeline(snr_db=(20.0, 5.0))
    with pytest.raises(ValueError):
        AugmentPipeline(speed_range=(1.1, 0.9))
    with pytest.raises(ValueError):
        AugmentPipeline(pitch_range=(2.0, -2.0))


def test_all_audio_augmentations_reject_multichannel():
    stereo = np.zeros((100, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        random_gain(stereo)
    with pytest.raises(ValueError):
        mix_noise(stereo, tone())
    with pytest.raises(ValueError):
        speed_perturb(stereo)
    with pytest.raises(ValueError):
        pitch_shift(stereo)
    with pytest.raises(ValueError):
        time_shift(stereo)
