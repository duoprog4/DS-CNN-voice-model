"""Training-only audio and spectrogram augmentation.

Audio is mono ``float32`` in ``[-1.0, 1.0]`` (16 kHz by default for this
project).  Spectrograms are ``(120, 40)`` log-mel arrays.

Every function is pure: inputs are never mutated, and an optional
``numpy.random.Generator`` makes results reproducible.  These augmentations
must only be used on the training split -- never on validation or test data.

The pitch shifter is implemented with ``scipy`` only: rational resampling
followed by WSOLA time-stretching (no librosa dependency).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

_EPS = 1e-8
_SPEC_SHAPE = (120, 40)


def _as_audio(audio: np.ndarray, name: str = "audio") -> np.ndarray:
    """Return *audio* as a 1-D float32 array without copying when possible."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr


def _rng(rng: np.random.Generator | None) -> np.random.Generator:
    return np.random.default_rng() if rng is None else rng


def _check_range(lo: float, hi: float, name: str) -> None:
    if not np.isfinite(lo) or not np.isfinite(hi):
        raise ValueError(f"{name} bounds must be finite")
    if lo > hi:
        raise ValueError(f"{name}: min must be <= max (got {lo} > {hi})")


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


def _fit_length(audio: np.ndarray, length: int) -> np.ndarray:
    """Center-crop or zero-pad *audio* to exactly *length* samples."""
    if audio.size == length:
        return audio
    if audio.size > length:
        start = (audio.size - length) // 2
        return audio[start : start + length]
    return np.pad(audio, (0, length - audio.size))


def _rational_resample(audio: np.ndarray, ratio: float) -> np.ndarray:
    """Resample so that the length is multiplied by ``1 / ratio``.

    Frequencies are therefore scaled by *ratio* (``ratio > 1`` raises pitch
    and shortens the signal).
    """
    frac = Fraction(float(ratio)).limit_denominator(200)
    return resample_poly(audio, frac.denominator, frac.numerator)


# ---------------------------------------------------------------------------
# Waveform augmentations
# ---------------------------------------------------------------------------


def random_gain(
    audio: np.ndarray,
    min_db: float = -20.0,
    max_db: float = 10.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply a random gain (in dB), clipping the result to ``[-1, 1]``."""
    _check_range(min_db, max_db, "gain")
    x = _as_audio(audio)
    if x.size == 0:
        return x.copy()
    db = float(_rng(rng).uniform(min_db, max_db))
    y = x.astype(np.float64) * (10.0 ** (db / 20.0))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def mix_noise(
    audio: np.ndarray,
    noise: np.ndarray,
    snr_min_db: float = 5.0,
    snr_max_db: float = 20.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add *noise* at a random SNR relative to the RMS of *audio*.

    Long noise is randomly cropped; short noise is tiled to the signal length.
    Silent input or silent noise is returned unchanged.
    """
    _check_range(snr_min_db, snr_max_db, "snr")
    x = _as_audio(audio)
    n = _as_audio(noise, "noise")
    if x.size == 0:
        return x.copy()
    if n.size == 0:
        return x.copy()

    signal_rms = _rms(x)
    if signal_rms < _EPS:
        return x.copy()

    rng = _rng(rng)
    if n.size > x.size:
        start = int(rng.integers(0, n.size - x.size + 1))
        segment = n[start : start + x.size]
    elif n.size < x.size:
        reps = int(np.ceil(x.size / n.size))
        segment = np.tile(n, reps)[: x.size]
    else:
        segment = n

    noise_rms = _rms(segment)
    if noise_rms < _EPS:
        return x.copy()

    snr_db = float(rng.uniform(snr_min_db, snr_max_db))
    target_rms = signal_rms / (10.0 ** (snr_db / 20.0))
    scaled = segment.astype(np.float64) * (target_rms / noise_rms)
    y = x.astype(np.float64) + scaled
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def speed_perturb(
    audio: np.ndarray,
    min_rate: float = 0.9,
    max_rate: float = 1.1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Change speaking rate by a random factor (also shifts pitch).

    ``rate > 1`` is faster and shorter; ``rate < 1`` is slower and longer.
    The returned length is therefore *not* fixed -- callers that need a fixed
    window (see :class:`AugmentPipeline`) crop/pad afterwards.
    """
    if min_rate <= 0 or max_rate <= 0:
        raise ValueError("speed perturbation rates must be positive")
    _check_range(min_rate, max_rate, "speed rate")
    x = _as_audio(audio)
    if x.size == 0:
        return x.copy()

    rate = float(_rng(rng).uniform(min_rate, max_rate))
    if abs(rate - 1.0) < 1e-6:
        return x.copy()
    y = _rational_resample(x, rate)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def _time_stretch(
    audio: np.ndarray,
    rate: float,
    frame_size: int = 512,
    tolerance: int = 64,
) -> np.ndarray:
    """WSOLA time-stretch: output length is ``len(audio) * rate``.

    Pitch is preserved.  A short cross-correlation search keeps successive
    frames phase-aligned, which is enough quality for augmentation.
    """
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0 or abs(rate - 1.0) < 1e-9:
        return x.copy()

    frame = int(frame_size)
    if x.size < frame:
        x = np.pad(x, (0, frame - x.size))

    hop = frame // 2
    analysis_hop = max(1, round(hop / rate))
    tolerance = max(1, min(int(tolerance), hop))
    out_len = max(frame, round(x.size * rate))
    n_frames = int(np.ceil(out_len / hop)) + 1

    window = np.hanning(frame)
    overlap = frame - hop
    max_pos = x.size - frame
    out = np.zeros(out_len + hop + frame + tolerance)
    weight = np.zeros_like(out)

    prev_pos = 0
    for i in range(n_frames):
        nominal = i * analysis_hop
        if i == 0:
            pos = 0
        elif nominal > max_pos:
            pos = max(0, max_pos)
        else:
            lo = max(0, nominal - tolerance)
            hi = min(max_pos, nominal + tolerance)
            if hi <= lo:
                pos = min(max(nominal, 0), max_pos)
            else:
                # Match the natural continuation of the previous frame.
                cont = x[prev_pos + hop : prev_pos + hop + overlap]
                if cont.size < overlap:
                    cont = np.pad(cont, (0, overlap - cont.size))
                haystack = x[lo : hi + frame]
                scores = np.correlate(haystack, cont, mode="valid")
                pos = lo + int(np.argmax(scores))

        segment = x[pos : pos + frame]
        if segment.size < frame:
            segment = np.pad(segment, (0, frame - segment.size))

        start = i * hop
        out[start : start + frame] += segment * window
        weight[start : start + frame] += window
        prev_pos = pos

    stretched = out[hop : hop + out_len]
    norm = np.maximum(weight[hop : hop + out_len], 1e-3)
    return stretched / norm


def pitch_shift(
    audio: np.ndarray,
    min_semitones: float = -2.0,
    max_semitones: float = 2.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Shift pitch by a random number of semitones, preserving duration."""
    _check_range(min_semitones, max_semitones, "pitch shift")
    x = _as_audio(audio)
    if x.size == 0:
        return x.copy()

    semitones = float(_rng(rng).uniform(min_semitones, max_semitones))
    if abs(semitones) < 1e-9:
        return x.copy()

    factor = 2.0 ** (semitones / 12.0)
    frac = Fraction(factor).limit_denominator(200)
    # resample_poly(x, up, down) scales pitch by down/up and length by up/down.
    resampled = resample_poly(x, frac.denominator, frac.numerator)
    pitch_factor = frac.numerator / frac.denominator
    stretched = _time_stretch(resampled, pitch_factor)
    y = _fit_length(stretched, x.size)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def time_shift(
    audio: np.ndarray,
    max_shift_ms: float = 200.0,
    sample_rate: int = 16000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Shift the waveform within its window, zero-filling the gap.

    The shift is uniform in ``[-max_shift_ms, +max_shift_ms]`` and the output
    length is unchanged (no wrap-around).
    """
    if max_shift_ms < 0:
        raise ValueError("max_shift_ms must be non-negative")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    x = _as_audio(audio)
    if x.size == 0 or max_shift_ms == 0:
        return x.copy()

    rng = _rng(rng)
    max_samples = round(max_shift_ms * sample_rate / 1000.0)
    max_samples = min(max_samples, x.size)
    offset_ms = float(rng.uniform(-max_shift_ms, max_shift_ms))
    shift = round(offset_ms * sample_rate / 1000.0)
    shift = max(-max_samples, min(max_samples, shift))

    out = np.zeros_like(x)
    if shift > 0:
        out[shift:] = x[: x.size - shift]
    elif shift < 0:
        out[: x.size + shift] = x[-shift:]
    else:
        out[:] = x
    return out


# ---------------------------------------------------------------------------
# Spectrogram augmentation
# ---------------------------------------------------------------------------


def _mask_count(rng: np.random.Generator, max_masks: int) -> int:
    return int(rng.integers(1, int(max_masks) + 1)) if max_masks > 0 else 0


def spec_augment(
    mel: np.ndarray,
    max_freq_masks: int = 2,
    max_freq_width: int = 8,
    max_time_masks: int = 2,
    max_time_width: int = 15,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply SpecAugment masks to a ``(120, 40)`` log-mel spectrogram.

    Frequency masks zero contiguous columns, time masks zero contiguous rows.
    Mask widths and counts are uniformly random within the given maxima; the
    array shape and dtype are preserved.
    """
    m = np.asarray(mel)
    if m.ndim != 2 or m.shape != _SPEC_SHAPE:
        raise ValueError(
            f"mel must have shape {_SPEC_SHAPE}, got {m.shape}"
        )
    for name, value in (
        ("max_freq_masks", max_freq_masks),
        ("max_freq_width", max_freq_width),
        ("max_time_masks", max_time_masks),
        ("max_time_width", max_time_width),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")

    out = m.copy()
    rng = _rng(rng)

    for _ in range(_mask_count(rng, max_freq_masks)):
        width = min(int(max_freq_width), out.shape[1])
        if width == 0:
            break
        width = int(rng.integers(1, width + 1))
        start = int(rng.integers(0, out.shape[1] - width + 1))
        out[:, start : start + width] = 0.0

    for _ in range(_mask_count(rng, max_time_masks)):
        width = min(int(max_time_width), out.shape[0])
        if width == 0:
            break
        width = int(rng.integers(1, width + 1))
        start = int(rng.integers(0, out.shape[0] - width + 1))
        out[start : start + width, :] = 0.0

    return out.astype(m.dtype, copy=False)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class AugmentPipeline:
    """Configurable training-only augmentation chain.

    ``apply_audio`` runs gain -> noise -> speed -> pitch -> time shift, always
    returning a fixed-length ``float32`` waveform clipped to ``[-1, 1]``.
    ``apply_spec`` optionally applies SpecAugment.  With ``enabled=False`` both
    methods are exact no-ops (they return copies), which is the intended mode
    for validation and test data.

    Each stage is applied independently with its probability ``p_*``.
    """

    def __init__(
        self,
        enabled: bool = True,
        *,
        sample_rate: int = 16000,
        gain_db: tuple[float, float] = (-20.0, 10.0),
        snr_db: tuple[float, float] = (5.0, 20.0),
        speed_range: tuple[float, float] = (0.9, 1.1),
        pitch_range: tuple[float, float] = (-2.0, 2.0),
        max_shift_ms: float = 200.0,
        p_gain: float = 0.8,
        p_noise: float = 0.6,
        p_speed: float = 0.4,
        p_pitch: float = 0.3,
        p_time_shift: float = 0.5,
        p_spec: float = 0.8,
        spec_max_freq_masks: int = 2,
        spec_max_freq_width: int = 8,
        spec_max_time_masks: int = 2,
        spec_max_time_width: int = 15,
    ) -> None:
        self.enabled = bool(enabled)
        self.sample_rate = int(sample_rate)
        self.gain_db = tuple(float(v) for v in gain_db)
        self.snr_db = tuple(float(v) for v in snr_db)
        self.speed_range = tuple(float(v) for v in speed_range)
        self.pitch_range = tuple(float(v) for v in pitch_range)
        self.max_shift_ms = float(max_shift_ms)

        for name, value in (
            ("p_gain", p_gain),
            ("p_noise", p_noise),
            ("p_speed", p_speed),
            ("p_pitch", p_pitch),
            ("p_time_shift", p_time_shift),
            ("p_spec", p_spec),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self.p_gain = float(p_gain)
        self.p_noise = float(p_noise)
        self.p_speed = float(p_speed)
        self.p_pitch = float(p_pitch)
        self.p_time_shift = float(p_time_shift)
        self.p_spec = float(p_spec)

        self.spec_max_freq_masks = int(spec_max_freq_masks)
        self.spec_max_freq_width = int(spec_max_freq_width)
        self.spec_max_time_masks = int(spec_max_time_masks)
        self.spec_max_time_width = int(spec_max_time_width)

        _check_range(*self.gain_db, "gain")
        _check_range(*self.snr_db, "snr")
        _check_range(*self.speed_range, "speed rate")
        _check_range(*self.pitch_range, "pitch shift")

    def apply_audio(
        self,
        audio: np.ndarray,
        noise_pool: list[np.ndarray] | np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Augment one waveform; output has the same length and dtype."""
        x = _as_audio(audio)
        if not self.enabled:
            return x.copy()
        if x.size == 0:
            return x.copy()

        rng = _rng(rng)
        target_length = x.size

        if self.p_gain > 0 and rng.random() < self.p_gain:
            x = random_gain(x, *self.gain_db, rng=rng)

        pool_size = 0 if noise_pool is None else len(noise_pool)
        if (
            pool_size > 0
            and self.p_noise > 0
            and rng.random() < self.p_noise
        ):
            index = int(rng.integers(0, pool_size))
            x = mix_noise(x, noise_pool[index], *self.snr_db, rng=rng)

        if self.p_speed > 0 and rng.random() < self.p_speed:
            x = speed_perturb(x, *self.speed_range, rng=rng)
            x = _fit_length(x, target_length)

        if self.p_pitch > 0 and rng.random() < self.p_pitch:
            x = pitch_shift(x, *self.pitch_range, rng=rng)
            x = _fit_length(x, target_length)

        if self.p_time_shift > 0 and rng.random() < self.p_time_shift:
            x = time_shift(
                x,
                max_shift_ms=self.max_shift_ms,
                sample_rate=self.sample_rate,
                rng=rng,
            )

        y = np.clip(x, -1.0, 1.0).astype(np.float32)
        return _fit_length(y, target_length)

    def apply_spec(
        self,
        mel: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Optionally apply SpecAugment; disabled mode returns a copy."""
        m = np.asarray(mel)
        if not self.enabled:
            return m.copy()
        rng = _rng(rng)
        if self.p_spec <= 0 or rng.random() >= self.p_spec:
            return m.copy()
        return spec_augment(
            m,
            max_freq_masks=self.spec_max_freq_masks,
            max_freq_width=self.spec_max_freq_width,
            max_time_masks=self.spec_max_time_masks,
            max_time_width=self.spec_max_time_width,
            rng=rng,
        )
