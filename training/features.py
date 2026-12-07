#!/usr/bin/env python3
"""Exact log-mel front end for the "banana bread" key-phrase detector.

This module is a dependency-light (numpy + scipy only) reimplementation of the
feature pipeline described in ``training-spec.md`` section 2:

* 16 kHz mono audio, 1.2 s windows (19 200 samples -> 120 frames)
* 25 ms periodic Hann window (400 samples), 10 ms hop (160 samples), n_fft=400
* 40 Slaney-normalised mel bands, fmin=20 Hz, fmax=8000 Hz
* STFT power -> ``10*log10(max(mel, 1e-10))`` -> clamp to ``[-100, 0]``
* fixed dB scale ``(x + 100) / 100`` -> float32 ``(120, 40)``

The mel filterbank is numerically identical to
``librosa.filters.mel(sr=16000, n_fft=400, n_mels=40, fmin=20, fmax=8000)``
(HTK off, Slaney area normalisation).  librosa is **not** imported here, so the
extractor can run in a bare training environment and the same table can be
baked into the firmware.

Absolute level is intentionally preserved: there is no per-clip loudness
normalisation anywhere in this module.  A quieter clip produces lower feature
values, exactly as the fixed dB scale requires.
"""
from __future__ import annotations

import json
import os

import numpy as np
import scipy.fft
import scipy.signal

# --- Fixed pipeline constants (training-spec.md section 2) -----------------
SAMPLE_RATE = 16000
WINDOW_SAMPLES = 19200          # 1.2 s at 16 kHz
N_MELS = 40
WIN_LENGTH = 400                # 25 ms
HOP_LENGTH = 160                # 10 ms
N_FFT = 400
FMIN = 20.0
FMAX = 8000.0
N_FRAMES = 120

N_FFT_BINS = N_FFT // 2 + 1     # 201 non-redundant FFT bins
PAD_SAMPLES = N_FFT // 2        # librosa center=True pads 200 zeros each side
AMIN = 1e-10
DB_FLOOR = -100.0
DB_CEIL = 0.0
SCALE = 1.0 / (DB_CEIL - DB_FLOOR)   # (x + 100) / 100

# Slaney mel scale: linear below 1 kHz, log above.
_MEL_F_SP = 200.0 / 3.0
_MEL_MIN_LOG_HZ = 1000.0
_MEL_MIN_LOG_MEL = _MEL_MIN_LOG_HZ / _MEL_F_SP       # 15.0
_MEL_LOGSTEP = np.log(6.4) / 27.0

# Horizontal/vertical ranges of the C lookup table emitted by
# save_filterbank_table(); kept as module constants so the firmware generator
# and tests agree.
_MEL_CACHE: np.ndarray | None = None
_HANN_CACHE: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Mel scale helpers (Slaney / Auditory Toolbox, exactly as librosa htk=False)
# ---------------------------------------------------------------------------
def _hz_to_mel(frequencies):
    """Convert Hz to Slaney mels (scalar or array)."""
    freqs = np.asarray(frequencies, dtype=np.float64)
    scalar = freqs.ndim == 0
    freqs = np.atleast_1d(freqs)

    mels = freqs / _MEL_F_SP
    log_mask = freqs >= _MEL_MIN_LOG_HZ
    if np.any(log_mask):
        mels[log_mask] = _MEL_MIN_LOG_MEL + np.log(
            freqs[log_mask] / _MEL_MIN_LOG_HZ
        ) / _MEL_LOGSTEP
    return float(mels[0]) if scalar else mels


def _mel_to_hz(mels):
    """Convert Slaney mels to Hz (scalar or array)."""
    mels = np.asarray(mels, dtype=np.float64)
    scalar = mels.ndim == 0
    mels = np.atleast_1d(mels)

    freqs = mels * _MEL_F_SP
    log_mask = mels >= _MEL_MIN_LOG_MEL
    if np.any(log_mask):
        freqs[log_mask] = _MEL_MIN_LOG_HZ * np.exp(
            _MEL_LOGSTEP * (mels[log_mask] - _MEL_MIN_LOG_MEL)
        )
    return float(freqs[0]) if scalar else freqs


def _mel_frequencies(n_mels, fmin=FMIN, fmax=FMAX):
    """``n_mels`` frequencies uniformly spaced on the mel scale."""
    min_mel = _hz_to_mel(float(fmin))
    max_mel = _hz_to_mel(float(fmax))
    return _mel_to_hz(np.linspace(min_mel, max_mel, int(n_mels)))


def _compute_mel_filterbank():
    """Build the ``(N_MELS, N_FFT_BINS)`` Slaney-normalised filterbank."""
    fft_freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SAMPLE_RATE)
    mel_f = _mel_frequencies(N_MELS + 2)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fft_freqs)

    # Rising and falling slopes of every triangular filter, evaluated at all
    # FFT bin frequencies.  Mirrors librosa.filters.mel exactly.
    lower = -ramps[:N_MELS] / fdiff[:N_MELS, np.newaxis]
    upper = ramps[2:] / fdiff[1:N_MELS + 1, np.newaxis]
    weights = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)

    # Slaney area normalisation: constant energy per mel channel.
    enorm = 2.0 / (mel_f[2:N_MELS + 2] - mel_f[:N_MELS])
    weights *= enorm[:, np.newaxis]

    weights.setflags(write=False)
    return weights


def _mel_filterbank():
    """Cached read-only filterbank used internally by extract_log_mel()."""
    global _MEL_CACHE
    if _MEL_CACHE is None:
        _MEL_CACHE = _compute_mel_filterbank()
    return _MEL_CACHE


def build_mel_filterbank() -> np.ndarray:
    """Return a copy of the 40 x 201 mel filterbank.

    The table matches
    ``librosa.filters.mel(sr=16000, n_fft=400, n_mels=40, fmin=20,
    fmax=8000)``: Slaney mel scale, area normalisation, float32.  A fresh copy
    is returned so callers (and tests) cannot corrupt the cached table.
    """
    return _mel_filterbank().copy()


def _hann_window():
    """Periodic Hann window, matching librosa/scipy ``fftbins=True``."""
    global _HANN_CACHE
    if _HANN_CACHE is None:
        window = scipy.signal.windows.hann(WIN_LENGTH, sym=False)
        window.setflags(write=False)
        _HANN_CACHE = window
    return _HANN_CACHE


# ---------------------------------------------------------------------------
# Audio handling
# ---------------------------------------------------------------------------
def _coerce_audio(audio) -> np.ndarray:
    """Return mono float64 audio in ``[-1, 1]`` units.

    Floating-point input is used as-is (no gain normalisation).  Signed integer
    PCM is converted by its full-scale value, which is a unit conversion rather
    than a per-clip loudness change.  A plain Python list of integers is
    interpreted as 16-bit-style PCM if its values fit that range.
    """
    samples = np.asarray(audio)

    if samples.ndim != 1:
        raise ValueError(f"expected 1-D mono audio, got shape {samples.shape}")
    if np.iscomplexobj(samples):
        raise TypeError("complex audio is not supported")

    dtype = samples.dtype
    if np.issubdtype(dtype, np.integer):
        if np.issubdtype(dtype, np.unsignedinteger):
            raise TypeError(
                "unsigned PCM is not supported; pass signed PCM or float audio"
            )
        if dtype == np.int16:
            full_scale = 32768.0
        elif dtype == np.int32:
            full_scale = 2147483648.0
        elif dtype == np.int8:
            full_scale = 128.0
        else:
            # int64 usually comes from a Python list.  Infer the intended PCM
            # width from the data range instead of dividing by 2**63.
            peak = int(np.max(np.abs(samples))) if samples.size else 0
            if peak <= 32768:
                full_scale = 32768.0
            elif peak <= 2147483648:
                full_scale = 2147483648.0
            else:
                raise ValueError(
                    "integer audio wider than 32 bits is not supported; "
                    "pass float samples in [-1, 1]"
                )
        return samples.astype(np.float64) / full_scale

    return samples.astype(np.float64, copy=False)


def _fix_length(samples: np.ndarray, target: int) -> np.ndarray:
    """Center-pad or center-crop *samples* to exactly *target* samples."""
    n = samples.size
    if n == target:
        return samples
    if n < target:
        total = target - n
        left = total // 2
        return np.pad(samples, (left, total - left), mode="constant")
    start = (n - target) // 2
    return samples[start:start + target]


# ---------------------------------------------------------------------------
# Public feature API
# ---------------------------------------------------------------------------
def extract_log_mel(audio: np.ndarray) -> np.ndarray:
    """Compute the fixed-scale log-mel feature matrix for one 1.2 s window.

    Parameters
    ----------
    audio : array_like
        16 kHz mono audio.  Float input is assumed to be in ``[-1, 1]``;
        int16 input is divided by 32768.  Clips shorter than 1.2 s are
        center-padded with zeros, longer clips are center-cropped.

    Returns
    -------
    np.ndarray
        ``float32`` array of shape ``(120, 40)`` with values in ``[0, 1]``.

    Notes
    -----
    The STFT is computed with 200 zeros of centre padding on each side, a
    periodic Hann window, and a 160-sample hop.  Only the first 120 frames are
    kept, exactly like ``librosa.stft(..., center=True)[..., :120]`` followed by
    a mel projection.  No per-clip loudness normalisation is applied.
    """
    samples = _coerce_audio(audio)
    samples = _fix_length(samples, WINDOW_SAMPLES)

    padded = np.pad(samples, (PAD_SAMPLES, PAD_SAMPLES), mode="constant")
    # sliding_window_view is a view; [::HOP_LENGTH] picks the librosa frame
    # offsets 0, 160, ..., and [:N_FRAMES] discards the extra final frame(s).
    frames = np.lib.stride_tricks.sliding_window_view(padded, WIN_LENGTH)
    frames = frames[::HOP_LENGTH][:N_FRAMES]

    spectrum = scipy.fft.rfft(frames * _hann_window(), n=N_FFT, axis=-1)
    power = spectrum.real ** 2 + spectrum.imag ** 2

    mel = power @ _mel_filterbank().T
    mel = np.maximum(mel, AMIN)
    db = 10.0 * np.log10(mel)
    np.clip(db, DB_FLOOR, DB_CEIL, out=db)

    features = (db - DB_FLOOR) * SCALE
    return features.astype(np.float32, copy=False)


def extract_sliding_windows(
    audio: np.ndarray,
    hop_samples: int = 1600,
) -> list[np.ndarray]:
    """Split audio into 1.2 s windows on a fixed grid.

    Windows start at samples ``0, hop_samples, 2*hop_samples, ...`` and each is
    exactly ``WINDOW_SAMPLES`` long.  Samples left over at the end that do not
    fill a complete window are not returned, matching the fixed test grid in
    ``training-spec.md`` section 2.1.  Audio shorter than one window is
    center-padded with zeros and returned as a single window.

    Parameters
    ----------
    audio : array_like
        1-D mono 16 kHz audio (any real dtype; dtype is preserved).
    hop_samples : int, optional
        Step between window starts.  The default 1600 samples is 100 ms.

    Returns
    -------
    list of np.ndarray
        Independent copies of the windows, in temporal order.
    """
    if isinstance(hop_samples, bool) or not isinstance(
        hop_samples, (int, np.integer)
    ):
        raise TypeError("hop_samples must be an integer")
    hop = int(hop_samples)
    if hop <= 0:
        raise ValueError("hop_samples must be positive")

    samples = np.asarray(audio)
    if samples.ndim != 1:
        raise ValueError(f"expected 1-D mono audio, got shape {samples.shape}")
    if np.iscomplexobj(samples):
        raise TypeError("complex audio is not supported")

    if samples.size <= WINDOW_SAMPLES:
        return [np.array(_fix_length(samples, WINDOW_SAMPLES), copy=True)]

    starts = range(0, samples.size - WINDOW_SAMPLES + 1, hop)
    return [
        np.array(samples[start:start + WINDOW_SAMPLES], copy=True)
        for start in starts
    ]


# ---------------------------------------------------------------------------
# Firmware lookup table
# ---------------------------------------------------------------------------
def _write_csv(path: str, filterbank: np.ndarray) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(
            f"# sr={SAMPLE_RATE} n_fft={N_FFT} n_mels={N_MELS} "
            f"fmin={FMIN:g} fmax={FMAX:g}\n"
        )
        handle.write(
            "# rows: mel bands low->high; cols: FFT bins 0.."
            f"{SAMPLE_RATE // 2} Hz\n"
        )
        np.savetxt(handle, filterbank, delimiter=",", fmt="%.9g")


def _c_float(value: float) -> str:
    text = f"{value:.9g}"
    if "." not in text and "e" not in text.lower():
        text += ".0"
    return text + "f"


def _write_c_header(path: str, filterbank: np.ndarray) -> None:
    rows, cols = filterbank.shape
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            "/* Auto-generated by training/features.py -- do not edit by hand. */\n"
        )
        handle.write(
            "/* Matches librosa.filters.mel(sr=16000, n_fft=400, n_mels=40, "
            "fmin=20, fmax=8000), Slaney normalisation. */\n"
        )
        handle.write("#pragma once\n\n")
        handle.write(f"#define MEL_SAMPLE_RATE {SAMPLE_RATE}\n")
        handle.write(f"#define MEL_N_FFT {N_FFT}\n")
        handle.write(f"#define MEL_N_MELS {rows}\n")
        handle.write(f"#define MEL_N_BINS {cols}\n")
        handle.write(f"#define MEL_FMIN {_c_float(FMIN)}\n")
        handle.write(f"#define MEL_FMAX {_c_float(FMAX)}\n\n")
        handle.write(
            f"static const float MEL_FILTERBANK[{rows}][{cols}] = {{\n"
        )
        for row in filterbank:
            values = ", ".join(_c_float(float(v)) for v in row)
            handle.write(f"    {{{values}}},\n")
        handle.write("};\n")


def save_filterbank_table(path) -> str:
    """Write the mel filterbank as a lookup table for the firmware.

    The output format is selected from the file extension:

    * ``.npy`` - numpy binary array
    * ``.json`` - metadata plus nested weight lists
    * ``.h`` / ``.hpp`` / ``.c`` / ``.cpp`` / ``.cc`` / ``.inc`` - C header
      with ``static const float MEL_FILTERBANK[40][201]``
    * anything else - CSV with ``#`` metadata comments (load with
      ``np.loadtxt(path, delimiter=",")``)

    Parent directories are created as needed.  The path is returned for
    convenience.
    """
    filterbank = build_mel_filterbank()
    path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        np.save(path, filterbank)
    elif ext == ".json":
        payload = {
            "sample_rate": SAMPLE_RATE,
            "n_fft": N_FFT,
            "n_mels": N_MELS,
            "fmin": FMIN,
            "fmax": FMAX,
            "shape": list(filterbank.shape),
            "filterbank": filterbank.tolist(),
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1)
            handle.write("\n")
    elif ext in (".h", ".hpp", ".hh", ".c", ".cc", ".cpp", ".inc"):
        _write_c_header(path, filterbank)
    else:
        _write_csv(path, filterbank)
    return path


__all__ = [
    "FMAX",
    "FMIN",
    "HOP_LENGTH",
    "N_FFT",
    "N_FRAMES",
    "N_MELS",
    "SAMPLE_RATE",
    "WINDOW_SAMPLES",
    "WIN_LENGTH",
    "build_mel_filterbank",
    "extract_log_mel",
    "extract_sliding_windows",
    "save_filterbank_table",
]
