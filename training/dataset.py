"""Dataset plumbing for the ``banana bread`` key-phrase detector.

This module is deliberately framework-light: it only needs ``numpy`` and
``soundfile``.  It provides

* :func:`load_manifest` -- read ``data/kws/manifest.csv`` and verify its
  SHA-256 against ``data/kws/splits.json``;
* :func:`read_audio_float32` -- read a 16 kHz mono 16-bit WAV as ``float32``
  in ``[-1.0, 1.0]``;
* :class:`KwsDataset` -- one training/evaluation example: a 1.2 s window
  sampled according to ``training-spec.md`` section 2.1, a binary label and a
  metadata dict;
* :class:`BalancedBatchSampler` -- batches with a 1:4..8 positive:negative
  ratio that mix every negative bucket.

Feature extraction is injected.  When ``feature_fn`` is omitted the default
``training.features.extract_log_mel`` is imported lazily *inside*
``KwsDataset.__init__``; importing this module therefore works before the
feature module exists (and lets tests pass a stub).

Window conventions
------------------
``WINDOW_SAMPLES`` is 19,200 (1.2 s at 16 kHz).  Short clips are zero-padded
to a full window and long clips are cropped.  For a window that starts before
the beginning of a clip, ``meta["start_sample"]`` is negative; that means the
clip was shifted right inside the window by ``-start_sample`` zeros.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Constants (training-spec.md sections 1.2 and 2)
# ---------------------------------------------------------------------------

#: Audio sample rate fixed by the capture pipeline.
SAMPLE_RATE = 16000
#: Window length in seconds.
WINDOW_SECONDS = 1.2
#: Window length in samples (19,200 = 120 frames at a 10 ms hop).
WINDOW_SAMPLES = round(SAMPLE_RATE * WINDOW_SECONDS)
#: Maximum random shift of a positive window: +/-200 ms.
POSITIVE_SHIFT_SAMPLES = round(0.2 * SAMPLE_RATE)
#: Log-mel feature shape returned by :class:`KwsDataset`.
FEATURE_SHAPE = (1, 120, 40)

#: The bucket names used by ``tools/make_splits.py``.
POSITIVE_BUCKET = "positive"
NEGATIVE_BUCKETS = ("own_neg", "other_neg", "noise", "near_miss")
ALL_BUCKETS = (POSITIVE_BUCKET,) + NEGATIVE_BUCKETS
SPLITS = ("train", "val", "test")

#: Additive-noise augmentation range (spec section 4).
NOISE_SNR_DB = (5.0, 20.0)

_MISSING = object()


# ---------------------------------------------------------------------------
# Manifest handling
# ---------------------------------------------------------------------------


def _resolve_kws_root(data_root: str | Path) -> Path:
    """Return the directory that contains ``manifest.csv``.

    ``data_root`` may be the dataset directory itself (``data/kws``), the
    repository root (which contains ``data/kws``), or a parent of ``kws``.
    """
    root = Path(data_root)
    candidates = (root, root / "data" / "kws", root / "kws")
    for candidate in candidates:
        if (candidate / "manifest.csv").is_file():
            return candidate
    raise FileNotFoundError(
        f"could not find manifest.csv under {root} "
        f"(tried {', '.join(str(c) for c in candidates)})"
    )


def manifest_sha256(manifest_path: str | Path) -> str:
    """Return the SHA-256 hex digest of *manifest_path*'s exact bytes."""
    return hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()


def _verify_manifest_hash(root: Path) -> None:
    splits_path = root / "splits.json"
    if not splits_path.is_file():
        raise FileNotFoundError(
            f"cannot verify manifest hash: {splits_path} does not exist"
        )
    payload = json.loads(splits_path.read_text(encoding="utf-8-sig"))
    expected = payload.get("manifest_sha256")
    if not expected:
        raise ValueError(f"{splits_path} has no 'manifest_sha256' entry")
    actual = manifest_sha256(root / "manifest.csv")
    if actual.lower() != str(expected).strip().lower():
        raise ValueError(
            "manifest hash mismatch: data/kws/manifest.csv has changed since "
            f"splits.json was generated (expected {expected}, got {actual}). "
            "Re-run tools/make_splits.py or pass verify_hash=False."
        )


def load_manifest(
    data_root: str | Path,
    split: str | None = None,
    verify_hash: bool = True,
) -> list[dict[str, Any]]:
    """Load the master manifest as a list of row dicts.

    Parameters
    ----------
    data_root:
        ``data/kws`` or the repository root.
    split:
        Optional ``"train"``, ``"val"`` or ``"test"`` filter.
    verify_hash:
        When true (the default) the SHA-256 of ``manifest.csv`` must match
        ``splits.json["manifest_sha256"]``.  This keeps every run tied to a
        reproducible split (spec 1.3).

    Returns
    -------
    list of dicts with the CSV columns plus ``samples`` as ``int`` and
    ``path`` as the absolute audio path.  Row order follows the manifest.
    """
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

    root = _resolve_kws_root(data_root)
    manifest_path = root / "manifest.csv"

    if verify_hash:
        _verify_manifest_hash(root)

    required = ("file", "label", "session", "samples", "split")
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = [name for name in required if name not in fieldnames]
        if missing:
            raise ValueError(
                f"{manifest_path} is missing column(s): {', '.join(missing)}"
            )
        for raw in reader:
            rel = (raw.get("file") or "").strip()
            if not rel:
                continue
            row = {key: raw.get(key, "") for key in fieldnames}
            row["file"] = rel
            row["label"] = (raw.get("label") or "").strip()
            row["session"] = (raw.get("session") or "").strip()
            row["split"] = (raw.get("split") or "").strip()
            try:
                row["samples"] = int(raw["samples"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{manifest_path}: invalid sample count for {rel!r}"
                ) from exc
            row["path"] = str(root / rel)
            rows.append(row)

    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------


def read_audio_float32(path: str | Path) -> np.ndarray:
    """Read a 16 kHz, mono, 16-bit PCM WAV into ``float32`` in [-1, 1].

    The conversion is the exact int16 mapping ``sample / 32768.0`` so that
    absolute recording level is preserved (no per-clip normalisation; see
    spec section 2).

    Raises
    ------
    ValueError
        If the file is missing/unreadable or is not 16 kHz mono 16-bit PCM.
    """
    path = Path(path)
    try:
        info = sf.info(str(path))
    except Exception as exc:  # soundfile raises several types
        raise ValueError(f"cannot read audio file {path}: {exc}") from exc

    if info.samplerate != SAMPLE_RATE:
        raise ValueError(
            f"{path}: expected {SAMPLE_RATE} Hz, got {info.samplerate} Hz"
        )
    if info.channels != 1:
        raise ValueError(f"{path}: expected mono, got {info.channels} channels")
    if info.subtype != "PCM_16":
        raise ValueError(
            f"{path}: expected 16-bit PCM, got {info.subtype or 'unknown'}"
        )

    try:
        data, samplerate = sf.read(str(path), dtype="int16", always_2d=False)
    except Exception as exc:
        raise ValueError(f"cannot decode audio file {path}: {exc}") from exc
    if samplerate != SAMPLE_RATE:  # defensive; sf.info already checked
        raise ValueError(
            f"{path}: expected {SAMPLE_RATE} Hz, got {samplerate} Hz"
        )

    audio = np.asarray(data, dtype=np.int16).reshape(-1)
    return audio.astype(np.float32) / 32768.0


# ---------------------------------------------------------------------------
# Window helpers
# ---------------------------------------------------------------------------


def _take_window(
    audio: np.ndarray, start: int, length: int = WINDOW_SAMPLES
) -> np.ndarray:
    """Return ``length`` samples beginning at ``start``, zero-padding edges.

    ``start`` may be negative (left pad) and ``start + length`` may exceed
    the clip (right pad).
    """
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if start >= 0:
        segment = x[start : start + length]
    else:
        head = np.zeros(-start, dtype=np.float32)
        end = max(0, start + length)
        segment = np.concatenate((head, x[:end]))
    if segment.size < length:
        segment = np.concatenate(
            (segment, np.zeros(length - segment.size, dtype=np.float32))
        )
    return segment


def _fit_window(audio: np.ndarray, length: int = WINDOW_SAMPLES) -> np.ndarray:
    """Center-crop or center-pad *audio* to exactly *length* samples."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size == length:
        return x
    if x.size > length:
        start = (x.size - length) // 2
        return x[start : start + length]
    left = (length - x.size) // 2
    return np.pad(x, (left, length - x.size - left))


def _center_start(num_samples: int, length: int = WINDOW_SAMPLES) -> int:
    """Crop offset that centers a clip of *num_samples* in a *length* window."""
    return (num_samples - length) // 2


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def _row_value(row: Any, key: str, default: Any = _MISSING) -> Any:
    """Read *key* from a mapping row or an attribute-style row."""
    if isinstance(row, Mapping):
        if key in row:
            return row[key]
    elif hasattr(row, key):
        return getattr(row, key)
    if default is _MISSING:
        raise KeyError(f"manifest row has no {key!r} field: {row!r}")
    return default


def _row_label(row: Any) -> str:
    return str(_row_value(row, "label")).strip()


def _row_split(row: Any) -> str | None:
    value = _row_value(row, "split", None)
    return None if value is None else str(value).strip()


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class KwsDataset:
    """A ``torch``/``numpy``-agnostic key-phrase dataset.

    ``dataset[i]`` returns ``(mel, label, meta)`` where

    * ``mel`` is a ``(1, 120, 40)`` ``float32`` log-mel array;
    * ``label`` is ``1.0`` for ``positive`` rows and ``0.0`` otherwise;
    * ``meta`` contains the manifest fields plus ``start_sample``, ``path``,
      ``split`` and (when noise is mixed in) ``noise``/``snr_db``.

    Sampling follows spec section 2.1:

    ==========  =================================  =========================
    bucket      train                              val / test
    ==========  =================================  =========================
    positive    center +/-200 ms random shift, or  deterministic center crop
                a random crop of a long clip
    near_miss   deterministic center crop/pad      deterministic center
    negatives   random 1.2 s crop (long clips)     deterministic center
    ==========  =================================  =========================

    ``augment`` is only applied on the ``train`` split (spec 1.3).  It may be

    * a callable ``augment(window)`` or ``augment(window, meta)``, or
    * an object such as :class:`training.augment.AugmentPipeline` exposing
      ``apply_audio(window)`` and optionally ``apply_spec(mel)``.

    ``noise_paths`` is an optional pool of WAV paths (or arrays) mixed into
    every training window at a random 5--20 dB SNR.  Validation/test data is
    never noise-mixed.
    """

    #: How many recently used noise clips to keep decoded in memory.
    noise_cache_size = 32

    def __init__(
        self,
        rows: Iterable[Any],
        data_root: str | Path,
        split: str,
        feature_fn: Callable[[np.ndarray], Any] | None = None,
        augment: Any | None = None,
        noise_paths: Sequence[str | Path | np.ndarray] | None = None,
        seed: int = 42,
        p_noise: float = 1.0,
        neg_shift_ms: float = 0.0,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if not 0.0 <= float(p_noise) <= 1.0:
            raise ValueError(f"p_noise must be in [0, 1], got {p_noise!r}")
        if float(neg_shift_ms) < 0.0:
            raise ValueError(f"neg_shift_ms must be >= 0, got {neg_shift_ms!r}")
        self.data_root = _resolve_kws_root(data_root)
        self.split = split
        self.seed = int(seed)
        self.p_noise = float(p_noise)
        self.neg_shift_ms = float(neg_shift_ms)
        self._neg_shift_samples = round(self.neg_shift_ms * SAMPLE_RATE / 1000.0)

        selected: list[Any] = []
        for row in rows:
            row_split = _row_split(row)
            if row_split is None or row_split == split:
                selected.append(row)
        if not selected:
            raise ValueError(f"no manifest rows for split {split!r}")
        self.rows = selected

        if feature_fn is None:
            # Lazy so this module can be imported before training.features
            # exists, and so tests can inject a lightweight stub.
            from training.features import extract_log_mel

            feature_fn = extract_log_mel
        self.feature_fn = feature_fn

        # Spec 1.3: never augment validation/test data.
        self.augment = augment if split == "train" else None
        self.noise_paths: list[str | Path | np.ndarray] = []
        if split == "train" and noise_paths:
            self.noise_paths = list(noise_paths)

        self._rng = np.random.default_rng(seed)
        self._noise_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    # -- basic protocol ---------------------------------------------------

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def labels(self) -> list[str]:
        """Bucket name for each example, in dataset order."""
        return [_row_label(row) for row in self.rows]

    def bucket_counts(self) -> dict[str, int]:
        """Count examples per bucket (handy for run logs)."""
        counts: dict[str, int] = {}
        for label in self.labels:
            counts[label] = counts.get(label, 0) + 1
        return counts

    def set_epoch(self, epoch: int) -> None:
        """Re-seed the sampler RNG (dataset randomness is order-dependent).

        Kept for API symmetry with :class:`BalancedBatchSampler`; calling it
        resets per-item random sampling to a reproducible sequence for
        *epoch*.
        """
        self._rng = np.random.default_rng((self.seed, int(epoch)))

    # -- sampling ---------------------------------------------------------

    def _sample_start(self, label: str, num_samples: int) -> int:
        """Return the crop offset for one example (spec 2.1)."""
        center = _center_start(num_samples)

        if self.split != "train":
            return center

        if label == "near_miss":
            if self._neg_shift_samples > 0:
                shift = int(
                    self._rng.integers(
                        -self._neg_shift_samples, self._neg_shift_samples + 1
                    )
                )
                start = center - shift
                if num_samples > WINDOW_SAMPLES:
                    return int(np.clip(start, 0, num_samples - WINDOW_SAMPLES))
                return start
            return center

        if label == POSITIVE_BUCKET:
            shift = int(
                self._rng.integers(
                    -POSITIVE_SHIFT_SAMPLES, POSITIVE_SHIFT_SAMPLES + 1
                )
            )
            start = center - shift
            if num_samples > WINDOW_SAMPLES:
                # Long clip: random crop that still contains the (centred)
                # phrase, i.e. stay inside the clip.
                return int(np.clip(start, 0, num_samples - WINDOW_SAMPLES))
            return start

        # own_neg / other_neg / noise: random 1.2 s crop of long clips.
        if num_samples > WINDOW_SAMPLES:
            return int(self._rng.integers(0, num_samples - WINDOW_SAMPLES + 1))
        if self._neg_shift_samples > 0:
            shift = int(
                self._rng.integers(
                    -self._neg_shift_samples, self._neg_shift_samples + 1
                )
            )
            return center - shift
        return center

    # -- augment ----------------------------------------------------------

    def _apply_audio_augment(
        self, window: np.ndarray, meta: dict[str, Any]
    ) -> np.ndarray:
        augment = self.augment
        if augment is None:
            return window

        if callable(augment):
            fn = augment
            pipeline = False
        elif hasattr(augment, "apply_audio"):
            fn = augment.apply_audio
            pipeline = True
        else:
            raise TypeError(
                "augment must be callable or expose apply_audio(); "
                f"got {type(augment)!r}"
            )

        try:
            signature = inspect.signature(fn)
            parameters = list(signature.parameters.values())
        except (TypeError, ValueError):
            signature = None
            parameters = []

        if pipeline:
            kwargs: dict[str, Any] = {}
            if signature is not None and "rng" in signature.parameters:
                kwargs["rng"] = self._rng
            output = fn(window, **kwargs)
        else:
            positional = [
                p
                for p in parameters
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            if len(positional) >= 2:
                output = fn(window, meta)
            else:
                output = fn(window)

        output = np.asarray(output, dtype=np.float32)
        if output.ndim != 1:
            raise ValueError(
                f"augment returned shape {output.shape}, expected a 1-D waveform"
            )
        return output

    def _apply_spec_augment(self, mel: np.ndarray) -> np.ndarray:
        """Apply ``augment.apply_spec`` to a ``(120, 40)`` mel, if present."""
        augment = self.augment
        if augment is None or not hasattr(augment, "apply_spec"):
            return mel
        fn = augment.apply_spec
        kwargs: dict[str, Any] = {}
        try:
            if "rng" in inspect.signature(fn).parameters:
                kwargs["rng"] = self._rng
        except (TypeError, ValueError):
            pass
        output = np.asarray(fn(mel, **kwargs), dtype=np.float32)
        if output.shape != mel.shape:
            raise ValueError(
                f"apply_spec returned shape {output.shape}, expected {mel.shape}"
            )
        return output

    # -- noise ------------------------------------------------------------

    def _resolve_noise_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.is_absolute() or candidate.is_file():
            return candidate
        return self.data_root / candidate

    def _load_noise(self, path: str | Path) -> np.ndarray:
        key = str(self._resolve_noise_path(path))
        cached = self._noise_cache.get(key)
        if cached is not None:
            self._noise_cache.move_to_end(key)
            return cached
        audio = read_audio_float32(key)
        self._noise_cache[key] = audio
        while len(self._noise_cache) > self.noise_cache_size:
            self._noise_cache.popitem(last=False)
        return audio

    def _add_noise(
        self, window: np.ndarray, meta: dict[str, Any]
    ) -> np.ndarray:
        """Mix one training window with a random noise clip at 5--20 dB SNR."""
        if not self.noise_paths or self.p_noise <= 0.0:
            return window
        if meta.get("bucket") == "noise":
            return window
        if self.p_noise < 1.0 and float(self._rng.random()) >= self.p_noise:
            return window

        index = int(self._rng.integers(0, len(self.noise_paths)))
        source = self.noise_paths[index]
        if isinstance(source, np.ndarray):
            noise = np.asarray(source, dtype=np.float32).reshape(-1)
            name = f"<array:{index}>"
        else:
            path = self._resolve_noise_path(source)
            noise = self._load_noise(path)
            name = str(path)

        if noise.size == 0:
            return window
        noise = _fit_window(noise, window.size) if noise.size < window.size else noise
        if noise.size > window.size:
            offset = int(self._rng.integers(0, noise.size - window.size + 1))
            segment = noise[offset : offset + window.size]
        else:
            segment = noise[: window.size]

        signal_rms = float(np.sqrt(np.mean(np.square(window, dtype=np.float64))))
        noise_rms = float(np.sqrt(np.mean(np.square(segment, dtype=np.float64))))
        snr_db = float(self._rng.uniform(*NOISE_SNR_DB))
        meta["snr_db"] = round(snr_db, 3)
        meta["noise"] = name
        if signal_rms < 1e-8 or noise_rms < 1e-8:
            return window

        target_rms = signal_rms / (10.0 ** (snr_db / 20.0))
        mixed = window + segment * np.float32(target_rms / noise_rms)
        return np.clip(mixed, -1.0, 1.0).astype(np.float32, copy=False)

    # -- features ---------------------------------------------------------

    def _extract_features(self, window: np.ndarray) -> np.ndarray:
        output = self.feature_fn(window)
        if isinstance(output, tuple):
            output = output[0]
        mel = np.asarray(output, dtype=np.float32)

        if mel.ndim == 2:
            mel = mel[np.newaxis, ...]
        elif mel.ndim == 3 and mel.shape[0] == 1:
            pass
        else:
            raise ValueError(
                "feature_fn must return (120, 40) or (1, 120, 40), "
                f"got shape {mel.shape}"
            )

        if mel.shape != FEATURE_SHAPE:
            raise ValueError(
                f"feature_fn returned shape {mel.shape}, expected {FEATURE_SHAPE}"
            )
        return np.ascontiguousarray(mel, dtype=np.float32)

    # -- item access ------------------------------------------------------

    def _audio_path(self, row: Any) -> Path:
        rel = str(_row_value(row, "file")).strip()
        candidate = self.data_root / rel
        if candidate.is_file():
            return candidate
        fallback = _row_value(row, "path", None)
        if fallback:
            return Path(fallback)
        return candidate

    def __getitem__(self, index: int) -> tuple[np.ndarray, float, dict[str, Any]]:
        row = self.rows[index]
        label = _row_label(row)
        label_id = 1.0 if label == POSITIVE_BUCKET else 0.0

        path = self._audio_path(row)
        audio = read_audio_float32(path)
        num_samples = int(audio.size)

        start = self._sample_start(label, num_samples)
        window = _take_window(audio, start)

        rel = str(_row_value(row, "file")).strip()
        meta: dict[str, Any] = {
            "file": rel,
            "path": str(path),
            "bucket": label,
            "label": label,
            "label_id": label_id,
            "session": str(_row_value(row, "session", "")),
            "split": self.split,
            "start_sample": int(start),
            "num_samples": num_samples,
            "sample_rate": SAMPLE_RATE,
            "window_samples": WINDOW_SAMPLES,
        }

        window = self._apply_audio_augment(window, meta)
        window = _fit_window(window)
        window = self._add_noise(window, meta)

        mel = self._extract_features(window)
        mel[0] = self._apply_spec_augment(mel[0])

        return mel, label_id, meta


# ---------------------------------------------------------------------------
# Balanced batch sampler
# ---------------------------------------------------------------------------

_POSITIVE_NAMES = {"positive", "pos", "1", "1.0", "true", "yes"}
_BUCKET_ALIASES = {
    "near-miss": "near_miss",
    "near miss": "near_miss",
    "nearmiss": "near_miss",
    "own-neg": "own_neg",
    "own neg": "own_neg",
    "ownneg": "own_neg",
    "other-neg": "other_neg",
    "other neg": "other_neg",
    "otherneg": "other_neg",
}


def _is_positive_label(label: Any) -> bool:
    if isinstance(label, (bool, np.bool_)):
        return bool(label)
    if isinstance(label, (int, float, np.integer, np.floating)):
        return float(label) >= 0.5
    return str(label).strip().lower() in _POSITIVE_NAMES


def _negative_bucket(label: Any) -> str:
    text = str(label).strip().lower()
    text = _BUCKET_ALIASES.get(text, text)
    if text in NEGATIVE_BUCKETS:
        return text
    # Unknown negatives (e.g. binary 0 labels) are grouped with other speech.
    return "other_neg"


class BalancedBatchSampler:
    """Yield index batches with a fixed positive:negative ratio.

    Every batch contains at least one positive and, when the negative pools
    allow it, at least one example from each of ``own_neg``, ``other_neg``,
    ``noise`` and ``near_miss`` (spec section 4).  Pools are shuffled and
    drawn without replacement within a pass, so an epoch covers each pool
    evenly instead of repeatedly sampling the same clips.

    Parameters
    ----------
    labels:
        Per-example labels.  Bucket strings (``"positive"``, ``"own_neg"``,
        ...) are ideal; binary ``0``/``1`` labels are also accepted (all
        negatives then share the ``other_neg`` bucket).
    batch_size:
        Number of indices per batch (default 32).
    neg_ratio:
        Desired negatives per positive (default 6).  The actual ratio is the
        closest achievable value inside ``[4, 8]`` for the given batch size.
    seed:
        RNG seed for reproducible epochs.
    """

    def __init__(
        self,
        labels: Sequence[Any] | np.ndarray,
        batch_size: int = 32,
        neg_ratio: float = 6.0,
        seed: int = 42,
        batches_per_epoch: int | None = None,
    ) -> None:
        if not isinstance(labels, (list, tuple, np.ndarray)) and hasattr(
            labels, "labels"
        ):
            # Convenience: accept a KwsDataset directly.
            labels = labels.labels  # type: ignore[union-attr]
        self.labels = list(labels)
        if not self.labels:
            raise ValueError("labels must not be empty")
        self.batch_size = int(batch_size)
        self.neg_ratio = float(neg_ratio)
        self.seed = int(seed)

        if self.batch_size < 2:
            raise ValueError("batch_size must be >= 2")
        if not (self.neg_ratio > 0):
            raise ValueError("neg_ratio must be positive")
        if batches_per_epoch is not None and int(batches_per_epoch) < 1:
            raise ValueError("batches_per_epoch must be >= 1")

        positive_idx: list[int] = []
        bucket_idx: dict[str, list[int]] = {}
        for index, label in enumerate(self.labels):
            if _is_positive_label(label):
                positive_idx.append(index)
            else:
                bucket_idx.setdefault(_negative_bucket(label), []).append(index)

        self.positive_indices = np.asarray(positive_idx, dtype=np.int64)
        ordered = [b for b in NEGATIVE_BUCKETS if b in bucket_idx]
        ordered += sorted(b for b in bucket_idx if b not in NEGATIVE_BUCKETS)
        self.buckets = tuple(ordered)
        self.bucket_indices = {
            name: np.asarray(bucket_idx[name], dtype=np.int64) for name in ordered
        }

        self.num_positives = int(self.positive_indices.size)
        self.num_negatives = int(sum(len(v) for v in bucket_idx.values()))

        if self.num_positives and self.num_negatives:
            self.pos_per_batch = self._solve_pos_per_batch()
            self.neg_per_batch = self.batch_size - self.pos_per_batch
        elif self.num_positives:
            self.pos_per_batch = self.batch_size
            self.neg_per_batch = 0
        else:
            self.pos_per_batch = 0
            self.neg_per_batch = self.batch_size

        if batches_per_epoch is not None:
            self._num_batches = int(batches_per_epoch)
        elif self.num_positives:
            self._num_batches = max(
                1, math.ceil(self.num_positives / self.pos_per_batch)
            )
        elif self.num_negatives:
            self._num_batches = max(
                1, math.ceil(self.num_negatives / self.batch_size)
            )
        else:  # pragma: no cover - labels is non-empty, so unreachable
            self._num_batches = 0

        self._rng = np.random.default_rng(seed)
        self._pools: dict[str, np.ndarray] = {
            "positive": self.positive_indices,
            **self.bucket_indices,
        }
        self._queues: dict[str, list[int]] = {
            key: [] for key in self._pools
        }

    # -- configuration ----------------------------------------------------

    def _solve_pos_per_batch(self) -> int:
        """Choose positives/batch closest to *neg_ratio* within [4, 8]."""
        candidates = range(1, self.batch_size)
        valid = [
            p
            for p in candidates
            if 4.0 <= (self.batch_size - p) / p <= 8.0
        ]
        pool = valid if valid else list(candidates)
        return min(
            pool,
            key=lambda p: (abs((self.batch_size - p) / p - self.neg_ratio), p),
        )

    # -- drawing ----------------------------------------------------------

    def _take(self, pool: str, count: int) -> list[int]:
        if count <= 0 or self._pools[pool].size == 0:
            return []
        queue = self._queues[pool]
        pool_size = int(self._pools[pool].size)
        drawn: list[int] = []
        seen: set[int] = set()
        while len(drawn) < count:
            if not queue:
                queue.extend(
                    int(v) for v in self._rng.permutation(self._pools[pool])
                )
            while queue and len(drawn) < count:
                value = queue.pop(0)
                if value not in seen:
                    seen.add(value)
                    drawn.append(value)
                elif len(seen) >= pool_size:
                    # Pool smaller than the requested quota: duplicates are
                    # unavoidable, but every pool item must still appear.
                    drawn.append(value)
        return drawn

    def _quotas(self) -> dict[str, int]:
        """Negative bucket counts for the next batch."""
        remaining = self.neg_per_batch
        if remaining <= 0 or not self.buckets:
            return {}

        if remaining >= len(self.buckets):
            order = list(self.buckets)
            self._rng.shuffle(order)
            base, extra = divmod(remaining, len(order))
            quotas = {name: base for name in order}
            for name in order[:extra]:
                quotas[name] += 1
            return quotas

        # Very small batches cannot hold every bucket; pick a subset.
        chosen = self._rng.choice(
            len(self.buckets), size=remaining, replace=False
        )
        return {self.buckets[int(i)]: 1 for i in chosen}

    # -- iteration --------------------------------------------------------

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self) -> Iterator[list[int]]:
        for _ in range(self._num_batches):
            batch = self._take("positive", self.pos_per_batch)
            for bucket, count in self._quotas().items():
                batch.extend(self._take(bucket, count))
            if not batch:  # pragma: no cover - defensive
                continue
            self._rng.shuffle(batch)
            yield batch

    def set_epoch(self, epoch: int) -> None:
        """Reset RNG and pools for a reproducible epoch number."""
        self._rng = np.random.default_rng((self.seed, int(epoch)))
        self._queues = {key: [] for key in self._pools}


__all__ = [
    "ALL_BUCKETS",
    "FEATURE_SHAPE",
    "NEGATIVE_BUCKETS",
    "NOISE_SNR_DB",
    "POSITIVE_BUCKET",
    "POSITIVE_SHIFT_SAMPLES",
    "SAMPLE_RATE",
    "SPLITS",
    "WINDOW_SAMPLES",
    "BalancedBatchSampler",
    "KwsDataset",
    "load_manifest",
    "manifest_sha256",
    "read_audio_float32",
]
