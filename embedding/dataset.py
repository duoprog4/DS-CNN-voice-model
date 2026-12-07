"""Dataset plumbing for the voice-embedding (speaker verification) stage.

This module deliberately reuses the audio and feature code from the
key-phrase pipeline:

* :func:`training.dataset.read_audio_float32` reads the 16 kHz mono 16-bit
  WAV/FLAC files used by both LibriSpeech and the local KWS corpus, preserving
  absolute recording level;
* :func:`training.features.extract_log_mel` produces the fixed-scale
  ``(120, 40)`` log-mel window;
* :func:`training.augment.mix_noise` mixes additive noise at 5--20 dB SNR;
* any :class:`training.augment.AugmentPipeline` can be supplied through the
  ``augment=`` argument (only on the ``train`` split).

The module itself only depends on ``numpy``, ``soundfile``/``scipy`` pulled in
through those helpers, and the standard library.  It does not import PyTorch or
librosa.

Records
-------
All functions consume and produce *records*: plain dictionaries with at least

``path``
    Absolute (or resolvable) audio path.
``speaker_id``
    String speaker label.  ``"owner"`` is used for the device owner.
``source``
    Dataset provenance, ``"librispeech"`` or ``"kws"``.

Records returned by :func:`load_kws_speakers` additionally carry ``bucket``
and ``session`` so callers can inspect the original manifest label and split
the owner by recording session.  Functions that only need ``path`` and
``speaker_id`` ignore the extra keys.

Splits
------
:func:`split_speakers` is speaker-disjoint for ordinary speakers.  Speakers
named in ``keep_speakers_in_eval`` (``"owner"`` by default) are the documented
exception: their clips are split by session (or by individual clip when no
session is known) so the owner appears in train *and* evaluation.  That is what
lets the verifier test owner enrollment rather than only unseen speakers.
"""

from __future__ import annotations

import inspect
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from training.augment import mix_noise
from training.dataset import WINDOW_SAMPLES, read_audio_float32

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Audio sample rate fixed by the capture pipeline.
SAMPLE_RATE = 16000
#: Window length in seconds (matches training/features.py).
WINDOW_SECONDS = 1.2
#: Log-mel feature shape returned by :class:`SpeakerDataset`.
FEATURE_SHAPE = (1, 120, 40)
#: Recognised split names.
SPLITS = ("train", "val", "test")
#: Audio extensions accepted by :func:`scan_librispeech`.
AUDIO_SUFFIXES = (".wav", ".flac")
#: Additive-noise SNR range used for training augmentation.
NOISE_SNR_DB = (5.0, 20.0)

#: Speaker id used for every clip that belongs to the device owner.
OWNER_SPEAKER = "owner"
#: Manifest labels that map to the owner.
KWS_OWNER_LABELS = frozenset({"positive", "own_neg", "near_miss"})
#: Manifest label whose session is treated as a speaker identity.
KWS_OTHER_LABEL = "other_neg"
#: Manifest label that is never used for speaker training/evaluation.
KWS_NOISE_LABEL = "noise"

_MISSING = object()


# ---------------------------------------------------------------------------
# Record helpers
# ---------------------------------------------------------------------------


def _record_get(record: Any, key: str, default: Any = _MISSING) -> Any:
    """Read *key* from a mapping record or an attribute-style record."""
    if isinstance(record, Mapping):
        if key in record:
            return record[key]
    elif hasattr(record, key):
        return getattr(record, key)
    if default is _MISSING:
        raise KeyError(f"record has no {key!r} field: {record!r}")
    return default


def _record_path(record: Any) -> Path:
    value = _record_get(record, "path", None)
    if value is None:
        value = _record_get(record, "file")
    return Path(value)


def _record_speaker(record: Any) -> str:
    return str(_record_get(record, "speaker_id")).strip()


def _record_session(record: Any) -> str:
    value = _record_get(record, "session", "")
    return "" if value is None else str(value).strip()


def _sort_key(record: Any) -> tuple[str, str]:
    return (_record_speaker(record), str(_record_path(record)))


# ---------------------------------------------------------------------------
# LibriSpeech scanning
# ---------------------------------------------------------------------------


def _speaker_from_path(path: Path) -> str:
    """Derive a speaker id from a LibriSpeech-style path.

    Standard LibriSpeech file names look like ``19-198-0001.flac``: the
    speaker id is the prefix before the first ``-``.  Files without a ``-``
    (custom corpora) fall back to the parent folder name, then the stem.
    """
    stem = path.stem.strip()
    if "-" in stem:
        prefix = stem.split("-", 1)[0].strip()
        if prefix:
            return prefix
    parent = path.parent.name.strip()
    return parent or stem


def scan_librispeech(root_dir: str | Path) -> list[dict[str, Any]]:
    """Scan a LibriSpeech-style directory for ``.wav``/``.flac`` files.

    The directory may be a real LibriSpeech tree
    (``dev-clean/19/198/19-198-0001.flac``) or any nested folder structure.
    The speaker id is the file name prefix before the first ``-`` when present,
    otherwise the parent folder name.  See :func:`_speaker_from_path`.

    Parameters
    ----------
    root_dir:
        Directory to search recursively.

    Returns
    -------
    list of dicts
        ``{"path": str, "speaker_id": str, "source": "librispeech"}`` sorted by
        ``(speaker_id, path)`` for reproducible splits.  Paths are absolute.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"LibriSpeech directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"expected a directory: {root}")

    records: list[dict[str, Any]] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
            continue
        records.append(
            {
                "path": str(path.resolve()),
                "speaker_id": _speaker_from_path(path),
                "source": "librispeech",
            }
        )
    records.sort(key=_sort_key)
    return records


# ---------------------------------------------------------------------------
# KWS manifest speakers
# ---------------------------------------------------------------------------


def _is_tts_name(session: str, file_name: str) -> bool:
    """True when a manifest row looks like a TTS-generated clip."""
    return session.lower().startswith("tts_") or Path(
        file_name
    ).name.lower().startswith("tts_")


def load_kws_speakers(
    kws_root: str | Path,
    include_tts: bool = False,
) -> list[dict[str, Any]]:
    """Load speaker-labelled records from ``data/kws/manifest.csv``.

    Mapping rules (see ``training-spec.md``):

    ==================  ============================================
    manifest label      speaker id
    ==================  ============================================
    ``positive``        ``"owner"``
    ``own_neg``         ``"owner"``
    ``near_miss``       ``"owner"``
    ``other_neg``       the row's ``session`` (e.g. a LibriSpeech id)
    ``noise``           skipped
    ==================  ============================================

    TTS rows (session or file name starting with ``tts_``) are skipped unless
    ``include_tts=True``; they are useful to stress-test unseen-speaker
    generalisation but should not be mixed into ordinary speaker splits by
    default.

    ``kws_root`` may be the repository root, ``data/kws`` or a ``kws`` folder,
    matching :func:`training.dataset.load_manifest`.  The manifest hash is not
    verified here because speaker splits are rebuilt independently.

    Returns
    -------
    list of dicts
        ``{"path", "speaker_id", "source": "kws", "bucket", "session"}`` sorted
        by ``(speaker_id, path)``.  Audio files do not need to exist for this
        scan; :class:`SpeakerDataset` reads them when needed.
    """
    # Imported lazily so importing this module never requires the KWS manifest
    # machinery unless it is actually used.
    from training.dataset import load_manifest

    rows = load_manifest(kws_root, verify_hash=False)
    records: list[dict[str, Any]] = []

    for row in rows:
        label = str(row.get("label") or "").strip().lower()
        session = str(row.get("session") or "").strip()
        file_name = Path(str(row.get("file") or "")).name

        if label == KWS_NOISE_LABEL:
            continue
        if not include_tts and _is_tts_name(session, file_name):
            continue

        if label in KWS_OWNER_LABELS:
            speaker_id = OWNER_SPEAKER
        elif label == KWS_OTHER_LABEL:
            # LibriSpeech rows use ``librispeech_spk_<id>``; the imported
            # speakers use ``imp_01`` etc.  Without a session, fall back to the
            # file stem so every clip remains its own group.
            speaker_id = session or Path(str(row.get("file") or "")).stem
        else:
            # Unknown labels are not speaker-labelled data.
            continue

        path = Path(str(row.get("path") or ""))
        records.append(
            {
                "path": str(path.resolve()),
                "speaker_id": speaker_id,
                "source": "kws",
                "bucket": label,
                "session": session,
            }
        )

    records.sort(key=_sort_key)
    return records


# ---------------------------------------------------------------------------
# Speaker-disjoint splits
# ---------------------------------------------------------------------------


def _check_fraction(value: Any, name: str) -> float:
    try:
        fraction = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number, got {value!r}") from exc
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {fraction}")
    return fraction


def _allocate_counts(
    num_items: int, val_fraction: float, test_fraction: float
) -> tuple[int, int, int]:
    """Split *num_items* into train/val/test counts, reserving one for train.

    Returns ``(n_train, n_val, n_test)``.  When fewer than three items exist
    the evaluation shares are reduced (or dropped) so that train is never
    empty; with a single item it all goes to train.
    """
    if num_items <= 0:
        return 0, 0, 0
    if num_items == 1:
        return 1, 0, 0

    n_val = round(val_fraction * num_items)
    n_test = round(test_fraction * num_items)
    if val_fraction > 0.0:
        n_val = max(1, n_val)
    if test_fraction > 0.0:
        n_test = max(1, n_test)

    while num_items - n_val - n_test < 1:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
        else:  # pragma: no cover - defensive
            break
    return num_items - n_val - n_test, n_val, n_test


def _group_key(record: Any) -> str:
    """Grouping key used to split a kept speaker across train/eval.

    A manifest ``session`` wins; otherwise every clip is its own group.  This
    is deliberately clip-level granularity so LibriSpeech-style records (one
    utterance per file) still split across train and evaluation.
    """
    session = _record_session(record)
    if session:
        return session
    return _record_path(record).stem


def _group_records(records: Sequence[Any]) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = defaultdict(list)
    for record in records:
        groups[_group_key(record)].append(record)
    return dict(groups)


def _shuffled(rng: np.random.Generator, values: Sequence[Any]) -> list[Any]:
    order = rng.permutation(len(values))
    return [values[int(index)] for index in order]


def split_speakers(
    records: Iterable[Any],
    val_speakers: float = 0.1,
    test_speakers: float = 0.1,
    seed: int = 42,
    keep_speakers_in_eval: Sequence[str] = (OWNER_SPEAKER,),
) -> dict[str, list[dict[str, Any]]]:
    """Create speaker-disjoint train/val/test splits.

    Ordinary speakers are assigned wholly to one split.  Speakers listed in
    ``keep_speakers_in_eval`` are intentionally shared: their sessions (or
    individual clips when there is no session) are distributed across train,
    val and test, so e.g. ``owner`` can appear in every split and enrollment
    can be evaluated.  For kept speakers the split is session-disjoint, not
    speaker-disjoint.

    Parameters
    ----------
    records:
        Iterable of record mappings at least containing ``speaker_id`` and
        ``path`` (see the module docstring).
    val_speakers, test_speakers:
        Fraction of *ordinary* speakers assigned to validation/test.  A
        requested non-zero fraction gets at least one speaker/group when
        possible.  Train always keeps at least one speaker.
    seed:
        Seed for the deterministic shuffle.
    keep_speakers_in_eval:
        Speakers allowed to span splits by session.  Pass ``()`` for a fully
        speaker-disjoint split.

    Returns
    -------
    dict
        ``{"train": [...], "val": [...], "test": [...]}``.  Every input record
        appears exactly once across the three lists, and each list is sorted by
        ``(speaker_id, path)``.
    """
    val_fraction = _check_fraction(val_speakers, "val_speakers")
    test_fraction = _check_fraction(test_speakers, "test_speakers")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError(
            "val_speakers + test_speakers must be < 1.0, got "
            f"{val_fraction} + {test_fraction}"
        )

    materialised = list(records)
    keep = {str(value) for value in (keep_speakers_in_eval or ())}

    by_speaker: dict[str, list[Any]] = defaultdict(list)
    for record in materialised:
        by_speaker[_record_speaker(record)].append(record)

    rng = np.random.default_rng(seed)
    ordinary = sorted(speaker for speaker in by_speaker if speaker not in keep)
    kept = sorted(speaker for speaker in by_speaker if speaker in keep)
    ordinary = _shuffled(rng, ordinary)
    kept = _shuffled(rng, kept)

    n_train, n_val, n_test = _allocate_counts(
        len(ordinary), val_fraction, test_fraction
    )
    train_speakers = ordinary[:n_train]
    val_speakers_selected = ordinary[n_train : n_train + n_val]
    test_speakers_selected = ordinary[n_train + n_val : n_train + n_val + n_test]

    split_records: dict[str, list[Any]] = {"train": [], "val": [], "test": []}
    for speaker in train_speakers:
        split_records["train"].extend(by_speaker[speaker])
    for speaker in val_speakers_selected:
        split_records["val"].extend(by_speaker[speaker])
    for speaker in test_speakers_selected:
        split_records["test"].extend(by_speaker[speaker])

    # Kept speakers: allocate session/clip groups rather than whole speakers.
    for speaker in kept:
        groups = _group_records(by_speaker[speaker])
        keys = _shuffled(rng, sorted(groups))
        g_train, g_val, g_test = _allocate_counts(
            len(keys), val_fraction, test_fraction
        )
        for key in keys[:g_train]:
            split_records["train"].extend(groups[key])
        for key in keys[g_train : g_train + g_val]:
            split_records["val"].extend(groups[key])
        for key in keys[g_train + g_val : g_train + g_val + g_test]:
            split_records["test"].extend(groups[key])

    return {
        name: sorted(values, key=_sort_key)
        for name, values in split_records.items()
    }


# ---------------------------------------------------------------------------
# Window helpers
# ---------------------------------------------------------------------------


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


def _take_window(
    audio: np.ndarray, start: int, length: int = WINDOW_SAMPLES
) -> np.ndarray:
    """Take *length* samples from *start*, zero-padding either edge."""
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


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class SpeakerDataset:
    """A ``torch``/``numpy``-agnostic speaker-verification dataset.

    ``dataset[i]`` returns ``(mel, speaker_idx, speaker_id)`` where

    * ``mel`` is a contiguous ``(1, 120, 40)`` ``float32`` log-mel array;
    * ``speaker_idx`` is the integer class index in ``speaker_to_idx``;
    * ``speaker_id`` is the original string label (``"owner"``, ``"19"``, ...).

    ``records`` are assumed to already belong to ``split`` (the natural output
    of :func:`split_speakers`); ``split`` controls sampling and augmentation
    rather than filtering, so records without a ``split`` field work too.
    Training windows use a random crop of long clips and may be augmented;
    validation/test windows are deterministic center crops and are never
    augmented or noise-mixed.

    ``feature_fn`` defaults to :func:`training.features.extract_log_mel` and is
    imported lazily so this module can be used with a lightweight stub.
    ``augment`` may be a callable ``augment(window)`` / ``augment(window, meta)``
    or an object such as :class:`training.augment.AugmentPipeline` exposing
    ``apply_audio`` and optionally ``apply_spec``.  ``noise_paths`` is a pool
    of 16 kHz WAV/FLAC paths (or in-memory float arrays) mixed into training
    windows at 5--20 dB SNR.
    """

    #: How many recently used noise clips to keep decoded in memory.
    noise_cache_size = 32

    def __init__(
        self,
        records: Iterable[Any],
        split: str = "train",
        feature_fn: Callable[[np.ndarray], Any] | None = None,
        augment: Any | None = None,
        noise_paths: Sequence[str | Path | np.ndarray] | None = None,
        seed: int = 42,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")

        self.records = list(records)
        if not self.records:
            raise ValueError(f"no records for split {split!r}")
        self.split = split
        self.seed = int(seed)

        self.speakers = sorted({_record_speaker(record) for record in self.records})
        self.speaker_to_idx = {
            speaker: index for index, speaker in enumerate(self.speakers)
        }
        self.idx_to_speaker = {
            index: speaker for speaker, index in self.speaker_to_idx.items()
        }

        if feature_fn is None:
            from training.features import extract_log_mel

            feature_fn = extract_log_mel
        self.feature_fn = feature_fn

        # Validation/test data is never augmented or noise-mixed.
        self.augment = augment if split == "train" else None
        self.noise_paths: list[str | Path | np.ndarray] = []
        if split == "train" and noise_paths:
            self.noise_paths = list(noise_paths)

        self._rng = np.random.default_rng(self.seed)
        self._noise_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    # -- basic protocol ---------------------------------------------------

    def __len__(self) -> int:
        return len(self.records)

    @property
    def num_speakers(self) -> int:
        return len(self.speakers)

    @property
    def labels(self) -> list[int]:
        """Integer speaker label for each example, in dataset order."""
        return [
            self.speaker_to_idx[_record_speaker(record)]
            for record in self.records
        ]

    def speaker_counts(self) -> dict[str, int]:
        """Count examples per speaker id (handy for run logs)."""
        counts: dict[str, int] = {}
        for record in self.records:
            speaker = _record_speaker(record)
            counts[speaker] = counts.get(speaker, 0) + 1
        return counts

    def set_epoch(self, epoch: int) -> None:
        """Re-seed per-item randomness for a reproducible epoch."""
        self._rng = np.random.default_rng((self.seed, int(epoch)))

    # -- sampling ---------------------------------------------------------

    def _sample_window(self, audio: np.ndarray) -> np.ndarray:
        """Random crop for training, deterministic center crop otherwise."""
        num_samples = int(audio.size)
        if self.split == "train" and num_samples > WINDOW_SAMPLES:
            start = int(
                self._rng.integers(0, num_samples - WINDOW_SAMPLES + 1)
            )
        else:
            start = (num_samples - WINDOW_SAMPLES) // 2
        return _take_window(audio, start)

    # -- augmentation -----------------------------------------------------

    def _apply_audio_augment(
        self, window: np.ndarray, meta: dict[str, Any]
    ) -> np.ndarray:
        augment = self.augment
        if augment is None:
            return window

        if hasattr(augment, "apply_audio"):
            fn = augment.apply_audio
            pipeline = True
        elif callable(augment):
            fn = augment
            pipeline = False
        else:
            raise TypeError(
                "augment must be callable or expose apply_audio(); "
                f"got {type(augment)!r}"
            )

        try:
            parameters = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            parameters = {}

        if pipeline:
            kwargs: dict[str, Any] = {}
            if "rng" in parameters:
                kwargs["rng"] = self._rng
            output = fn(window, **kwargs)
        else:
            positional = [
                parameter
                for parameter in parameters.values()
                if parameter.kind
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
                "augment returned shape "
                f"{output.shape}, expected a 1-D waveform"
            )
        return output

    def _apply_spec_augment(self, mel: np.ndarray) -> np.ndarray:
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
        return candidate

    def _load_noise(self, source: str | Path | np.ndarray) -> np.ndarray:
        if isinstance(source, np.ndarray):
            return np.asarray(source, dtype=np.float32).reshape(-1)

        path = self._resolve_noise_path(source)
        key = str(path)
        cached = self._noise_cache.get(key)
        if cached is not None:
            self._noise_cache.move_to_end(key)
            return cached
        audio = read_audio_float32(path)
        self._noise_cache[key] = audio
        while len(self._noise_cache) > self.noise_cache_size:
            self._noise_cache.popitem(last=False)
        return audio

    def _add_noise(self, window: np.ndarray) -> np.ndarray:
        if not self.noise_paths:
            return window
        index = int(self._rng.integers(0, len(self.noise_paths)))
        noise = self._load_noise(self.noise_paths[index])
        if noise.size == 0:
            return window
        return mix_noise(
            window,
            noise,
            snr_min_db=NOISE_SNR_DB[0],
            snr_max_db=NOISE_SNR_DB[1],
            rng=self._rng,
        )

    # -- features ---------------------------------------------------------

    def _extract_features(self, window: np.ndarray) -> np.ndarray:
        output = self.feature_fn(window)
        if isinstance(output, tuple):
            output = output[0]
        mel = np.asarray(output, dtype=np.float32)

        if mel.ndim == 2:
            mel = mel[np.newaxis, ...]
        elif not (mel.ndim == 3 and mel.shape[0] == 1):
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

    def __getitem__(self, index: int) -> tuple[np.ndarray, int, str]:
        record = self.records[index]
        speaker_id = _record_speaker(record)
        path = _record_path(record)

        audio = read_audio_float32(path)
        window = self._sample_window(audio)

        meta: dict[str, Any] = {
            "path": str(path),
            "speaker_id": speaker_id,
            "source": str(_record_get(record, "source", "unknown")),
            "bucket": str(_record_get(record, "bucket", "")),
            "session": _record_session(record),
            "split": self.split,
        }

        window = self._apply_audio_augment(window, meta)
        window = _fit_window(window)
        window = self._add_noise(window)

        mel = self._extract_features(window)
        mel[0] = self._apply_spec_augment(mel[0])

        return mel, self.speaker_to_idx[speaker_id], speaker_id


# ---------------------------------------------------------------------------
# Verification pairs
# ---------------------------------------------------------------------------


def _speaker_groups(records: Sequence[Any]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[_record_speaker(record)].append(index)
    return dict(groups)


def _sample_same_speaker_pairs(
    records: Sequence[Any],
    groups: dict[str, list[int]],
    speakers: Sequence[str],
    count: int,
    rng: np.random.Generator,
) -> list[tuple[Any, Any, bool]]:
    if count <= 0 or not speakers:
        return []

    max_unique = sum(
        len(groups[speaker]) * (len(groups[speaker]) - 1) // 2
        for speaker in speakers
    )
    target_unique = min(count, max_unique)
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[Any, Any, bool]] = []

    def draw() -> tuple[int, int]:
        speaker = speakers[int(rng.integers(0, len(speakers)))]
        first, second = (
            int(value)
            for value in rng.choice(groups[speaker], size=2, replace=False)
        )
        return (first, second) if first < second else (second, first)

    attempts = 0
    limit = max(100, target_unique * 80)
    while len(pairs) < target_unique and attempts < limit:
        attempts += 1
        first, second = draw()
        key = (first, second)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((records[first], records[second], True))

    # Not enough distinct pairs (few clips): fall back to repeats so the
    # caller still gets the requested number of examples.
    while len(pairs) < count:
        first, second = draw()
        pairs.append((records[first], records[second], True))
    return pairs


def _sample_different_speaker_pairs(
    records: Sequence[Any],
    groups: dict[str, list[int]],
    speakers: Sequence[str],
    count: int,
    rng: np.random.Generator,
) -> list[tuple[Any, Any, bool]]:
    if count <= 0 or len(speakers) < 2:
        return []

    total = sum(len(groups[speaker]) for speaker in speakers)
    max_unique = total * (total - 1) // 2
    for speaker in speakers:
        size = len(groups[speaker])
        max_unique -= size * (size - 1) // 2
    target_unique = min(count, max_unique)

    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[Any, Any, bool]] = []

    def draw() -> tuple[int, int]:
        first_speaker, second_speaker = (
            speakers[int(value)]
            for value in rng.choice(len(speakers), size=2, replace=False)
        )
        first = int(
            groups[first_speaker][
                int(rng.integers(0, len(groups[first_speaker])))
            ]
        )
        second = int(
            groups[second_speaker][
                int(rng.integers(0, len(groups[second_speaker])))
            ]
        )
        return (first, second) if first < second else (second, first)

    attempts = 0
    limit = max(100, target_unique * 50)
    while len(pairs) < target_unique and attempts < limit:
        attempts += 1
        first, second = draw()
        key = (first, second)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((records[first], records[second], False))

    while len(pairs) < count:
        first, second = draw()
        pairs.append((records[first], records[second], False))
    return pairs


def build_verification_pairs(
    records: Iterable[Any],
    num_pairs: int = 1000,
    seed: int = 42,
) -> list[tuple[dict[str, Any], dict[str, Any], bool]]:
    """Build a balanced list of same/different-speaker verification pairs.

    Roughly half of the pairs are same-speaker (two distinct clips from one
    speaker) and half are different-speaker (clips from two distinct speakers).
    With an odd ``num_pairs`` the different-speaker half gets the extra pair.
    Pair order is shuffled, and the same seed always produces the same list.

    If a type is impossible (e.g. only one speaker, or every speaker has a
    single clip) the available type supplies all pairs instead of failing;
    callers that require both should check the returned booleans.

    Parameters
    ----------
    records:
        Iterable of record mappings with ``path`` and ``speaker_id``.
    num_pairs:
        Total number of pairs to return.
    seed:
        Seed for the deterministic sampler.

    Returns
    -------
    list of ``(record_a, record_b, same_speaker)`` tuples where the boolean is
    a plain Python ``bool``.
    """
    if isinstance(num_pairs, bool) or not isinstance(
        num_pairs, (int, np.integer)
    ):
        raise TypeError("num_pairs must be an integer")
    requested = int(num_pairs)
    if requested < 0:
        raise ValueError("num_pairs must be non-negative")

    materialised = list(records)
    if requested == 0 or not materialised:
        return []

    rng = np.random.default_rng(seed)
    groups = _speaker_groups(materialised)
    same_speakers = sorted(
        speaker for speaker, indices in groups.items() if len(indices) >= 2
    )
    all_speakers = sorted(groups)

    same_possible = bool(same_speakers)
    different_possible = len(all_speakers) >= 2
    if not same_possible and not different_possible:
        return []

    n_same = requested // 2
    n_different = requested - n_same
    if not same_possible:
        n_same, n_different = 0, requested
    elif not different_possible:
        n_same, n_different = requested, 0

    pairs = _sample_same_speaker_pairs(
        materialised, groups, same_speakers, n_same, rng
    )
    pairs.extend(
        _sample_different_speaker_pairs(
            materialised, groups, all_speakers, n_different, rng
        )
    )
    rng.shuffle(pairs)
    return pairs


__all__ = [
    "AUDIO_SUFFIXES",
    "FEATURE_SHAPE",
    "KWS_OTHER_LABEL",
    "KWS_OWNER_LABELS",
    "NOISE_SNR_DB",
    "OWNER_SPEAKER",
    "SAMPLE_RATE",
    "SPLITS",
    "WINDOW_SAMPLES",
    "WINDOW_SECONDS",
    "SpeakerDataset",
    "build_verification_pairs",
    "load_kws_speakers",
    "scan_librispeech",
    "split_speakers",
]
