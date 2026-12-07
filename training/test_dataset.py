"""Tests for :mod:`training.dataset`.

Everything here uses synthetic temporary WAVs; no real dataset, librosa or
PyTorch is required.  Run with::

    python -m pytest training/test_dataset.py -q
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow ``python -m pytest training/...``
    sys.path.insert(0, str(REPO_ROOT))

from training.dataset import (
    ALL_BUCKETS,
    NEGATIVE_BUCKETS,
    POSITIVE_BUCKET,
    POSITIVE_SHIFT_SAMPLES,
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    BalancedBatchSampler,
    KwsDataset,
    load_manifest,
    manifest_sha256,
    read_audio_float32,
)

TARGET = WINDOW_SAMPLES


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def write_wav(
    path: Path,
    samples: np.ndarray | bytes,
    *,
    samplerate: int = SAMPLE_RATE,
    channels: int = 1,
    sampwidth: int = 2,
) -> None:
    """Write *samples* as a WAV file (2-byte PCM unless sampwidth says otherwise)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if sampwidth == 2:
        data = np.asarray(samples, dtype=np.int16)
        if channels > 1:
            if data.ndim == 1:
                data = np.repeat(data[:, np.newaxis], channels, axis=1)
            payload = np.ascontiguousarray(data, dtype="<i2").tobytes()
        else:
            payload = np.ascontiguousarray(data.reshape(-1), dtype="<i2").tobytes()
    else:
        payload = bytes(samples)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(samplerate)
        handle.writeframes(payload)


def build_root(tmp_path: Path, clips: list[dict]) -> tuple[Path, list[dict], dict]:
    """Create a ``data/kws``-shaped directory with manifest + splits.json.

    Each clip dict has ``label``, ``session``, ``split`` and either ``audio``
    (an int16 array) or ``n`` (number of random samples to generate).
    Returns ``(root, rows, audios)`` where ``audios`` maps relative paths to
    the int16 arrays that were written.
    """
    root = tmp_path
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    audios: dict[str, np.ndarray] = {}

    for index, clip in enumerate(clips):
        label = clip["label"]
        session = clip["session"]
        split = clip["split"]
        if "audio" in clip:
            audio = np.asarray(clip["audio"], dtype=np.int16).reshape(-1)
        else:
            length = int(clip.get("n", TARGET))
            rng = np.random.default_rng(1000 + index)
            audio = rng.integers(-8000, 8001, size=length).astype(np.int16)
        rel = clip.get("file") or f"{label}/{session}_{index:03d}.wav"
        write_wav(root / rel, audio)
        audios[rel] = audio
        rows.append(
            {
                "file": rel,
                "label": label,
                "session": session,
                "samples": int(audio.size),
                "split": split,
            }
        )

    manifest = root / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["file", "label", "session", "samples", "split"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    splits = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "seed": 42,
    }
    (root / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    return root, rows, audios


def standard_clips() -> list[dict]:
    """Two train clips per bucket plus one val/test clip per bucket."""
    specs = [
        # (label, split, session, n)
        ("positive", "train", "session_01", 19200),
        ("positive", "train", "session_01", 30000),
        ("own_neg", "train", "neg_01", 24000),
        ("other_neg", "train", "librispeech_spk_1", 26000),
        ("noise", "train", "esc50_1", 22000),
        ("near_miss", "train", "near_01", 30000),
        ("positive", "val", "session_02", 30000),
        ("own_neg", "val", "neg_02", 20000),
        ("other_neg", "val", "librispeech_spk_2", 21000),
        ("noise", "val", "esc50_2", 23000),
        ("near_miss", "val", "near_02", 30000),
        ("positive", "test", "session_03", 25000),
        ("own_neg", "test", "neg_03", 18000),
        ("other_neg", "test", "librispeech_spk_3", 22000),
        ("noise", "test", "esc50_3", 20000),
        ("near_miss", "test", "near_03", 26000),
    ]
    return [
        {"label": label, "split": split, "session": session, "n": n}
        for label, split, session, n in specs
    ]


def row_audio(audios: dict, rows: list[dict], label: str, split: str | None = None) -> np.ndarray:
    row = next(
        r
        for r in rows
        if r["label"] == label and (split is None or r["split"] == split)
    )
    return audios[row["file"]]


def index_of(rows: list[dict], label: str, split: str | None = None) -> int:
    return next(
        i
        for i, r in enumerate(rows)
        if r["label"] == label and (split is None or r["split"] == split)
    )


def as_float(audio: np.ndarray) -> np.ndarray:
    return np.asarray(audio, dtype=np.int16).astype(np.float32) / 32768.0


def expected_take(audio: np.ndarray, start: int, length: int = TARGET) -> np.ndarray:
    """Independent reimplementation of the dataset's edge-padding window."""
    x = as_float(audio)
    n = x.size
    left = max(0, -start)
    right = max(0, start + length - n)
    padded = np.concatenate(
        (
            np.zeros(left, dtype=np.float32),
            x,
            np.zeros(right, dtype=np.float32),
        )
    )
    take_from = max(0, start)
    return padded[take_from : take_from + length]


def expected_center(audio: np.ndarray, length: int = TARGET) -> np.ndarray:
    x = as_float(audio)
    n = x.size
    if n >= length:
        start = (n - length) // 2
        segment = x[start : start + length]
        if segment.size < length:
            segment = np.concatenate(
                (segment, np.zeros(length - segment.size, dtype=np.float32))
            )
        return segment
    left = -((n - length) // 2)
    return np.concatenate(
        (
            np.zeros(left, dtype=np.float32),
            x,
            np.zeros(length - n - left, dtype=np.float32),
        )
    )


class FeatureRecorder:
    """A stub ``feature_fn`` that records the waveform it receives."""

    def __init__(self, shape: tuple[int, ...] = (120, 40)) -> None:
        self.shape = shape
        self.inputs: list[np.ndarray] = []
        self.calls = 0

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        self.inputs.append(np.array(audio, dtype=np.float32, copy=True))
        self.calls += 1
        return np.zeros(self.shape, dtype=np.float32)


# ---------------------------------------------------------------------------
# read_audio_float32
# ---------------------------------------------------------------------------


def test_read_audio_float32_scaling(tmp_path: Path) -> None:
    path = tmp_path / "scale.wav"
    samples = np.array([-32768, -16384, -1, 0, 1, 16384, 32767], dtype=np.int16)
    write_wav(path, samples)

    audio = read_audio_float32(path)
    assert audio.dtype == np.float32
    assert audio.shape == (7,)
    np.testing.assert_allclose(audio, samples.astype(np.float32) / 32768.0)
    assert float(audio.min()) >= -1.0
    assert float(audio.max()) < 1.0


def test_read_audio_rejects_wrong_sample_rate(tmp_path: Path) -> None:
    path = tmp_path / "8k.wav"
    write_wav(path, np.zeros(800, dtype=np.int16), samplerate=8000)
    with pytest.raises(ValueError, match="16000"):
        read_audio_float32(path)


def test_read_audio_rejects_stereo(tmp_path: Path) -> None:
    path = tmp_path / "stereo.wav"
    write_wav(path, np.zeros(400, dtype=np.int16), channels=2)
    with pytest.raises(ValueError, match="mono"):
        read_audio_float32(path)


def test_read_audio_rejects_non_pcm16(tmp_path: Path) -> None:
    path = tmp_path / "u8.wav"
    write_wav(path, b"\x80" * 400, sampwidth=1)
    with pytest.raises(ValueError, match="16-bit"):
        read_audio_float32(path)


def test_read_audio_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read"):
        read_audio_float32(tmp_path / "nope.wav")


# ---------------------------------------------------------------------------
# load_manifest
# ---------------------------------------------------------------------------


def test_load_manifest_all_rows_and_types(tmp_path: Path) -> None:
    root, written, _ = build_root(tmp_path, standard_clips())
    rows = load_manifest(root)

    assert len(rows) == len(written)
    assert [r["file"] for r in rows] == [r["file"] for r in written]
    first = rows[0]
    assert first["label"] == "positive"
    assert first["split"] == "train"
    assert isinstance(first["samples"], int)
    assert first["samples"] == 19200
    assert Path(first["path"]).is_file()
    assert Path(first["path"]).name == Path(first["file"]).name


def test_load_manifest_split_filter(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    for split in ("train", "val", "test"):
        rows = load_manifest(root, split)
        assert rows
        assert {r["split"] for r in rows} == {split}
    assert len(load_manifest(root, "train")) == 6
    assert len(load_manifest(root, "val")) == 5
    assert len(load_manifest(root, "test")) == 5


def test_load_manifest_invalid_split(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    with pytest.raises(ValueError, match="split must be one of"):
        load_manifest(root, "validation")


def test_load_manifest_verifies_sha256(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    payload = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    assert manifest_sha256(root / "manifest.csv") == payload["manifest_sha256"]
    assert len(load_manifest(root, verify_hash=True)) == 16


def test_load_manifest_hash_mismatch_raises(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    manifest = root / "manifest.csv"
    manifest.write_bytes(manifest.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="hash mismatch"):
        load_manifest(root, verify_hash=True)
    # Explicit opt-out still parses the (unchanged-content) manifest.
    assert len(load_manifest(root, verify_hash=False)) == 16


def test_load_manifest_requires_splits_json_for_verification(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    (root / "splits.json").unlink()
    with pytest.raises(FileNotFoundError, match="splits.json"):
        load_manifest(root)
    assert len(load_manifest(root, verify_hash=False)) == 16


def test_load_manifest_accepts_repo_root(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    kws = tmp_path / "data" / "kws"
    kws.mkdir(parents=True)
    for name in ("manifest.csv", "splits.json"):
        (root / name).replace(kws / name)

    # Refresh the hash-independent checks: both root styles must work.
    rows_from_repo = load_manifest(tmp_path)
    rows_from_kws = load_manifest(kws)
    assert len(rows_from_repo) == len(rows_from_kws) == 16
    assert rows_from_repo[0]["file"] == rows_from_kws[0]["file"]


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "kws" / "manifest.csv").is_file()
    or not (REPO_ROOT / "data" / "kws" / "splits.json").is_file(),
    reason="real dataset manifest not present",
)
def test_real_manifest_hash_and_split_counts() -> None:
    splits_path = REPO_ROOT / "data" / "kws" / "splits.json"
    payload = json.loads(splits_path.read_text(encoding="utf-8"))
    rows = load_manifest(REPO_ROOT)  # repo-root resolution + hash check

    expected_total = sum(
        count for per_split in payload["counts"].values() for count in per_split.values()
    )
    assert len(rows) == expected_total
    expected_by_split: dict[str, int] = {}
    for per_split in payload["counts"].values():
        for split, count in per_split.items():
            expected_by_split[split] = expected_by_split.get(split, 0) + count
    for split, expected in expected_by_split.items():
        assert len(load_manifest(REPO_ROOT, split)) == expected
    assert manifest_sha256(REPO_ROOT / "data" / "kws" / "manifest.csv") == payload[
        "manifest_sha256"
    ]


# ---------------------------------------------------------------------------
# KwsDataset: basic contract
# ---------------------------------------------------------------------------


def test_dataset_returns_shape_label_and_meta(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    recorder = FeatureRecorder()
    dataset = KwsDataset(train_rows, root, "train", feature_fn=recorder)

    assert len(dataset) == 6
    assert dataset.bucket_counts() == {
        "positive": 2,
        "own_neg": 1,
        "other_neg": 1,
        "noise": 1,
        "near_miss": 1,
    }

    for bucket in ALL_BUCKETS:
        index = index_of(train_rows, bucket)
        calls_before = len(recorder.inputs)
        mel, label, meta = dataset[index]

        assert mel.shape == (1, 120, 40)
        assert mel.dtype == np.float32
        expected_label = 1.0 if bucket == POSITIVE_BUCKET else 0.0
        assert label == expected_label
        assert meta["bucket"] == bucket
        assert meta["label_id"] == expected_label
        assert meta["split"] == "train"
        assert meta["sample_rate"] == 16000
        assert meta["window_samples"] == TARGET
        assert isinstance(meta["start_sample"], int)
        assert meta["num_samples"] == train_rows[index]["samples"]
        assert Path(meta["path"]).is_file()
        assert len(recorder.inputs) == calls_before + 1
        assert recorder.inputs[-1].shape == (TARGET,)
        assert recorder.inputs[-1].dtype == np.float32


def test_dataset_accepts_batched_and_tuple_feature_output(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    index = index_of(train_rows, "positive")

    batched = FeatureRecorder(shape=(1, 120, 40))
    mel, _, _ = KwsDataset(train_rows, root, "train", feature_fn=batched)[index]
    assert mel.shape == (1, 120, 40)

    class TupleFeature:
        def __call__(self, audio: np.ndarray):
            return np.ones((120, 40), dtype=np.float32), {"hop": 160}

    mel, _, _ = KwsDataset(train_rows, root, "train", feature_fn=TupleFeature())[index]
    assert mel.shape == (1, 120, 40)
    assert np.all(mel == 1.0)

    bad = FeatureRecorder(shape=(10, 20))
    with pytest.raises(ValueError, match="expected"):
        KwsDataset(train_rows, root, "train", feature_fn=bad)[index]


def test_dataset_filters_rows_by_split(tmp_path: Path) -> None:
    root, all_rows, _ = build_root(tmp_path, standard_clips())
    recorder = FeatureRecorder()
    dataset = KwsDataset(all_rows, root, "val", feature_fn=recorder)

    assert len(dataset) == 5
    assert set(dataset.labels) == set(ALL_BUCKETS)
    for index in range(len(dataset)):
        _, _, meta = dataset[index]
        assert meta["split"] == "val"
        assert "session_02" in meta["session"] or meta["session"].startswith(
            ("neg_02", "librispeech_spk_2", "esc50_2", "near_02")
        )


def test_dataset_rejects_empty_split(tmp_path: Path) -> None:
    clips = [
        {"label": "positive", "session": "s1", "split": "train", "n": TARGET},
    ]
    root, _, _ = build_root(tmp_path, clips)
    with pytest.raises(ValueError, match="no manifest rows"):
        KwsDataset(load_manifest(root), root, "test", feature_fn=FeatureRecorder())


def test_default_feature_fn_is_imported_lazily(tmp_path: Path, monkeypatch) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")

    module = types.ModuleType("training.features")
    calls: list[tuple[int, ...]] = []

    def fake_extract_log_mel(audio: np.ndarray) -> np.ndarray:
        calls.append(np.asarray(audio).shape)
        return np.zeros((120, 40), dtype=np.float32)

    module.extract_log_mel = fake_extract_log_mel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "training.features", module)

    dataset = KwsDataset(train_rows, root, "train")  # feature_fn omitted
    mel, label, _ = dataset[index_of(train_rows, "positive")]

    assert dataset.feature_fn is fake_extract_log_mel
    assert calls == [(TARGET,)]
    assert mel.shape == (1, 120, 40)
    assert label == 1.0


# ---------------------------------------------------------------------------
# KwsDataset: window sampling (spec 2.1)
# ---------------------------------------------------------------------------


def test_val_windows_are_deterministic_and_centered(tmp_path: Path) -> None:
    root, _, audios = build_root(tmp_path, standard_clips())
    val_rows = load_manifest(root, "val")
    index = index_of(val_rows, "positive")
    recorder = FeatureRecorder()
    dataset = KwsDataset(val_rows, root, "val", feature_fn=recorder)

    first = dataset[index]
    second = dataset[index]

    assert first[2]["start_sample"] == second[2]["start_sample"] == 5400
    np.testing.assert_array_equal(recorder.inputs[0], recorder.inputs[1])
    np.testing.assert_array_equal(
        recorder.inputs[0], expected_center(row_audio(audios, val_rows, "positive"))
    )


def test_val_ignores_augment_and_noise(tmp_path: Path) -> None:
    root, _, audios = build_root(tmp_path, standard_clips())
    val_rows = load_manifest(root, "val")
    index = index_of(val_rows, "positive")
    noise_rel = val_rows[index_of(val_rows, "noise")]["file"]
    recorder = FeatureRecorder()

    def exploding_augment(window: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise AssertionError("augment must not run on validation data")

    dataset = KwsDataset(
        val_rows,
        root,
        "val",
        feature_fn=recorder,
        augment=exploding_augment,
        noise_paths=[noise_rel],
    )
    _, _, meta = dataset[index]

    assert dataset.augment is None
    assert "noise" not in meta
    np.testing.assert_array_equal(
        recorder.inputs[0], expected_center(row_audio(audios, val_rows, "positive"))
    )


def test_train_windows_reproducible_with_seed(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")

    def collect(seed: int) -> tuple[np.ndarray, list[int]]:
        recorder = FeatureRecorder()
        dataset = KwsDataset(train_rows, root, "train", feature_fn=recorder, seed=seed)
        starts = [dataset[i][2]["start_sample"] for i in range(len(dataset))]
        return np.stack(recorder.inputs), starts

    windows_a, starts_a = collect(7)
    windows_b, starts_b = collect(7)
    windows_c, starts_c = collect(8)

    np.testing.assert_array_equal(windows_a, windows_b)
    assert starts_a == starts_b
    assert starts_a != starts_c
    assert not np.array_equal(windows_a, windows_c)


def test_positive_train_shift_is_within_200ms_and_varies(tmp_path: Path) -> None:
    root, _, audios = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    index = next(
        i
        for i, r in enumerate(train_rows)
        if r["label"] == "positive" and r["samples"] == 19200
    )
    recorder = FeatureRecorder()
    dataset = KwsDataset(train_rows, root, "train", feature_fn=recorder, seed=3)
    audio = audios[train_rows[index]["file"]]

    starts: list[int] = []
    for observation in range(60):
        _, _, meta = dataset[index]
        start = meta["start_sample"]
        starts.append(start)
        assert -POSITIVE_SHIFT_SAMPLES <= start <= POSITIVE_SHIFT_SAMPLES
        np.testing.assert_array_equal(recorder.inputs[observation], expected_take(audio, start))

    assert len(set(starts)) > 10
    # A positive shift leaves leading zeros; a negative shift trailing zeros.
    positive_shift = next(s for s in starts if s > 0)
    negative_shift = next(s for s in starts if s < 0)
    assert positive_shift <= POSITIVE_SHIFT_SAMPLES
    assert -negative_shift <= POSITIVE_SHIFT_SAMPLES


def test_positive_long_clip_uses_random_crop_inside_clip(tmp_path: Path) -> None:
    root, _, audios = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    index = next(
        i
        for i, r in enumerate(train_rows)
        if r["label"] == "positive" and r["samples"] == 30000
    )
    recorder = FeatureRecorder()
    dataset = KwsDataset(train_rows, root, "train", feature_fn=recorder, seed=4)
    audio = audios[train_rows[index]["file"]]

    starts = []
    for observation in range(40):
        _, _, meta = dataset[index]
        start = meta["start_sample"]
        starts.append(start)
        assert 0 <= start <= 30000 - TARGET
        assert abs(start - (30000 - TARGET) // 2) <= POSITIVE_SHIFT_SAMPLES
        np.testing.assert_array_equal(recorder.inputs[observation], expected_take(audio, start))

    assert len(set(starts)) > 10


def test_negative_train_uses_random_crop(tmp_path: Path) -> None:
    root, _, audios = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    index = next(
        i
        for i, r in enumerate(train_rows)
        if r["label"] == "other_neg" and r["samples"] == 26000
    )
    max_start = 26000 - TARGET
    recorder = FeatureRecorder()
    dataset = KwsDataset(train_rows, root, "train", feature_fn=recorder, seed=5)
    audio = row_audio(audios, train_rows, "other_neg")

    starts = []
    for observation in range(30):
        _, _, meta = dataset[index]
        start = meta["start_sample"]
        starts.append(start)
        assert 0 <= start <= max_start
        np.testing.assert_array_equal(recorder.inputs[observation], expected_take(audio, start))

    assert len(set(starts)) > 10


def test_near_miss_is_centered_in_train_and_val(tmp_path: Path) -> None:
    root, _, audios = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    val_rows = load_manifest(root, "val")
    train_index = index_of(train_rows, "near_miss")
    val_index = index_of(val_rows, "near_miss")

    train_recorder = FeatureRecorder()
    train_dataset = KwsDataset(
        train_rows, root, "train", feature_fn=train_recorder, seed=6
    )
    train_audio = row_audio(audios, train_rows, "near_miss")
    for observation in range(10):
        _, _, meta = train_dataset[train_index]
        assert meta["start_sample"] == 5400
        np.testing.assert_array_equal(
            train_recorder.inputs[observation], expected_center(train_audio)
        )

    val_recorder = FeatureRecorder()
    val_dataset = KwsDataset(val_rows, root, "val", feature_fn=val_recorder)
    val_audio = row_audio(audios, val_rows, "near_miss")
    _, _, val_meta = val_dataset[val_index]
    assert val_meta["start_sample"] == 5400
    np.testing.assert_array_equal(val_recorder.inputs[0], expected_center(val_audio))


def test_neg_shift_ms_shifts_train_near_miss_only(tmp_path: Path) -> None:
    """neg_shift_ms shifts near_miss in train only; val stays centred."""
    root, _, audios = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    val_rows = load_manifest(root, "val")
    train_index = index_of(train_rows, "near_miss")
    val_index = index_of(val_rows, "near_miss")
    train_audio = row_audio(audios, train_rows, "near_miss")
    val_audio = row_audio(audios, val_rows, "near_miss")
    center = (int(train_audio.size) - TARGET) // 2

    # Default neg_shift_ms=0.0 keeps near_miss centered in train.
    default_recorder = FeatureRecorder()
    default_ds = KwsDataset(
        train_rows, root, "train", feature_fn=default_recorder, seed=11
    )
    for _ in range(10):
        _, _, meta = default_ds[train_index]
        assert meta["start_sample"] == center
        np.testing.assert_array_equal(
            default_recorder.inputs[-1], expected_center(train_audio)
        )

    # neg_shift_ms=300.0 produces varied non-center offsets in train.
    shifted_recorder = FeatureRecorder()
    shifted_ds = KwsDataset(
        train_rows,
        root,
        "train",
        feature_fn=shifted_recorder,
        seed=12,
        neg_shift_ms=300.0,
    )
    shift_samples = round(300.0 * SAMPLE_RATE / 1000.0)
    starts: list[int] = []
    for _ in range(60):
        _, _, meta = shifted_ds[train_index]
        start = meta["start_sample"]
        starts.append(start)
        assert abs(start - center) <= shift_samples
        np.testing.assert_array_equal(
            shifted_recorder.inputs[-1], expected_take(train_audio, start)
        )
    # At least some starts must differ from the center and from each other.
    assert any(s != center for s in starts)
    assert len(set(starts)) > 10

    # val split stays centered even when neg_shift_ms=300.0.
    val_recorder = FeatureRecorder()
    val_ds = KwsDataset(
        val_rows,
        root,
        "val",
        feature_fn=val_recorder,
        neg_shift_ms=300.0,
    )
    _, _, val_meta = val_ds[val_index]
    assert val_meta["start_sample"] == (int(val_audio.size) - TARGET) // 2
    np.testing.assert_array_equal(
        val_recorder.inputs[0], expected_center(val_audio)
    )

    # Negative neg_shift_ms raises ValueError.
    with pytest.raises(ValueError, match="neg_shift_ms"):
        KwsDataset(
            train_rows,
            root,
            "train",
            feature_fn=FeatureRecorder(),
            neg_shift_ms=-1.0,
        )


def test_short_clips_are_centered_and_zero_padded(tmp_path: Path) -> None:
    clips = [
        {"label": "positive", "session": "s1", "split": "train", "n": 8000},
        {"label": "own_neg", "session": "n1", "split": "train", "n": 8000},
    ]
    root, _, audios = build_root(tmp_path, clips)
    rows = load_manifest(root, "train")
    recorder = FeatureRecorder()
    dataset = KwsDataset(rows, root, "train", feature_fn=recorder, seed=9)
    short = 8000

    for index, bucket in enumerate(("positive", "own_neg")):
        _mel, label, meta = dataset[index]
        start = meta["start_sample"]
        assert start < 0
        offset = -start
        assert 0 <= offset <= TARGET - short
        window = recorder.inputs[index]
        assert window.shape == (TARGET,)
        np.testing.assert_array_equal(window[offset : offset + short], as_float(audios[rows[index]["file"]]))
        assert np.all(window[:offset] == 0.0)
        assert np.all(window[offset + short :] == 0.0)
        assert label == (1.0 if bucket == "positive" else 0.0)


# ---------------------------------------------------------------------------
# KwsDataset: augmentation hooks
# ---------------------------------------------------------------------------


def test_augment_receives_meta_and_only_runs_on_train(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    val_rows = load_manifest(root, "val")
    index = index_of(train_rows, "positive")
    seen: list[dict] = []

    def augment(window: np.ndarray, meta: dict) -> np.ndarray:
        seen.append(dict(meta))
        assert window.shape == (TARGET,)
        return np.zeros_like(window)

    recorder = FeatureRecorder()
    dataset = KwsDataset(train_rows, root, "train", feature_fn=recorder, augment=augment)
    _, _, meta = dataset[index]

    assert len(seen) == 1
    assert seen[0]["bucket"] == "positive"
    assert seen[0]["start_sample"] == meta["start_sample"]
    assert np.all(recorder.inputs[-1] == 0.0)

    val_recorder = FeatureRecorder()
    val_dataset = KwsDataset(
        val_rows, root, "val", feature_fn=val_recorder, augment=augment
    )
    val_dataset[0]
    assert len(seen) == 1  # val augment ignored


def test_augment_output_is_resized_to_the_window(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    index = index_of(train_rows, "positive")
    recorder = FeatureRecorder()

    dataset = KwsDataset(
        train_rows,
        root,
        "train",
        feature_fn=recorder,
        augment=lambda window: window[:1000],
    )
    dataset[index]

    audio = recorder.inputs[-1]
    assert audio.shape == (TARGET,)
    left = (TARGET - 1000) // 2
    assert np.all(audio[:left] == 0.0)
    assert np.all(audio[left + 1000 :] == 0.0)


def test_augment_pipeline_object_audio_and_spec_hooks(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    index = index_of(train_rows, "positive")

    class FakePipeline:
        def __init__(self) -> None:
            self.audio_calls = 0
            self.spec_calls = 0

        def apply_audio(self, audio: np.ndarray, rng=None) -> np.ndarray:
            self.audio_calls += 1
            assert rng is not None
            assert audio.shape == (TARGET,)
            return audio

        def apply_spec(self, mel: np.ndarray, rng=None) -> np.ndarray:
            self.spec_calls += 1
            assert rng is not None
            assert mel.shape == (120, 40)
            return np.full_like(mel, 0.5)

    pipeline = FakePipeline()
    recorder = FeatureRecorder()
    dataset = KwsDataset(
        train_rows, root, "train", feature_fn=recorder, augment=pipeline
    )
    mel, _, _ = dataset[index]

    assert pipeline.audio_calls == 1
    assert pipeline.spec_calls == 1
    assert np.all(mel == 0.5)


# ---------------------------------------------------------------------------
# KwsDataset: additive noise
# ---------------------------------------------------------------------------


def test_noise_paths_mix_noise_in_train_only(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    val_rows = load_manifest(root, "val")
    pos_index = index_of(train_rows, "positive")
    noise_rel = next(
        r["file"] for r in train_rows if r["label"] == "noise"
    )

    clean_recorder = FeatureRecorder()
    noisy_recorder = FeatureRecorder()
    clean = KwsDataset(
        train_rows, root, "train", feature_fn=clean_recorder, seed=5
    )
    noisy = KwsDataset(
        train_rows,
        root,
        "train",
        feature_fn=noisy_recorder,
        seed=5,
        noise_paths=[noise_rel],
    )

    _, _, clean_meta = clean[pos_index]
    _, _, noisy_meta = noisy[pos_index]

    assert "noise" not in clean_meta
    assert clean_meta["start_sample"] == noisy_meta["start_sample"]
    assert Path(noisy_meta["noise"]).name == Path(noise_rel).name
    assert 5.0 <= noisy_meta["snr_db"] <= 20.0
    assert not np.array_equal(clean_recorder.inputs[-1], noisy_recorder.inputs[-1])
    assert np.max(np.abs(noisy_recorder.inputs[-1])) <= 1.0

    val_recorder = FeatureRecorder()
    val_dataset = KwsDataset(
        val_rows,
        root,
        "val",
        feature_fn=val_recorder,
        noise_paths=[noise_rel],
    )
    _, _, val_meta = val_dataset[0]
    assert "noise" not in val_meta


def test_noise_accepts_in_memory_arrays(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    index = index_of(train_rows, "positive")
    recorder = FeatureRecorder()
    noise = (0.05 * np.sin(np.linspace(0, 200, 4000))).astype(np.float32)

    dataset = KwsDataset(
        train_rows,
        root,
        "train",
        feature_fn=recorder,
        noise_paths=[noise],
    )
    _, _, meta = dataset[index]

    assert meta["noise"].startswith("<array:")
    assert 5.0 <= meta["snr_db"] <= 20.0


def test_noise_probability_and_skip_noise_bucket(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    train_rows = load_manifest(root, "train")
    pos_index = index_of(train_rows, "positive")
    noise_index = index_of(train_rows, "noise")
    noise_rel = next(r["file"] for r in train_rows if r["label"] == "noise")

    # p_noise=0.0 never adds noise
    ds_zero = KwsDataset(
        train_rows,
        root,
        "train",
        feature_fn=FeatureRecorder(),
        noise_paths=[noise_rel],
        seed=7,
        p_noise=0.0,
    )
    _, _, meta_zero = ds_zero[pos_index]
    assert "noise" not in meta_zero

    # Noise bucket clips are never double-noised even when p_noise=1.0
    ds_one = KwsDataset(
        train_rows,
        root,
        "train",
        feature_fn=FeatureRecorder(),
        noise_paths=[noise_rel],
        seed=7,
        p_noise=1.0,
    )
    _, _, meta_noise_bucket = ds_one[noise_index]
    assert "noise" not in meta_noise_bucket

    # Intermediate p_noise produces a mix of clean and noisy positives
    ds_half = KwsDataset(
        train_rows,
        root,
        "train",
        feature_fn=FeatureRecorder(),
        noise_paths=[noise_rel],
        seed=7,
        p_noise=0.5,
    )
    noisy_flags = ["noise" in ds_half[pos_index][2] for _ in range(30)]
    assert any(noisy_flags) and not all(noisy_flags)

    with pytest.raises(ValueError, match="p_noise"):
        KwsDataset(train_rows, root, "train", feature_fn=FeatureRecorder(), p_noise=1.5)


# ---------------------------------------------------------------------------
# BalancedBatchSampler
# ---------------------------------------------------------------------------


def balanced_labels() -> list[str]:
    return (
        ["positive"] * 20
        + ["own_neg"] * 30
        + ["other_neg"] * 40
        + ["noise"] * 25
        + ["near_miss"] * 12
    )


def test_sampler_batches_mix_positives_and_all_negative_buckets() -> None:
    labels = balanced_labels()
    sampler = BalancedBatchSampler(labels, batch_size=32, neg_ratio=6, seed=1)
    batches = list(sampler)

    assert len(sampler) == 4  # 20 positives / 5 per batch
    assert len(batches) == 4
    for batch in batches:
        assert len(batch) == 32
        assert len(set(batch)) == 32
        positives = sum(labels[i] == "positive" for i in batch)
        negatives = len(batch) - positives
        assert positives >= 1
        assert 4.0 <= negatives / positives <= 8.0
        present = {labels[i] for i in batch if labels[i] != "positive"}
        assert present == set(NEGATIVE_BUCKETS)


def test_sampler_covers_each_positive_once_per_epoch() -> None:
    labels = balanced_labels()
    sampler = BalancedBatchSampler(labels, batch_size=32, neg_ratio=6, seed=12)
    seen: set[int] = set()
    for batch in sampler:
        seen.update(i for i in batch if labels[i] == "positive")
    expected = {i for i, label in enumerate(labels) if label == "positive"}
    assert seen == expected


def test_sampler_is_reproducible_per_seed() -> None:
    labels = balanced_labels()
    first = list(BalancedBatchSampler(labels, seed=1))
    second = list(BalancedBatchSampler(labels, seed=1))
    third = list(BalancedBatchSampler(labels, seed=2))

    assert first == second
    assert first != third


def test_sampler_set_epoch_resets_sequence() -> None:
    sampler = BalancedBatchSampler(balanced_labels(), seed=3)
    sampler.set_epoch(5)
    first = list(sampler)
    sampler.set_epoch(5)
    second = list(sampler)
    assert first == second


def test_sampler_small_batches_still_mix_all_buckets() -> None:
    labels = balanced_labels()
    sampler = BalancedBatchSampler(labels, batch_size=8, neg_ratio=6, seed=4)

    assert sampler.pos_per_batch == 1
    assert sampler.neg_per_batch == 7
    for batch in sampler:
        assert len(batch) == 8
        positives = sum(labels[i] == "positive" for i in batch)
        assert positives == 1
        present = {labels[i] for i in batch if labels[i] != "positive"}
        assert present == set(NEGATIVE_BUCKETS)


def test_sampler_accepts_binary_labels() -> None:
    labels = [1] * 10 + [0] * 60
    sampler = BalancedBatchSampler(labels, batch_size=16, neg_ratio=6, seed=6)

    assert sampler.buckets == ("other_neg",)
    batches = list(sampler)
    assert batches
    for batch in batches:
        positives = sum(int(labels[i]) for i in batch)
        negatives = len(batch) - positives
        assert positives >= 1
        assert 4.0 <= negatives / positives <= 8.0


def test_sampler_handles_missing_buckets() -> None:
    labels = ["positive"] * 10 + ["noise"] * 20
    sampler = BalancedBatchSampler(labels, batch_size=8, neg_ratio=6, seed=7)

    assert sampler.buckets == ("noise",)
    for batch in sampler:
        assert sum(labels[i] == "positive" for i in batch) >= 1
        assert any(labels[i] == "noise" for i in batch)


def test_sampler_accepts_dataset_object(tmp_path: Path) -> None:
    root, _, _ = build_root(tmp_path, standard_clips())
    dataset = KwsDataset(
        load_manifest(root, "train"), root, "train", feature_fn=FeatureRecorder()
    )
    sampler = BalancedBatchSampler(dataset, batch_size=4, neg_ratio=6, seed=8)
    batches = list(sampler)
    assert batches
    assert all(0 <= i < len(dataset) for batch in batches for i in batch)


def test_sampler_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="empty"):
        BalancedBatchSampler([])
    with pytest.raises(ValueError, match="batch_size"):
        BalancedBatchSampler([1, 0], batch_size=1)
    with pytest.raises(ValueError, match="neg_ratio"):
        BalancedBatchSampler([1, 0], neg_ratio=0)
    with pytest.raises(ValueError, match="batches_per_epoch"):
        BalancedBatchSampler([1, 0], batches_per_epoch=0)


def test_sampler_batches_per_epoch_override() -> None:
    labels = balanced_labels()
    sampler = BalancedBatchSampler(
        labels, batch_size=32, neg_ratio=6, seed=1, batches_per_epoch=15
    )
    batches = list(sampler)
    assert len(sampler) == 15
    assert len(batches) == 15
    for batch in batches:
        assert len(batch) == 32
        positives = sum(labels[i] == "positive" for i in batch)
        negatives = len(batch) - positives
        assert 4.0 <= negatives / positives <= 8.0
        present = {labels[i] for i in batch if labels[i] != "positive"}
        assert present == set(NEGATIVE_BUCKETS)
