"""Offline tests for :mod:`embedding.dataset`.

Everything here uses synthetic temporary WAV/FLAC files; no real LibriSpeech
corpus, librosa or PyTorch is required.  Run with::

    python -m pytest embedding/test_dataset.py -q
"""

from __future__ import annotations

import csv
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow ``python -m pytest embedding/...``
    sys.path.insert(0, str(REPO_ROOT))

from embedding.dataset import (
    FEATURE_SHAPE,
    OWNER_SPEAKER,
    SAMPLE_RATE,
    SPLITS,
    WINDOW_SAMPLES,
    SpeakerDataset,
    build_verification_pairs,
    load_kws_speakers,
    scan_librispeech,
    split_speakers,
)
from training.dataset import read_audio_float32

TARGET = WINDOW_SAMPLES


# ---------------------------------------------------------------------------
# Synthetic audio helpers
# ---------------------------------------------------------------------------


def random_samples(n: int = TARGET, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(-8000, 8001, size=n, dtype=np.int16)


def write_wav(path: Path, samples: np.ndarray | None = None, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = random_samples(seed=seed) if samples is None else samples
    payload = np.asarray(data, dtype=np.int16).reshape(-1).tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(payload)


def write_flac(path: Path, samples: np.ndarray | None = None, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = random_samples(seed=seed) if samples is None else samples
    sf.write(
        str(path),
        np.asarray(data, dtype=np.int16),
        SAMPLE_RATE,
        subtype="PCM_16",
    )


def write_audio(path: Path, samples: np.ndarray | None = None, seed: int = 0) -> None:
    if path.suffix.lower() == ".flac":
        write_flac(path, samples, seed)
    else:
        write_wav(path, samples, seed)


def expected_center(audio: np.ndarray) -> np.ndarray:
    """Independent reimplementation of the centered window in the dataset."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    start = (x.size - TARGET) // 2
    left = max(0, -start)
    right = max(0, start + TARGET - x.size)
    padded = np.concatenate(
        (np.zeros(left, dtype=np.float32), x, np.zeros(right, dtype=np.float32))
    )
    offset = max(0, start)
    return padded[offset : offset + TARGET]


def record(path: Path, speaker_id: str, source: str = "test", session: str = "") -> dict:
    value = {
        "path": str(path),
        "speaker_id": speaker_id,
        "source": source,
    }
    if session:
        value["session"] = session
    return value


def fake_records(spec: list[tuple[str, int]], sessions: bool = False) -> list[dict]:
    """Build records with plausible paths but no audio on disk."""
    records: list[dict] = []
    for speaker, count in spec:
        for index in range(count):
            value = {
                "path": f"/corpus/{speaker}/{speaker}_{index:03d}.wav",
                "speaker_id": speaker,
                "source": "test",
            }
            if sessions:
                value["session"] = f"{speaker}_session_{index // 2}"
            records.append(value)
    return records


def audio_records(tmp_path: Path) -> list[dict]:
    """Write a small multi-speaker corpus and return its records."""
    root = tmp_path / "audio"
    specs = [
        (OWNER_SPEAKER, 3, 26000),
        ("alice", 2, 26000),
        ("bob", 1, 8000),
    ]
    records: list[dict] = []
    seed = 0
    for speaker, count, length in specs:
        for index in range(count):
            path = root / speaker / f"{speaker}_{index:03d}.wav"
            write_wav(path, random_samples(length, seed=seed))
            seed += 1
            records.append(
                record(path, speaker, session=f"{speaker}_session_{index}")
            )
    return records


def kws_rows() -> list[dict]:
    return [
        {
            "file": "positive/session_02_utt_001.wav",
            "label": "positive",
            "session": "session_02",
        },
        {
            "file": "own_neg/neg_01_utt_001.wav",
            "label": "own_neg",
            "session": "neg_01",
        },
        {
            "file": "near_miss/near_01_utt_001.wav",
            "label": "near_miss",
            "session": "near_01",
        },
        {
            "file": "other_neg/librispeech_spk_19_0001.wav",
            "label": "other_neg",
            "session": "librispeech_spk_19",
        },
        {
            "file": "other_neg/imp_01_utt_001.wav",
            "label": "other_neg",
            "session": "imp_01",
        },
        {
            "file": "other_neg/tts_en_au_natashaneural_001.wav",
            "label": "other_neg",
            "session": "tts_en_au_natashaneural",
        },
        {
            "file": "other_neg/tts_sneaky_001.wav",
            "label": "other_neg",
            "session": "imp_09",
        },
        {
            "file": "noise/esc50_1-100032-A-0.wav",
            "label": "noise",
            "session": "esc50_1-100032-A-0",
        },
    ]


def make_kws_root(
    tmp_path: Path, rows: list[dict], create_audio: bool = True
) -> Path:
    kws = tmp_path / "data" / "kws"
    kws.mkdir(parents=True, exist_ok=True)
    manifest = kws / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["file", "label", "session", "samples", "split"],
            lineterminator="\n",
        )
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(
                {
                    "file": row["file"],
                    "label": row["label"],
                    "session": row["session"],
                    "samples": TARGET,
                    "split": row.get("split", "train"),
                }
            )
            if create_audio:
                write_wav(kws / row["file"], random_samples(seed=index))
    return kws


class FeatureRecorder:
    """A stub ``feature_fn`` that records the waveform it receives."""

    def __init__(self, shape: tuple[int, ...] = (120, 40)) -> None:
        self.shape = shape
        self.inputs: list[np.ndarray] = []

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        self.inputs.append(np.array(audio, dtype=np.float32, copy=True))
        return np.zeros(self.shape, dtype=np.float32)


class FakePipeline:
    """Mimics ``training.augment.AugmentPipeline`` with call counters."""

    def __init__(self) -> None:
        self.audio_calls = 0
        self.spec_calls = 0

    def apply_audio(self, audio: np.ndarray, rng=None) -> np.ndarray:
        assert rng is not None
        self.audio_calls += 1
        return audio

    def apply_spec(self, mel: np.ndarray, rng=None) -> np.ndarray:
        assert rng is not None
        self.spec_calls += 1
        return np.full_like(mel, 0.5)


# ---------------------------------------------------------------------------
# scan_librispeech
# ---------------------------------------------------------------------------


def test_scan_librispeech_nested_layout(tmp_path: Path) -> None:
    root = tmp_path / "LibriSpeech"
    write_flac(root / "dev-clean" / "19" / "198" / "19-198-0001.flac", seed=1)
    write_flac(root / "dev-clean" / "19" / "198" / "19-198-0002.flac", seed=2)
    write_flac(root / "dev-clean" / "20" / "203" / "20-203-0001.flac", seed=3)
    # Custom folder-per-speaker corpora: no '-' -> parent folder.
    write_wav(root / "custom" / "alice" / "clip_01.wav", seed=4)
    write_wav(root / "custom" / "bob" / "clip_02.WAV", seed=5)
    # Prefix form without a speaker folder.
    write_wav(root / "flat" / "carol-utt-001.wav", seed=6)
    (root / "README.txt").write_text("not audio", encoding="utf-8")

    records = scan_librispeech(root)

    assert len(records) == 6
    by_name = {Path(r["path"]).name: r for r in records}
    assert by_name["19-198-0001.flac"]["speaker_id"] == "19"
    assert by_name["20-203-0001.flac"]["speaker_id"] == "20"
    assert by_name["clip_01.wav"]["speaker_id"] == "alice"
    assert by_name["clip_02.WAV"]["speaker_id"] == "bob"
    assert by_name["carol-utt-001.wav"]["speaker_id"] == "carol"
    assert all(r["source"] == "librispeech" for r in records)
    assert all(Path(r["path"]).is_absolute() for r in records)
    assert all(Path(r["path"]).is_file() for r in records)
    assert records == sorted(
        records, key=lambda r: (r["speaker_id"], r["path"])
    )


def test_scan_librispeech_empty_and_missing(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert scan_librispeech(empty) == []

    with pytest.raises(FileNotFoundError):
        scan_librispeech(tmp_path / "does-not-exist")

    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        scan_librispeech(not_a_dir)


# ---------------------------------------------------------------------------
# load_kws_speakers
# ---------------------------------------------------------------------------


def test_load_kws_speakers_maps_labels(tmp_path: Path) -> None:
    kws = make_kws_root(tmp_path, kws_rows())
    records = load_kws_speakers(tmp_path)  # repository root

    assert len(records) == 5  # noise + two TTS rows skipped
    by_name = {Path(r["path"]).name: r for r in records}

    assert by_name["session_02_utt_001.wav"]["speaker_id"] == OWNER_SPEAKER
    assert by_name["neg_01_utt_001.wav"]["speaker_id"] == OWNER_SPEAKER
    assert by_name["near_01_utt_001.wav"]["speaker_id"] == OWNER_SPEAKER
    assert by_name["librispeech_spk_19_0001.wav"]["speaker_id"] == (
        "librispeech_spk_19"
    )
    assert by_name["imp_01_utt_001.wav"]["speaker_id"] == "imp_01"
    assert "tts_en_au_natashaneural_001.wav" not in by_name
    assert "tts_sneaky_001.wav" not in by_name
    assert "esc50_1-100032-A-0.wav" not in by_name

    assert all(r["source"] == "kws" for r in records)
    assert {r["bucket"] for r in records} == {
        "positive",
        "own_neg",
        "near_miss",
        "other_neg",
    }
    assert all(Path(r["path"]).is_file() for r in records)
    assert records == sorted(
        records, key=lambda r: (r["speaker_id"], r["path"])
    )

    # Both root styles resolve to the same records.
    assert load_kws_speakers(kws) == records


def test_load_kws_speakers_include_tts(tmp_path: Path) -> None:
    make_kws_root(tmp_path, kws_rows())
    records = load_kws_speakers(tmp_path, include_tts=True)
    speakers = {r["speaker_id"] for r in records}

    assert "tts_en_au_natashaneural" in speakers
    assert "imp_09" in speakers  # TTS file name but non-TTS session
    assert len(records) == 7
    # Noise is still excluded even when TTS is requested.
    assert all("esc50" not in Path(r["path"]).name for r in records)


def test_load_kws_speakers_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="manifest.csv"):
        load_kws_speakers(tmp_path)


# ---------------------------------------------------------------------------
# split_speakers
# ---------------------------------------------------------------------------


def test_split_speakers_is_speaker_disjoint(tmp_path: Path) -> None:
    records = fake_records([(f"spk{i}", 3) for i in range(10)])
    splits = split_speakers(
        records,
        val_speakers=0.2,
        test_speakers=0.2,
        seed=42,
        keep_speakers_in_eval=(),
    )

    speaker_sets = {
        name: {r["speaker_id"] for r in values}
        for name, values in splits.items()
    }
    assert len(speaker_sets["train"]) == 6
    assert len(speaker_sets["val"]) == 2
    assert len(speaker_sets["test"]) == 2
    assert not speaker_sets["train"] & speaker_sets["val"]
    assert not speaker_sets["train"] & speaker_sets["test"]
    assert not speaker_sets["val"] & speaker_sets["test"]

    all_paths = [r["path"] for values in splits.values() for r in values]
    assert sorted(all_paths) == sorted(r["path"] for r in records)
    assert len(all_paths) == len(set(all_paths))


def test_split_speakers_is_deterministic(tmp_path: Path) -> None:
    records = fake_records([(f"spk{i}", 2) for i in range(12)])
    first = split_speakers(records, seed=1, keep_speakers_in_eval=())
    second = split_speakers(records, seed=1, keep_speakers_in_eval=())
    third = split_speakers(records, seed=2, keep_speakers_in_eval=())

    assert first == second
    assert [r["path"] for r in first["train"]] != [
        r["path"] for r in third["train"]
    ]


def test_split_speakers_keeps_owner_by_session(tmp_path: Path) -> None:
    records = fake_records([(OWNER_SPEAKER, 12)], sessions=True)
    records += fake_records([(f"spk{i}", 2) for i in range(9)])
    splits = split_speakers(records, val_speakers=0.1, test_speakers=0.1, seed=7)

    owner_by_split = {
        name: {r["session"] for r in values if r["speaker_id"] == OWNER_SPEAKER}
        for name, values in splits.items()
    }
    assert all(owner_by_split[name] for name in SPLITS)
    assert not owner_by_split["train"] & owner_by_split["val"]
    assert not owner_by_split["train"] & owner_by_split["test"]
    assert not owner_by_split["val"] & owner_by_split["test"]

    ordinary = {
        name: {r["speaker_id"] for r in values if r["speaker_id"] != OWNER_SPEAKER}
        for name, values in splits.items()
    }
    assert not ordinary["train"] & ordinary["val"]
    assert not ordinary["train"] & ordinary["test"]
    assert not ordinary["val"] & ordinary["test"]

    all_paths = [r["path"] for values in splits.values() for r in values]
    assert sorted(all_paths) == sorted(r["path"] for r in records)


def test_split_speakers_owner_only_spans_all_splits(tmp_path: Path) -> None:
    records = [
        {
            "path": f"/corpus/owner/{session}.wav",
            "speaker_id": OWNER_SPEAKER,
            "session": session,
        }
        for session in ("s1", "s2", "s3")
    ]
    splits = split_speakers(records, val_speakers=0.1, test_speakers=0.1, seed=3)

    assert [len(splits[name]) for name in SPLITS] == [1, 1, 1]
    assert {r["session"] for values in splits.values() for r in values} == {
        "s1",
        "s2",
        "s3",
    }


def test_split_speakers_owner_only_two_sessions_still_train_and_eval(
    tmp_path: Path,
) -> None:
    records = [
        {
            "path": f"/corpus/owner/{session}.wav",
            "speaker_id": OWNER_SPEAKER,
            "session": session,
        }
        for session in ("s1", "s2")
    ]
    splits = split_speakers(records, val_speakers=0.1, test_speakers=0.1, seed=3)

    assert len(splits["train"]) == 1
    assert len(splits["val"]) + len(splits["test"]) == 1
    assert len(splits["val"]) + len(splits["test"]) + len(splits["train"]) == 2


def test_split_speakers_zero_eval_fractions(tmp_path: Path) -> None:
    records = fake_records([(OWNER_SPEAKER, 4)], sessions=True)
    records += fake_records([(f"spk{i}", 2) for i in range(4)])
    splits = split_speakers(records, val_speakers=0.0, test_speakers=0.0)

    assert splits["val"] == []
    assert splits["test"] == []
    assert len(splits["train"]) == len(records)


def test_split_speakers_edge_cases(tmp_path: Path) -> None:
    assert split_speakers([]) == {"train": [], "val": [], "test": []}

    single = fake_records([("solo", 2)])
    splits = split_speakers(single, keep_speakers_in_eval=())
    assert len(splits["train"]) == 2
    assert splits["val"] == [] and splits["test"] == []

    two = fake_records([("a", 1), ("b", 1)])
    splits = split_speakers(two, val_speakers=0.1, test_speakers=0.1)
    assert len(splits["train"]) == 1
    assert len(splits["val"]) + len(splits["test"]) == 1

    # A missing keep speaker is silently ignored.
    splits = split_speakers(single, keep_speakers_in_eval=("ghost",))
    assert len(splits["train"]) == 2

    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError):
            split_speakers(single, val_speakers=bad)
    with pytest.raises(ValueError):
        split_speakers(single, val_speakers=0.6, test_speakers=0.5)
    with pytest.raises(TypeError):
        split_speakers(single, val_speakers="lots")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# SpeakerDataset
# ---------------------------------------------------------------------------


def test_speaker_dataset_default_features(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    dataset = SpeakerDataset(records, split="val", seed=1)

    assert len(dataset) == len(records)
    assert dataset.speakers == ["alice", "bob", OWNER_SPEAKER]
    assert dataset.num_speakers == 3
    assert dataset.speaker_to_idx == {
        "alice": 0,
        "bob": 1,
        OWNER_SPEAKER: 2,
    }

    mel, speaker_idx, speaker_id = dataset[0]

    assert mel.shape == FEATURE_SHAPE
    assert mel.dtype == np.float32
    assert np.isfinite(mel).all()
    assert float(mel.min()) >= 0.0
    assert float(mel.max()) <= 1.0
    assert speaker_id == OWNER_SPEAKER
    assert speaker_idx == dataset.speaker_to_idx[speaker_id]
    assert isinstance(speaker_idx, int)


def test_speaker_dataset_labels_and_counts(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    dataset = SpeakerDataset(records, split="val", feature_fn=FeatureRecorder())

    assert dataset.speaker_counts() == {
        OWNER_SPEAKER: 3,
        "alice": 2,
        "bob": 1,
    }
    assert dataset.labels == [
        dataset.speaker_to_idx[r["speaker_id"]] for r in records
    ]


def test_speaker_dataset_val_window_is_centered_and_deterministic(
    tmp_path: Path,
) -> None:
    records = audio_records(tmp_path)
    alice_index = next(
        i for i, r in enumerate(records) if r["speaker_id"] == "alice"
    )
    recorder = FeatureRecorder()
    dataset = SpeakerDataset(records, split="val", feature_fn=recorder, seed=1)

    dataset[alice_index]
    dataset[alice_index]

    assert len(recorder.inputs) == 2
    np.testing.assert_array_equal(recorder.inputs[0], recorder.inputs[1])
    expected = expected_center(read_audio_float32(records[alice_index]["path"]))
    np.testing.assert_array_equal(recorder.inputs[0], expected)


def test_speaker_dataset_short_clip_is_center_padded(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    bob_index = next(i for i, r in enumerate(records) if r["speaker_id"] == "bob")
    recorder = FeatureRecorder()
    dataset = SpeakerDataset(records, split="val", feature_fn=recorder)

    dataset[bob_index]

    window = recorder.inputs[0]
    assert window.shape == (TARGET,)
    expected = expected_center(read_audio_float32(records[bob_index]["path"]))
    np.testing.assert_array_equal(window, expected)
    assert np.all(window[:5600] == 0.0)
    assert np.all(window[-5600:] == 0.0)


def test_speaker_dataset_train_crop_reproducible_with_seed(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    owner_index = next(
        i for i, r in enumerate(records) if r["speaker_id"] == OWNER_SPEAKER
    )

    def collect(seed: int) -> np.ndarray:
        recorder = FeatureRecorder()
        dataset = SpeakerDataset(
            records, split="train", feature_fn=recorder, seed=seed
        )
        for _ in range(10):
            dataset[owner_index]
        return np.stack(recorder.inputs)

    first = collect(5)
    second = collect(5)
    third = collect(6)

    assert first.shape == (10, TARGET)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, third)
    assert len({window.tobytes() for window in first}) > 1


def test_speaker_dataset_set_epoch_resets_sequence(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    recorder = FeatureRecorder()
    dataset = SpeakerDataset(records, split="train", feature_fn=recorder, seed=2)

    def collect() -> np.ndarray:
        for _ in range(5):
            dataset[0]
        return np.stack(recorder.inputs[-5:])

    dataset.set_epoch(3)
    first = collect()
    dataset.set_epoch(3)
    second = collect()
    np.testing.assert_array_equal(first, second)

    dataset.set_epoch(4)
    third = collect()
    assert not np.array_equal(first, third)


def test_speaker_dataset_augment_only_on_train(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    train_pipeline = FakePipeline()
    train = SpeakerDataset(
        records,
        split="train",
        feature_fn=FeatureRecorder(),
        augment=train_pipeline,
        seed=1,
    )
    mel, _, _ = train[0]
    assert train_pipeline.audio_calls == 1
    assert train_pipeline.spec_calls == 1
    assert np.all(mel == 0.5)

    val_pipeline = FakePipeline()
    val = SpeakerDataset(
        records,
        split="val",
        feature_fn=FeatureRecorder(),
        augment=val_pipeline,
    )
    mel, _, _ = val[0]
    assert val_pipeline.audio_calls == 0
    assert val_pipeline.spec_calls == 0
    assert np.all(mel == 0.0)


def test_speaker_dataset_callable_augment_gets_meta_and_is_resized(
    tmp_path: Path,
) -> None:
    records = audio_records(tmp_path)
    seen: list[dict] = []

    def augment(window: np.ndarray, meta: dict) -> np.ndarray:
        seen.append(dict(meta))
        return window[:1000]

    recorder = FeatureRecorder()
    dataset = SpeakerDataset(
        records, split="train", feature_fn=recorder, augment=augment, seed=4
    )
    dataset[0]

    assert len(seen) == 1
    assert seen[0]["speaker_id"] == OWNER_SPEAKER
    assert seen[0]["split"] == "train"
    window = recorder.inputs[-1]
    assert window.shape == (TARGET,)
    assert np.all(window[:9100] == 0.0)
    assert np.all(window[10100:] == 0.0)


def test_speaker_dataset_one_argument_callable_augment(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    calls: list[int] = []

    def augment(window: np.ndarray) -> np.ndarray:
        calls.append(window.size)
        return window

    dataset = SpeakerDataset(
        records,
        split="train",
        feature_fn=FeatureRecorder(),
        augment=augment,
        seed=1,
    )
    dataset[0]
    assert calls == [TARGET]


def test_speaker_dataset_noise_only_on_train(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    noise_path = tmp_path / "noise.wav"
    write_wav(noise_path, random_samples(6000, seed=99))

    clean_recorder = FeatureRecorder()
    noisy_recorder = FeatureRecorder()
    clean = SpeakerDataset(
        records, split="train", feature_fn=clean_recorder, seed=4
    )
    noisy = SpeakerDataset(
        records,
        split="train",
        feature_fn=noisy_recorder,
        seed=4,
        noise_paths=[noise_path],
    )
    for _ in range(3):
        clean[0]
        noisy[0]

    for clean_window, noisy_window in zip(
        clean_recorder.inputs, noisy_recorder.inputs
    ):
        assert not np.array_equal(clean_window, noisy_window)
        assert np.max(np.abs(noisy_window)) <= 1.0

    val_clean_recorder = FeatureRecorder()
    val_noisy_recorder = FeatureRecorder()
    val_clean = SpeakerDataset(
        records, split="val", feature_fn=val_clean_recorder
    )
    val_noisy = SpeakerDataset(
        records,
        split="val",
        feature_fn=val_noisy_recorder,
        noise_paths=[noise_path],
    )
    val_clean[0]
    val_noisy[0]
    np.testing.assert_array_equal(
        val_clean_recorder.inputs[0], val_noisy_recorder.inputs[0]
    )


def test_speaker_dataset_noise_accepts_in_memory_arrays(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    noise = (0.05 * np.sin(np.linspace(0, 200, 4000))).astype(np.float32)
    recorder = FeatureRecorder()
    dataset = SpeakerDataset(
        records,
        split="train",
        feature_fn=recorder,
        noise_paths=[noise],
        seed=1,
    )
    dataset[0]
    assert recorder.inputs[-1].shape == (TARGET,)


def test_speaker_dataset_accepts_batched_and_tuple_features(
    tmp_path: Path,
) -> None:
    records = audio_records(tmp_path)
    index = 0

    batched = FeatureRecorder(shape=FEATURE_SHAPE)
    mel, _, _ = SpeakerDataset(
        records, split="val", feature_fn=batched
    )[index]
    assert mel.shape == FEATURE_SHAPE

    class TupleFeature:
        def __call__(self, audio: np.ndarray):
            return np.ones((120, 40), dtype=np.float32), {"hop": 160}

    mel, _, _ = SpeakerDataset(
        records, split="val", feature_fn=TupleFeature()
    )[index]
    assert mel.shape == FEATURE_SHAPE
    assert np.all(mel == 1.0)

    with pytest.raises(ValueError, match="expected"):
        SpeakerDataset(
            records, split="val", feature_fn=FeatureRecorder(shape=(10, 20))
        )[index]


def test_speaker_dataset_rejects_empty_and_bad_split(tmp_path: Path) -> None:
    records = audio_records(tmp_path)
    with pytest.raises(ValueError, match="no records"):
        SpeakerDataset([], split="train")
    with pytest.raises(ValueError, match="split must be one of"):
        SpeakerDataset(records, split="validation")


# ---------------------------------------------------------------------------
# build_verification_pairs
# ---------------------------------------------------------------------------


def test_verification_pairs_are_balanced_and_correct() -> None:
    records = fake_records([(f"spk{i}", 4) for i in range(8)])
    pairs = build_verification_pairs(records, num_pairs=100, seed=7)

    assert len(pairs) == 100
    flags = [same for _, _, same in pairs]
    assert sum(flags) == 50
    for first, second, same in pairs:
        assert isinstance(same, bool)
        assert first is not second
        assert first["path"] != second["path"]
        assert (first["speaker_id"] == second["speaker_id"]) is same


def test_verification_pairs_are_unique_and_deterministic() -> None:
    records = fake_records([(f"spk{i}", 4) for i in range(8)])
    first = build_verification_pairs(records, num_pairs=40, seed=3)
    second = build_verification_pairs(records, num_pairs=40, seed=3)
    third = build_verification_pairs(records, num_pairs=40, seed=4)

    assert first == second
    assert first != third
    keys = {
        tuple(sorted((a["path"], b["path"]))) for a, b, _ in first
    }
    assert len(keys) == 40


def test_verification_pairs_odd_count_favours_different() -> None:
    records = fake_records([(f"spk{i}", 4) for i in range(8)])
    pairs = build_verification_pairs(records, num_pairs=101, seed=2)
    flags = [same for _, _, same in pairs]
    assert len(pairs) == 101
    assert sum(flags) == 50
    assert flags.count(False) == 51


def test_verification_pairs_single_speaker() -> None:
    records = fake_records([("solo", 5)])
    pairs = build_verification_pairs(records, num_pairs=10, seed=1)
    assert len(pairs) == 10
    assert all(same for _, _, same in pairs)


def test_verification_pairs_all_single_clip_speakers() -> None:
    records = fake_records([(f"spk{i}", 1) for i in range(3)])
    pairs = build_verification_pairs(records, num_pairs=9, seed=1)
    assert len(pairs) == 9
    assert all(not same for _, _, same in pairs)


def test_verification_pairs_skips_single_clip_speakers_for_same() -> None:
    records = fake_records([("a", 3), ("b", 1), ("c", 1)])
    pairs = build_verification_pairs(records, num_pairs=12, seed=5)

    assert len(pairs) == 12
    for first, second, same in pairs:
        if same:
            assert first["speaker_id"] == second["speaker_id"] == "a"
        else:
            assert first["speaker_id"] != second["speaker_id"]


def test_verification_pairs_edge_cases() -> None:
    records = fake_records([("a", 2), ("b", 2)])
    assert build_verification_pairs(records, num_pairs=0) == []
    assert build_verification_pairs([], num_pairs=10) == []
    with pytest.raises(ValueError, match="non-negative"):
        build_verification_pairs(records, num_pairs=-1)
    with pytest.raises(TypeError, match="integer"):
        build_verification_pairs(records, num_pairs=1.5)  # type: ignore[arg-type]
