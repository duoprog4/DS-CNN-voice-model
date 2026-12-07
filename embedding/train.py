#!/usr/bin/env python3
"""Train a speaker-embedding model for owner verification on the ESP32-S3.

The pipeline combines LibriSpeech (optional but recommended: it supplies many
impostor identities) with the local KWS corpus, produces speaker-disjoint
``train``/``val``/``test`` splits, trains :class:`embedding.model.SpeakerEmbedder`
with an :class:`embedding.model.ArcFaceHead`, and measures verification EER on
the validation split after every epoch.  The best checkpoint by validation EER
is written to ``<out-dir>/best_embedder.pt`` together with ``metrics.json``.

The KWS manifest contributes:

* the owner (``positive`` / ``own_neg`` / ``near_miss`` clips, speaker id
  ``"owner"``), intentionally shared across splits by session so the verifier
  can be tested on owner enrolment;
* other speakers (``other_neg`` sessions) and imported impostors.

Usage::

    python -m embedding.train \\
        --librispeech-dir /content/LibriSpeech/train-clean-100 \\
        --kws-root data/kws \\
        --out-dir runs/emb01 \\
        --emb-dim 64 --epochs 30 --batch-size 64 --lr 1e-3 \\
        --seed 42 --device auto

The resulting checkpoint is consumed by ``python -m embedding.enroll``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):  # allow `python embedding/train.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embedding.dataset import (
    OWNER_SPEAKER,
    SpeakerDataset,
    build_verification_pairs,
    load_kws_speakers,
    scan_librispeech,
    split_speakers,
)
from embedding.enroll import compute_centroid
from embedding.evaluate import compute_eer, evaluate_owner_verification
from embedding.validate_enrollment import (
    evaluate_cross_session_enrollment,
    evaluate_open_set_speakers,
)
from embedding.model import (
    DEFAULT_EMB_DIM,
    DEFAULT_MARGIN,
    DEFAULT_SCALE,
    ArcFaceHead,
    SpeakerEmbedder,
    count_parameters,
)
from training.augment import AugmentPipeline
from training.dataset import WINDOW_SAMPLES, load_manifest

#: Feature shape expected by the embedder (excluding the batch axis).
FEATURE_SHAPE = (1, 120, 40)
#: Default number of verification pairs used for the per-epoch EER.
DEFAULT_VAL_PAIRS = 2000
#: Cosine threshold written into voiceprints when validation EER is undefined.
FALLBACK_THRESHOLD = 0.65


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def _optional_float(value: float | None) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _git_commit(repo_root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = result.stdout.strip()
    return commit or None


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------
def _dedupe_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop exact duplicate paths (LibriSpeech may appear twice)."""
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        key = str(Path(str(record["path"])).resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    return unique


def _load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        records.extend(load_kws_speakers(args.kws_root))
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    if args.librispeech_dir:
        try:
            records.extend(scan_librispeech(args.librispeech_dir))
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise SystemExit(str(exc)) from exc
    records = _dedupe_records(records)
    if not records:
        raise SystemExit(
            "no speaker-labelled records found; check --kws-root and "
            "--librispeech-dir"
        )
    return records


def _noise_paths(kws_root: str | Path, split: str = "train") -> list[str]:
    """Best-effort KWS noise pool used only for training augmentation."""
    try:
        rows = load_manifest(kws_root, split=split, verify_hash=False)
    except (FileNotFoundError, ValueError):
        return []
    return [
        str(row["path"])
        for row in rows
        if str(row.get("label", "")).strip().lower() == "noise"
    ]


def _collate(
    batch: list[tuple[np.ndarray, int, str]],
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    mels = torch.stack(
        [torch.as_tensor(item[0], dtype=torch.float32) for item in batch]
    )
    labels = torch.tensor([int(item[1]) for item in batch], dtype=torch.long)
    speaker_ids = [str(item[2]) for item in batch]
    return mels, labels, speaker_ids


def _split_summary(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    speakers = sorted({str(record["speaker_id"]) for record in records})
    sources = Counter(str(record.get("source", "unknown")) for record in records)
    buckets = Counter(
        str(record.get("bucket", "")).strip()
        for record in records
        if record.get("bucket")
    )
    return {
        "records": len(records),
        "speakers": len(speakers),
        "speaker_ids": speakers[:50],
        "sources": dict(sorted(sources.items())),
        "kws_buckets": dict(sorted(buckets.items())),
    }


# ---------------------------------------------------------------------------
# Validation cache and verification pairs
# ---------------------------------------------------------------------------
@dataclass
class _EvalCache:
    mels: np.ndarray  # (N, 1, 120, 40) float16
    labels: np.ndarray  # (N,) int64 speaker indices
    speaker_ids: list[str]
    pair_a: np.ndarray
    pair_b: np.ndarray
    pair_labels: np.ndarray


def _build_eval_cache(
    dataset: SpeakerDataset,
    num_pairs: int,
    seed: int,
) -> _EvalCache:
    """Cache deterministic val/test features and pre-sample pair indices."""
    count = len(dataset)
    mels = np.empty((count, *FEATURE_SHAPE), dtype=np.float16)
    labels = np.empty(count, dtype=np.int64)
    speaker_ids: list[str] = []
    for index in range(count):
        mel, speaker_idx, speaker_id = dataset[index]
        mels[index] = np.asarray(mel, dtype=np.float32)
        labels[index] = int(speaker_idx)
        speaker_ids.append(str(speaker_id))

    records = list(dataset.records)
    by_identity: dict[int, int] = {id(record): i for i, record in enumerate(records)}
    by_path: dict[str, int] = {}
    for i, record in enumerate(records):
        path = record.get("path") if isinstance(record, dict) else None
        if path is not None:
            by_path[str(path)] = i

    pairs = build_verification_pairs(records, num_pairs=num_pairs, seed=seed)
    pair_a: list[int] = []
    pair_b: list[int] = []
    pair_y: list[float] = []
    for first, second, same in pairs:
        index_a = by_identity.get(id(first))
        index_b = by_identity.get(id(second))
        if index_a is None or index_b is None:
            path_a = first.get("path") if isinstance(first, dict) else None
            path_b = second.get("path") if isinstance(second, dict) else None
            index_a = by_path.get(str(path_a))
            index_b = by_path.get(str(path_b))
        if index_a is None or index_b is None:  # pragma: no cover - defensive
            continue
        pair_a.append(int(index_a))
        pair_b.append(int(index_b))
        pair_y.append(1.0 if same else 0.0)

    return _EvalCache(
        mels=mels,
        labels=labels,
        speaker_ids=speaker_ids,
        pair_a=np.asarray(pair_a, dtype=np.int64),
        pair_b=np.asarray(pair_b, dtype=np.int64),
        pair_labels=np.asarray(pair_y, dtype=np.float64),
    )


@torch.inference_mode()
def _embed_mels(
    model: SpeakerEmbedder,
    mels: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Embed cached mels and return L2-normalised float32 vectors."""
    model.eval()
    outputs: list[np.ndarray] = []
    for start in range(0, mels.shape[0], batch_size):
        chunk = np.ascontiguousarray(
            mels[start : start + batch_size], dtype=np.float32
        )
        batch = torch.from_numpy(chunk).to(device)
        embedding = model(batch)
        embedding = nn.functional.normalize(embedding, p=2, dim=1, eps=1e-12)
        outputs.append(embedding.cpu().numpy().astype(np.float32))
    if not outputs:
        return np.empty((0, model.emb_dim), dtype=np.float32)
    return np.concatenate(outputs, axis=0)


def _evaluate_embeddings(
    embeddings: np.ndarray,
    cache: _EvalCache,
) -> dict[str, Any]:
    """Compute verification EER and an owner-vs-impostor enrolment check."""
    result: dict[str, Any] = {
        "num_embeddings": int(embeddings.shape[0]),
        "num_speakers": int(np.unique(cache.labels).size),
        "num_pairs": int(cache.pair_labels.size),
        "num_same_pairs": int(np.count_nonzero(cache.pair_labels == 1.0)),
        "num_different_pairs": int(np.count_nonzero(cache.pair_labels == 0.0)),
        "eer": None,
        "threshold": None,
        "roc_auc": None,
    }

    if cache.pair_labels.size and np.any(cache.pair_labels == 1.0) and np.any(
        cache.pair_labels == 0.0
    ):
        scores = np.sum(
            embeddings[cache.pair_a] * embeddings[cache.pair_b], axis=1
        )
        metrics = compute_eer(scores, cache.pair_labels)
        result.update(
            {
                "eer": float(metrics["eer"]),
                "threshold": float(metrics["threshold"]),
                "roc_auc": float(metrics["roc_auc"]),
            }
        )

    owner_mask = np.asarray(
        [speaker == OWNER_SPEAKER for speaker in cache.speaker_ids]
    )
    impostor = embeddings[~owner_mask]
    owner_indices = np.flatnonzero(owner_mask)
    if owner_indices.size >= 2 and impostor.shape[0] >= 1:
        # Enrol on one subset and score the other so the owner's own enrolment
        # clips do not inflate the accept rate.
        enrol = owner_indices[::2]
        held_out = owner_indices[1::2]
        if held_out.size == 0:  # pragma: no cover - size >= 2 guarantees this
            held_out = owner_indices[-1:]
            enrol = owner_indices[:-1]
        try:
            centroid = compute_centroid(embeddings[enrol])
        except ValueError:
            # Degenerate (zero-norm) embeddings early in training: the EER
            # above is still meaningful, the enrolment check is not.
            result["owner"] = None
        else:
            owner_check = evaluate_owner_verification(
                centroid, embeddings[held_out], impostor
            )
            result["owner"] = {
                "num_enrol": int(enrol.size),
                "num_held_out": int(held_out.size),
                "num_impostor": int(impostor.shape[0]),
                **{key: float(value) for key, value in owner_check.items()},
            }
    else:
        result["owner"] = None

    return result


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------
def _build_model(
    emb_dim: int,
    num_speakers: int,
    device: torch.device,
    margin: float,
    scale: float,
) -> tuple[SpeakerEmbedder, ArcFaceHead]:
    if num_speakers < 1:
        raise SystemExit("training split has no speakers")
    embedder = SpeakerEmbedder(emb_dim=emb_dim).to(device)
    head = ArcFaceHead(
        emb_dim=emb_dim,
        num_classes=num_speakers,
        margin=margin,
        scale=scale,
    ).to(device)
    return embedder, head


def _arcface_loss(
    head: ArcFaceHead,
    embeddings: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    logits = head(embeddings, labels)
    return nn.functional.cross_entropy(logits, labels)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a speaker embedder for owner voiceprint verification.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--librispeech-dir",
        default=None,
        help="LibriSpeech train-clean-100 directory (optional but recommended)",
    )
    parser.add_argument("--kws-root", default="data/kws")
    parser.add_argument("--out-dir", default="runs/emb01")
    parser.add_argument("--emb-dim", type=int, default=DEFAULT_EMB_DIM)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--val-speakers", type=float, default=0.1)
    parser.add_argument("--test-speakers", type=float, default=0.1)
    parser.add_argument("--val-pairs", type=int, default=DEFAULT_VAL_PAIRS)
    parser.add_argument("--arc-margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--arc-scale", type=float, default=DEFAULT_SCALE)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="early-stop after this many epochs without a better validation EER "
        "(0 disables)",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--exclude-owner-from-train",
        action="store_true",
        help="hold out owner and XIAO impostors (imp_*) from training for strict "
        "zero-shot open-set enrollment validation on test",
    )
    args = parser.parse_args(argv)

    if args.emb_dim <= 0:
        parser.error("--emb-dim must be > 0")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.batch_size < 2:
        parser.error("--batch-size must be >= 2")
    if args.lr <= 0:
        parser.error("--lr must be > 0")
    if args.val_pairs < 2:
        parser.error("--val-pairs must be >= 2")
    if args.patience < 0:
        parser.error("--patience must be >= 0")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0")
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _seed_everything(args.seed)
    device = _resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = _load_records(args)
    if args.exclude_owner_from_train:
        held_out_xiao = [
            r for r in records
            if str(r.get("speaker_id", "")) == OWNER_SPEAKER
            or str(r.get("session", "")).startswith("imp_")
        ]
        public_pool = [
            r for r in records
            if str(r.get("speaker_id", "")) != OWNER_SPEAKER
            and not str(r.get("session", "")).startswith("imp_")
        ]
        splits = split_speakers(
            public_pool,
            val_speakers=args.val_speakers,
            test_speakers=args.test_speakers,
            keep_speakers_in_eval=(),
            seed=args.seed,
        )
        splits["test"] = list(splits["test"]) + held_out_xiao
    else:
        splits = split_speakers(
            records,
            val_speakers=args.val_speakers,
            test_speakers=args.test_speakers,
            seed=args.seed,
        )
    if not splits["train"]:
        raise SystemExit("speaker split produced an empty training set")
    if not splits["val"]:
        raise SystemExit(
            "speaker split produced an empty validation set; add more speakers "
            "or increase --val-speakers"
        )

    # Preserve vocal pitch & formant identity: disable pitch/speed warping for speaker ID.
    train_augment = AugmentPipeline(
        enabled=True,
        sample_rate=16000,
        gain_db=(-10.0, 8.0),
        p_gain=0.6,
        p_speed=0.0,
        p_pitch=0.0,
        p_time_shift=0.5,
        p_spec=0.5,
        spec_max_freq_masks=1,
        spec_max_freq_width=6,
        spec_max_time_masks=1,
        spec_max_time_width=10,
    )
    train_dataset = SpeakerDataset(
        splits["train"],
        split="train",
        augment=train_augment,
        noise_paths=_noise_paths(args.kws_root, "train"),
        seed=args.seed,
    )
    val_dataset = SpeakerDataset(splits["val"], split="val", seed=args.seed)
    test_dataset = (
        SpeakerDataset(splits["test"], split="test", seed=args.seed)
        if splits["test"]
        else None
    )

    if train_dataset.num_speakers < 2:
        raise SystemExit(
            "training split contains only one speaker; verification needs "
            "impostor speakers (use more KWS sessions or --librispeech-dir)"
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=_collate,
        drop_last=(
            len(train_dataset) > args.batch_size
            and len(train_dataset) % args.batch_size == 1
        ),
        generator=torch.Generator().manual_seed(args.seed),
    )

    print(f"device: {device}")
    print(f"out_dir: {out_dir}")
    print(
        f"records: train={len(splits['train'])} "
        f"val={len(splits['val'])} test={len(splits['test'])}"
    )
    print(
        f"speakers: train={train_dataset.num_speakers} "
        f"val={val_dataset.num_speakers} "
        f"test={test_dataset.num_speakers if test_dataset else 0}"
    )

    embedder, head = _build_model(
        args.emb_dim,
        train_dataset.num_speakers,
        device,
        margin=args.arc_margin,
        scale=args.arc_scale,
    )
    parameter_count = count_parameters(embedder)
    head_parameters = count_parameters(head)
    print(
        f"model: SpeakerEmbedder({args.emb_dim}-d, {parameter_count} params) + "
        f"ArcFaceHead({train_dataset.num_speakers} classes, "
        f"{head_parameters} params)"
    )

    optimizer = torch.optim.AdamW(
        list(embedder.parameters()) + list(head.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    started = datetime.now(UTC)
    model_version = (
        f"speaker-embedder-{started.strftime('%Y%m%dT%H%M%SZ')}-seed{args.seed}"
    )
    hyperparams = {
        **vars(args),
        "model": {
            "name": "SpeakerEmbedder",
            "emb_dim": args.emb_dim,
            "parameters": int(parameter_count),
            "input_shape": list(FEATURE_SHAPE),
        },
        "loss": {
            "name": "ArcFace + cross_entropy",
            "margin": float(args.arc_margin),
            "scale": float(args.arc_scale),
        },
        "optimizer": {
            "name": "AdamW",
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
        },
        "scheduler": {
            "name": "CosineAnnealingLR",
            "t_max": args.epochs,
            "eta_min": float(args.lr * 0.01),
        },
        "val_pairs": args.val_pairs,
    }

    print("caching validation features ...")
    val_cache = _build_eval_cache(val_dataset, args.val_pairs, args.seed)
    test_cache = (
        _build_eval_cache(test_dataset, args.val_pairs, args.seed)
        if test_dataset is not None
        else None
    )

    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_head_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, Any] | None = None
    best_epoch = 0
    best_key: tuple[float, float] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        embedder.train()
        head.train()
        running_loss = 0.0
        seen = 0

        for mels, labels, _speaker_ids in train_loader:
            mels = mels.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            embeddings = embedder(mels)
            loss = _arcface_loss(head, embeddings, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(embedder.parameters()) + list(head.parameters()), 5.0
            )
            optimizer.step()

            batch_size = int(mels.shape[0])
            running_loss += float(loss.detach()) * batch_size
            seen += batch_size

        scheduler.step()
        train_loss = running_loss / max(seen, 1)

        embeddings = _embed_mels(
            embedder, val_cache.mels, device, args.batch_size
        )
        val_metrics = _evaluate_embeddings(embeddings, val_cache)
        val_eer = val_metrics["eer"]
        selection_key = (
            float(val_eer) if val_eer is not None else math.inf,
            -(float(val_metrics["roc_auc"]) if val_metrics["roc_auc"] else 0.0),
        )
        improved = best_key is None or selection_key < best_key

        if improved:
            best_key = selection_key
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in embedder.state_dict().items()
            }
            best_head_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in head.state_dict().items()
            }
            epochs_without_improvement = 0
            threshold = (
                float(val_metrics["threshold"])
                if val_metrics["threshold"] is not None
                else FALLBACK_THRESHOLD
            )
            checkpoint = {
                "schema_version": 1,
                "model": "SpeakerEmbedder",
                "state_dict": best_state,
                "head_state_dict": best_head_state,
                "emb_dim": int(args.emb_dim),
                "threshold": threshold,
                "epoch": int(epoch),
                "val_eer": _optional_float(val_eer),
                "val_roc_auc": _optional_float(val_metrics["roc_auc"]),
                "num_speakers": int(train_dataset.num_speakers),
                "feature_shape": list(FEATURE_SHAPE),
                "hyperparams": hyperparams,
                "model_version": model_version,
                "created_utc": started.isoformat(timespec="seconds"),
            }
            torch.save(checkpoint, out_dir / "best_embedder.pt")
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "val_eer": _optional_float(val_eer),
                "val_threshold": _optional_float(val_metrics["threshold"]),
                "val_roc_auc": _optional_float(val_metrics["roc_auc"]),
                "val_owner_eer": _optional_float(
                    (val_metrics.get("owner") or {}).get("eer")
                ),
                "improved": bool(improved),
            }
        )
        eer_text = "n/a" if val_eer is None else f"{float(val_eer):.4f}"
        auc_text = (
            "n/a"
            if val_metrics["roc_auc"] is None
            else f"{float(val_metrics['roc_auc']):.4f}"
        )
        print(
            f"epoch {epoch:3d}/{args.epochs} loss={train_loss:.4f} "
            f"val_eer={eer_text} val_auc={auc_text}"
            + (" *" if improved else "")
        )

        if (
            args.patience > 0
            and epochs_without_improvement >= args.patience
        ):
            print(
                f"early stop at epoch {epoch}: no validation EER improvement "
                f"for {args.patience} epochs"
            )
            break

    if best_state is None or best_metrics is None:  # pragma: no cover
        raise RuntimeError("training produced no checkpoint")

    embedder.load_state_dict(best_state)
    if best_head_state is not None:
        head.load_state_dict(best_head_state)
    final_val = _evaluate_embeddings(
        _embed_mels(embedder, val_cache.mels, device, args.batch_size),
        val_cache,
    )
    final_test: dict[str, Any] | None = None
    enrollment_validation: dict[str, Any] | None = None
    if test_cache is not None and test_dataset is not None:
        test_embs = _embed_mels(embedder, test_cache.mels, device, args.batch_size)
        final_test = _evaluate_embeddings(test_embs, test_cache)

        frozen_thr = (
            float(best_metrics["threshold"])
            if best_metrics["threshold"] is not None
            else FALLBACK_THRESHOLD
        )
        owner_by_session: dict[str, list[np.ndarray]] = {}
        same_phrase_imps: list[np.ndarray] = []
        general_imps: list[np.ndarray] = []
        unseen_by_speaker: dict[str, list[np.ndarray]] = {}

        for emb, rec in zip(test_embs, test_dataset.records):
            spk = str(rec.get("speaker_id", ""))
            sess = str(rec.get("session", ""))
            if spk == OWNER_SPEAKER:
                owner_by_session.setdefault(sess or "default", []).append(emb)
            else:
                unseen_by_speaker.setdefault(spk, []).append(emb)
                if sess.startswith("imp_"):
                    same_phrase_imps.append(emb)
                else:
                    general_imps.append(emb)

        enrollment_validation = {}
        if len(owner_by_session) >= 2 and general_imps:
            enrollment_validation["cross_session_owner"] = (
                evaluate_cross_session_enrollment(
                    owner_embeddings_by_session={
                        s: np.stack(v, axis=0) for s, v in owner_by_session.items()
                    },
                    general_impostor_embeddings=np.stack(general_imps, axis=0),
                    same_phrase_impostor_embeddings=(
                        np.stack(same_phrase_imps, axis=0) if same_phrase_imps else None
                    ),
                    enroll_counts=(3, 5),
                    threshold=frozen_thr,
                )
            )
        eligible_unseen = {
            s: np.stack(v, axis=0)
            for s, v in unseen_by_speaker.items()
            if len(v) > 3
        }
        if len(eligible_unseen) >= 2:
            enrollment_validation["open_set_unseen"] = evaluate_open_set_speakers(
                eligible_unseen, enroll_k=3
            )

    duration_s = (datetime.now(UTC) - started).total_seconds()
    report = {
        "schema_version": 1,
        "model_version": model_version,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(Path(__file__).resolve().parents[1]),
        "emb_dim": int(args.emb_dim),
        "best_epoch": int(best_epoch),
        "val_eer": _optional_float(best_metrics["eer"]),
        "threshold": _optional_float(best_metrics["threshold"]),
        "feature": {
            "source": "training.features.extract_log_mel",
            "shape": list(FEATURE_SHAPE),
            "sample_rate": 16000,
            "window_samples": WINDOW_SAMPLES,
        },
        "dataset": {
            "kws_root": str(args.kws_root),
            "librispeech_dir": (
                str(args.librispeech_dir) if args.librispeech_dir else None
            ),
            "records": len(records),
            "num_speakers": len(
                {str(record["speaker_id"]) for record in records}
            ),
            "splits": {
                name: _split_summary(values) for name, values in splits.items()
            },
        },
        "hyperparams": hyperparams,
        "training": {
            "device": str(args.device),
            "device_resolved": str(device),
            "epochs_requested": int(args.epochs),
            "epochs_run": len(history),
            "best_epoch": int(best_epoch),
            "duration_s": round(duration_s, 2),
            "history": history,
        },
        "best": {
            "epoch": int(best_epoch),
            "val_eer": _optional_float(best_metrics["eer"]),
            "threshold": _optional_float(best_metrics["threshold"]),
            "val_roc_auc": _optional_float(best_metrics["roc_auc"]),
            "val_pairs": int(best_metrics["num_pairs"]),
            "owner": best_metrics.get("owner"),
        },
        "val": final_val,
        "test": final_test,
        "enrollment_validation": enrollment_validation,
    }

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )

    print(f"\nbest epoch {best_epoch}")
    if best_metrics["eer"] is not None:
        print(
            f"best val EER {float(best_metrics['eer']):.4f} "
            f"at threshold {float(best_metrics['threshold']):.4f} "
            f"(AUC {float(best_metrics['roc_auc']):.4f})"
        )
    if final_test and final_test["eer"] is not None:
        print(
            f"test EER {float(final_test['eer']):.4f} "
            f"(AUC {float(final_test['roc_auc']):.4f})"
        )
    if enrollment_validation:
        cso = enrollment_validation.get("cross_session_owner")
        if cso:
            print(f"cross-session owner gate: {cso.get('gate')}")
        osu = enrollment_validation.get("open_set_unseen")
        if osu:
            tar1 = osu["tar_at_1pct_far"]
            tar1_val = tar1["tar"] if isinstance(tar1, dict) else float(tar1)
            print(
                f"open-set unseen ({osu['n_speakers']} spk): "
                f"EER={osu['eer']:.4f} TAR@1%FAR={tar1_val:.4f} "
                f"passed={osu['passed']}"
            )
    print(f"wrote {out_dir / 'best_embedder.pt'}")
    print(f"wrote {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
