#!/usr/bin/env python3
"""Enrol a speaker and export an ESP32-S3-friendly voiceprint.

The enrolled artefact is the L2-normalised centroid of several owner
embeddings.  Verification at runtime is a plain cosine similarity against that
centroid, compared with a frozen threshold.

Public helpers
--------------
:func:`compute_centroid`
    Average embeddings and L2-normalise the result (``float32``).
:func:`save_voiceprint_json`
    Write the centroid, threshold, speaker id and run metadata as JSON.
:func:`save_voiceprint_header`
    Write a dependency-free C header containing the centroid as a
    ``static const float`` array in flash (rodata) plus its dimension and
    threshold as ``#define`` constants.

Command line
------------
::

    python -m embedding.enroll \\
        --model runs/emb01/best_embedder.pt \\
        --clips data/kws/positive/*.wav \\
        --out-json runs/emb01/owner_voiceprint.json \\
        --out-header runs/emb01/owner_voiceprint.h \\
        --speaker-id owner \\
        --threshold 0.65

Torch and the model definition are imported lazily, so the pure helpers (and
their tests) work in an environment without PyTorch.
"""

from __future__ import annotations

import argparse
import glob
import inspect
import json
import math
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):  # allow `python embedding/enroll.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

__all__ = [
    "compute_centroid",
    "load_embedder",
    "save_voiceprint_header",
    "save_voiceprint_json",
]

_MIN_NORM = 1e-12
_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_EMB_DIM = 64


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serialisable: {type(value)!r}")


def _finite_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _centroid_array(centroid: object) -> np.ndarray:
    try:
        arr = np.asarray(centroid, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("centroid must be numeric") from exc
    if arr.ndim != 1:
        raise ValueError(f"centroid must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("centroid must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("centroid contains non-finite values")
    return arr


def _c_float(value: float) -> str:
    """Format a finite float as a C ``float`` literal."""
    text = f"{_finite_float(value, 'value'):.9g}"
    if "." not in text and "e" not in text.lower():
        text += ".0"
    return text + "f"


def _check_symbol(symbol: str) -> str:
    if not isinstance(symbol, str) or not _SYMBOL_RE.match(symbol):
        raise ValueError(
            "symbol must be a valid C identifier "
            f"([A-Za-z_][A-Za-z0-9_]*), got {symbol!r}"
        )
    return symbol


# ---------------------------------------------------------------------------
# Centroid
# ---------------------------------------------------------------------------
def compute_centroid(embeddings: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Return the L2-normalised mean of *embeddings*.

    Args:
        embeddings: ``(n, dim)`` array of per-clip embeddings, or a single
            ``(dim,)`` vector.

    Returns:
        ``float32`` vector of shape ``(dim,)`` with unit L2 norm.

    Raises:
        ValueError: If the input is empty, non-finite, not 2-D, contains
            embeddings of differing dimension, or averages to the zero vector
            (which has no defined cosine similarity).
    """
    try:
        matrix = np.asarray(embeddings, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("embeddings must be numeric") from exc
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError(
            f"embeddings must be two-dimensional, got shape {matrix.shape}"
        )
    if matrix.shape[0] == 0:
        raise ValueError("embeddings must not be empty")
    if matrix.shape[1] == 0:
        raise ValueError("embeddings must have a positive dimension")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("embeddings contain non-finite values")

    mean = matrix.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= _MIN_NORM:
        raise ValueError(
            "embeddings average to the zero vector; cosine similarity is undefined"
        )
    return (mean / norm).astype(np.float32)


# ---------------------------------------------------------------------------
# Voiceprint writers
# ---------------------------------------------------------------------------
def save_voiceprint_json(
    path: str | Path,
    speaker_id: str,
    centroid: Sequence[float] | np.ndarray,
    threshold: float,
    meta: dict[str, Any] | None = None,
) -> str:
    """Write a voiceprint as UTF-8 JSON and return the path.

    The payload contains ``schema_version``, ``kind``, ``speaker_id``,
    ``embedding_dim``, ``metric`` (always ``"cosine"``), ``threshold``,
    ``centroid`` (list of floats), ``meta`` and ``created_utc``.
    """
    centroid_arr = _centroid_array(centroid)
    threshold_value = _finite_float(threshold, "threshold")
    if not isinstance(speaker_id, str) or not speaker_id.strip():
        raise ValueError("speaker_id must be a non-empty string")
    if meta is not None and not isinstance(meta, dict):
        raise TypeError(f"meta must be a dict or None, got {type(meta)!r}")

    from datetime import UTC, datetime

    payload = {
        "schema_version": 1,
        "kind": "speaker_voiceprint",
        "speaker_id": speaker_id,
        "embedding_dim": int(centroid_arr.size),
        "metric": "cosine",
        "threshold": threshold_value,
        "centroid": centroid_arr.astype(float).tolist(),
        "meta": dict(meta or {}),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=_json_default)
        handle.write("\n")
    return str(target)


def save_voiceprint_header(
    path: str | Path,
    centroid: Sequence[float] | np.ndarray,
    threshold: float,
    symbol: str = "OWNER_VOICEPRINT",
) -> str:
    """Write a self-contained C header for the ESP32-S3 and return the path.

    The centroid is emitted as ``static const float <SYMBOL>[<dim>]`` (rodata,
    so it lives in flash) together with ``<SYMBOL>_DIM`` and
    ``<SYMBOL>_THRESHOLD`` macros.  The header uses an include guard and is
    valid in both C and C++ translation units.

    Args:
        path: Destination ``.h`` file; parent directories are created.
        centroid: 1-D centroid vector (normally ``compute_centroid`` output).
        threshold: Cosine acceptance threshold (``score >= threshold``).
        symbol: C identifier for the array (default ``OWNER_VOICEPRINT``).
    """
    centroid_arr = _centroid_array(centroid)
    threshold_value = _finite_float(threshold, "threshold")
    identifier = _check_symbol(symbol)
    guard = f"{identifier}_H"
    dim = int(centroid_arr.size)

    lines = [
        "/* Auto-generated by embedding/enroll.py -- do not edit by hand. */",
        "/* L2-normalised speaker centroid; accept when cosine >= threshold. */",
        "#pragma once",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        f"#define {identifier}_DIM {dim}",
        f"#define {identifier}_THRESHOLD {_c_float(threshold_value)}",
        "",
        f"static const float {identifier}[{identifier}_DIM] = {{",
    ]

    values = [_c_float(float(v)) for v in centroid_arr]
    for start in range(0, len(values), 4):
        chunk = ", ".join(values[start : start + 4])
        lines.append(f"    {chunk},")

    lines.extend(
        [
            "};",
            "",
            "#ifdef __cplusplus",
            "}",
            "#endif",
            "",
            f"#endif /* {guard} */",
            "",
        ]
    )

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return str(target)


# ---------------------------------------------------------------------------
# Model loading / embedding (torch imported lazily)
# ---------------------------------------------------------------------------
def _resolve_device(name: str):
    import torch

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


def _is_tensor_map(candidate: Any, torch: Any) -> bool:
    return (
        isinstance(candidate, dict)
        and bool(candidate)
        and all(torch.is_tensor(value) for value in candidate.values())
    )


def _extract_state_dict(checkpoint: Any, torch: Any) -> dict[str, Any]:
    if isinstance(checkpoint, torch.nn.Module):
        return checkpoint.state_dict()
    if _is_tensor_map(checkpoint, torch):
        return checkpoint
    if isinstance(checkpoint, dict):
        for key in (
            "state_dict",
            "model_state_dict",
            "embedder_state_dict",
            "embedder",
            "model",
        ):
            value = checkpoint.get(key)
            if isinstance(value, torch.nn.Module):
                return value.state_dict()
            if _is_tensor_map(value, torch):
                return value
    raise ValueError(
        "checkpoint does not contain a model state_dict "
        "(looked for 'state_dict'/'model_state_dict'/'embedder'/'model')"
    )


def _metadata_emb_dim(checkpoint: Any) -> int | None:
    if not isinstance(checkpoint, dict):
        return None
    for key in ("emb_dim", "embedding_dim"):
        if key in checkpoint:
            try:
                value = int(checkpoint[key])
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
    for key in ("hyperparams", "hparams", "config", "args"):
        nested = checkpoint.get(key)
        if isinstance(nested, dict):
            for name in ("emb_dim", "embedding_dim"):
                if name in nested:
                    try:
                        value = int(nested[name])
                    except (TypeError, ValueError):
                        continue
                    if value > 0:
                        return value
    return None


def _infer_emb_dim(state_dict: dict[str, Any]) -> int | None:
    """Guess the embedding width from 2-D weight shapes."""
    candidates: list[int] = []
    for tensor in state_dict.values():
        shape = tuple(getattr(tensor, "shape", ()))
        if len(shape) != 2:
            continue
        for size in shape:
            size = int(size)
            if 2 <= size <= 1024:
                candidates.append(size)
    if not candidates:
        return None
    counts: dict[int, int] = {}
    for size in candidates:
        counts[size] = counts.get(size, 0) + 1
    # Prefer the most frequent small-ish width; ties go to the smaller value.
    return min(counts, key=lambda size: (-counts[size], size))


def _make_embedder(embedder_cls: Any, emb_dim: int):
    try:
        signature = inspect.signature(embedder_cls)
        parameters = signature.parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return embedder_cls(emb_dim)

    has_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )
    for name in ("emb_dim", "embedding_dim", "in_dim", "dim", "d"):
        if name in parameters:
            return embedder_cls(**{name: emb_dim})
    if has_kwargs:
        return embedder_cls(emb_dim=emb_dim)
    return embedder_cls(emb_dim)


def load_embedder(
    model_path: str | Path,
    device: str | Any = "cpu",
    emb_dim: int | None = None,
):
    """Load a :class:`embedding.model.SpeakerEmbedder` from a checkpoint.

    Handles a raw state dict, a checkpoint written by ``embedding.train``
    (``{"state_dict": ..., "emb_dim": ...}``) and a serialised module.  The
    embedding width is taken from *emb_dim*, the checkpoint metadata, or the
    tensor shapes, in that order.
    """
    import torch

    from embedding.model import SpeakerEmbedder

    target_device = device if not isinstance(device, str) else _resolve_device(device)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(checkpoint, torch)

    width = emb_dim or _metadata_emb_dim(checkpoint) or _infer_emb_dim(state_dict)
    width = int(width or _DEFAULT_EMB_DIM)
    if width <= 0:
        raise ValueError(f"emb_dim must be positive, got {width}")

    # Try the inferred width first, then nearby plausible widths.  This covers
    # checkpoints whose metadata is missing and whose shapes are ambiguous.
    alternatives = sorted(
        {
            width,
            _DEFAULT_EMB_DIM,
            32,
            48,
            96,
            128,
            192,
            256,
        }
    )
    last_error: Exception | None = None
    for candidate in alternatives:
        try:
            model = _make_embedder(SpeakerEmbedder, candidate)
            model.load_state_dict(state_dict, strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            last_error = exc
            continue
        model.to(target_device)
        model.eval()
        return model

    raise RuntimeError(
        f"could not load {model_path} into SpeakerEmbedder; "
        "pass --emb-dim explicitly"
    ) from last_error


def _output_to_tensor(output: Any, batch_size: int, torch: Any):
    """Extract a ``(batch, dim)`` embedding tensor from a model output."""
    if isinstance(output, dict):
        for key in ("embedding", "embeddings", "emb", "features"):
            if key in output:
                output = output[key]
                break
    if isinstance(output, (tuple, list)):
        chosen = None
        for item in output:
            if torch.is_tensor(item) and item.ndim >= 1:
                chosen = item
                break
        if chosen is None:
            raise ValueError("model output tuple contains no tensor")
        output = chosen
    if not torch.is_tensor(output):
        raise ValueError(f"model output is not a tensor: {type(output)!r}")

    if output.ndim == 1:
        if batch_size != 1:
            raise ValueError(
                f"model returned a 1-D embedding for a batch of {batch_size}"
            )
        output = output.reshape(1, -1)
    elif output.ndim > 2:
        output = output.reshape(batch_size, -1)
    return output


def embed_clips(
    model: Any,
    clips: Iterable[str | Path | np.ndarray],
    device: str | Any = "cpu",
    batch_size: int = 16,
) -> np.ndarray:
    """Embed WAV clips (or raw 16 kHz waveforms) with *model*.

    Each clip is centre-cropped or centre-padded to the fixed 1.2 s window by
    :func:`training.features.extract_log_mel`, then passed through the
    embedder.  Embeddings are L2-normalised and returned as ``float32`` with
    shape ``(n, dim)``.
    """
    import torch

    from training.features import extract_log_mel

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    target_device = device if not isinstance(device, str) else _resolve_device(device)

    clip_list = list(clips)
    if not clip_list:
        raise ValueError("clips must not be empty")

    features: list[np.ndarray] = []
    for clip in clip_list:
        if isinstance(clip, (str, Path)):
            from training.dataset import read_audio_float32

            audio = read_audio_float32(clip)
        else:
            audio = np.asarray(clip)
        mel = extract_log_mel(audio)
        features.append(np.asarray(mel, dtype=np.float32).reshape(1, 120, 40))

    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            chunk = np.stack(features[start : start + batch_size])
            batch = torch.from_numpy(chunk).to(target_device)
            embedding = _output_to_tensor(model(batch), batch.shape[0], torch)
            embedding = torch.nn.functional.normalize(embedding, dim=1)
            outputs.append(embedding.detach().cpu().numpy().astype(np.float32))

    return np.concatenate(outputs, axis=0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _expand_clips(patterns: Sequence[str]) -> list[str]:
    """Expand files, directories and glob patterns into a WAV path list."""
    selected: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        if any(char in pattern for char in "*?["):
            matches = sorted(glob.glob(pattern))
        else:
            path = Path(pattern)
            if path.is_dir():
                matches = sorted(str(p) for p in path.glob("*.wav"))
            else:
                matches = [str(path)]
        for match in matches:
            key = str(Path(match).resolve())
            if key not in seen:
                seen.add(key)
                selected.append(str(match))
    return selected


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrol a speaker and export an ESP32-S3 voiceprint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="trained embedder checkpoint")
    parser.add_argument(
        "--clips",
        nargs="+",
        required=True,
        help="owner WAV clips, directories or glob patterns",
    )
    parser.add_argument("--out-json", default=None, help="voiceprint JSON output")
    parser.add_argument("--out-header", default=None, help="voiceprint C header output")
    parser.add_argument("--speaker-id", default="owner")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument(
        "--emb-dim",
        type=int,
        default=None,
        help="override the embedding width (otherwise read from the checkpoint)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    if not math.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    if args.emb_dim is not None and args.emb_dim <= 0:
        parser.error("--emb-dim must be > 0")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    clip_paths = _expand_clips(args.clips)
    if not clip_paths:
        raise SystemExit(f"no clips matched: {args.clips!r}")

    model = load_embedder(args.model, device=args.device, emb_dim=args.emb_dim)
    embeddings = embed_clips(
        model,
        clip_paths,
        device=args.device,
        batch_size=args.batch_size,
    )
    centroid = compute_centroid(embeddings)
    cosines = embeddings.astype(np.float64) @ centroid.astype(np.float64)

    meta = {
        "model": str(args.model),
        "clips": [str(Path(path).name) for path in clip_paths],
        "num_clips": len(clip_paths),
        "embedding_dim": int(centroid.size),
        "clip_cosines": cosines.astype(float).tolist(),
        "clip_cosine_mean": float(np.mean(cosines)),
        "clip_cosine_min": float(np.min(cosines)),
        "device": str(args.device),
    }

    if args.out_json:
        save_voiceprint_json(
            args.out_json,
            args.speaker_id,
            centroid,
            args.threshold,
            meta,
        )
        print(f"wrote {args.out_json}")
    if args.out_header:
        save_voiceprint_header(
            args.out_header,
            centroid,
            args.threshold,
            symbol="OWNER_VOICEPRINT",
        )
        print(f"wrote {args.out_header}")

    print(
        f"enrolled {len(clip_paths)} clips -> {centroid.size}-d centroid | "
        f"cosine mean={float(np.mean(cosines)):.4f} "
        f"min={float(np.min(cosines)):.4f} | threshold={args.threshold:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
