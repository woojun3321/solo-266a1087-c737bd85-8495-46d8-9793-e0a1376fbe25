"""CTC greedy decoding, both one-shot (reference) and incremental."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .config import (
    BLANK_INDEX,
    CONTEXT_FRAMES,
    FEATURE_DIM,
    VOCAB,
)
from .features import extract_features, pcm_to_frames
from .model import TinyAcousticModel, build_windows, get_model


def collapse_labels(
    labels: Iterable[int], last_label: int | None
) -> tuple[str, int | None]:
    """CTC greedy collapse, carrying state across calls.

    ``last_label`` is the arg-max of the previously scored frame (blank
    included).  Repeating it in the next chunk must not emit a second
    character, which is exactly what keeps chunked output identical to a
    one-shot decode.
    """
    emitted: list[str] = []
    for label in labels:
        if label != last_label and label != BLANK_INDEX:
            emitted.append(VOCAB[label])
        last_label = label
    return "".join(emitted), last_label


def score_features(
    features: np.ndarray,
    left_ctx: np.ndarray,
    right_ctx: np.ndarray,
    last_label: int | None,
    model: TinyAcousticModel,
) -> tuple[str, int | None]:
    """Score a run of frames whose full +-2 window is available.

    Frames are scored one by one.  A fixed per-frame code path keeps the
    floating-point result independent of how the recording was chunked, so a
    block boundary cannot perturb an arg-max.
    """
    if features.shape[0] == 0:
        return "", last_label
    windows = build_windows(features, left_ctx, right_ctx)
    labels = [int(np.argmax(model.logits(window))) for window in windows]
    return collapse_labels(labels, last_label)


def score_all_frames(
    features: np.ndarray, model: TinyAcousticModel
) -> tuple[str, int | None]:
    text, _ = score_features(
        features,
        np.empty((0, FEATURE_DIM), dtype=np.float64),
        np.zeros((CONTEXT_FRAMES, FEATURE_DIM), dtype=np.float64),
        None,
        model,
    )
    return text, None


def decode_whole(pcm: bytes, model: TinyAcousticModel | None = None) -> str:
    """Reference decode of a complete recording, used by tests and the demo.

    This is the same model, feature extractor, window geometry and collapse as
    the streaming path; only the scheduling differs.
    """
    model = model or get_model()
    frames = pcm_to_frames(pcm)
    features = extract_features(frames)
    text, _ = score_all_frames(features, model)
    return text


def frame_labels(features: np.ndarray, model: TinyAcousticModel) -> Sequence[int]:
    """Per-frame arg-max labels with the same edge padding as a full decode."""
    windows = build_windows(
        features,
        np.empty((0, FEATURE_DIM), dtype=np.float64),
        np.zeros((CONTEXT_FRAMES, FEATURE_DIM), dtype=np.float64),
    )
    return [int(np.argmax(model.logits(window))) for window in windows]
