"""A tiny deterministic acoustic model.

No training, no randomness at request time: weights are a pure function of a
fixed seed, generated once per process.  Given the same feature matrix the
logits are bit-identical, on CPU, forever.
"""

from __future__ import annotations

import numpy as np

from .config import (
    BLANK_BIAS_ENERGY_SCALE,
    BLANK_BIAS_OFFSET,
    BLANK_INDEX,
    CONTEXT_FRAMES,
    FEATURE_DIM,
    HIDDEN_DIM,
    MODEL_ID,
    MODEL_SEED,
    VOCAB_SIZE,
    WINDOW_FRAMES,
)

# Index of the energy feature inside a frame's FEATURE_DIM vector.
_ENERGY_FEATURE_INDEX = 0


class TinyAcousticModel:
    def __init__(self, seed: int = MODEL_SEED) -> None:
        rng = np.random.default_rng(seed)
        self.weights = {
            "w1": rng.standard_normal((WINDOW_FRAMES * FEATURE_DIM, HIDDEN_DIM))
            / np.sqrt(WINDOW_FRAMES * FEATURE_DIM),
            "b1": rng.standard_normal(HIDDEN_DIM) * 0.1,
            "w2": rng.standard_normal((HIDDEN_DIM, HIDDEN_DIM))
            / np.sqrt(HIDDEN_DIM),
            "b2": rng.standard_normal(HIDDEN_DIM) * 0.1,
            "w3": rng.standard_normal((HIDDEN_DIM, VOCAB_SIZE))
            / np.sqrt(HIDDEN_DIM),
            "b3": rng.standard_normal(VOCAB_SIZE) * 0.1,
        }
        self.model_id = MODEL_ID

    def logits(self, window: np.ndarray) -> np.ndarray:
        """Score one (WINDOW_FRAMES, FEATURE_DIM) window -> (VOCAB_SIZE,)."""
        window = np.asarray(window, dtype=np.float64).reshape(
            WINDOW_FRAMES, FEATURE_DIM
        )
        w = self.weights
        h = np.tanh(window.reshape(-1) @ w["w1"] + w["b1"])
        h = np.tanh(h @ w["w2"] + w["b2"])
        out = h @ w["w3"] + w["b3"]
        # Frames are always scored one at a time, with exactly this code path,
        # so a batched BLAS call can never change an arg-max at a block seam.
        out[BLANK_INDEX] += (
            BLANK_BIAS_OFFSET
            - BLANK_BIAS_ENERGY_SCALE * window[CONTEXT_FRAMES, _ENERGY_FEATURE_INDEX]
        )
        return out


def build_windows(features: np.ndarray, left_ctx: np.ndarray, right_ctx: np.ndarray):
    """Pad features with zero frames on both sides and build sliding windows.

    ``left_ctx`` / ``right_ctx`` are real neighbouring frames already available
    (from the same recording); zeros are only used where the recording truly
    starts or ends.  ``left_ctx`` must have at most CONTEXT_FRAMES rows and
    ``right_ctx`` exactly CONTEXT_FRAMES rows.
    """
    if left_ctx.shape[0] > CONTEXT_FRAMES:
        raise ValueError("left_ctx has too many frames")
    if right_ctx.shape[0] != CONTEXT_FRAMES:
        raise ValueError("right_ctx must hold exactly CONTEXT_FRAMES frames")

    pad_left = CONTEXT_FRAMES - left_ctx.shape[0]
    padded = np.concatenate(
        [
            np.zeros((pad_left, FEATURE_DIM), dtype=np.float64),
            left_ctx.astype(np.float64),
            features,
            right_ctx.astype(np.float64),
        ],
        axis=0,
    )
    n = features.shape[0]
    idx = np.arange(n)[:, None] + np.arange(WINDOW_FRAMES)[None, :]
    windows = padded[idx]  # (n, WINDOW_FRAMES, FEATURE_DIM)
    return windows.reshape(n, WINDOW_FRAMES * FEATURE_DIM)


_MODEL: TinyAcousticModel | None = None


def get_model() -> TinyAcousticModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = TinyAcousticModel()
    return _MODEL
