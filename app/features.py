"""Deterministic per-frame feature extraction.

Features depend only on the frame itself.  Neighbouring frames are combined
later by the scorer, never here.  This is what makes chunked extraction
bit-identical to whole-recording extraction.
"""

from __future__ import annotations

import numpy as np

from .config import FEATURE_DIM, FRAME_BYTES, FRAME_SAMPLES

_EPS = 1e-9


def frame_count(pcm: bytes) -> int:
    if len(pcm) % FRAME_BYTES:
        raise ValueError(
            f"PCM payload is {len(pcm)} bytes; expected a multiple of "
            f"{FRAME_BYTES} bytes ({FRAME_SAMPLES} int16 samples per frame)"
        )
    return len(pcm) // FRAME_BYTES


def pcm_to_frames(pcm: bytes) -> np.ndarray:
    """Decode signed 16-bit little-endian mono PCM into (n, 320) int16."""
    n = frame_count(pcm)
    return np.frombuffer(pcm, dtype="<i2").reshape(n, FRAME_SAMPLES)


def extract_features(frames: np.ndarray) -> np.ndarray:
    """Return an (n, FEATURE_DIM) float64 matrix, one row per frame."""
    n = frames.shape[0]
    if n == 0:
        return np.empty((0, FEATURE_DIM), dtype=np.float64)

    x = frames.astype(np.float64) / 32768.0
    mean = x.mean(axis=1)
    centered = x - mean[:, None]
    var = np.mean(centered * centered, axis=1)
    std = np.sqrt(var)

    rms = np.sqrt(np.mean(x * x, axis=1))
    mean_abs = np.mean(np.abs(x), axis=1)
    peak = np.max(np.abs(x), axis=1)
    zcr = np.count_nonzero(
        np.signbit(x[:, 1:]) != np.signbit(x[:, :-1]), axis=1
    ) / float(FRAME_SAMPLES - 1)
    half = FRAME_SAMPLES // 2
    half_energy_delta = (
        np.mean(x[:, :half] * x[:, :half], axis=1)
        - np.mean(x[:, half:] * x[:, half:], axis=1)
    )
    diff_rms = np.sqrt(np.mean(np.diff(x, axis=1) ** 2, axis=1))
    skew = np.mean(centered**3, axis=1) / (std**3 + _EPS)

    return np.stack(
        [rms, mean_abs, peak, zcr, half_energy_delta, diff_rms, mean, skew],
        axis=1,
    ).astype(np.float64, copy=False)
