import numpy as np
import pytest

from app.config import CONTEXT_FRAMES, FEATURE_DIM, FRAME_SAMPLES
from app.decoder import decode_whole, frame_labels
from app.features import extract_features, pcm_to_frames
from app.model import build_windows, get_model


def speech_like(n_frames: int, seed: int = 3) -> np.ndarray:
    """Deterministic synthetic recording: syllable bursts + light noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames * FRAME_SAMPLES) / 16_000
    sig = np.zeros(n_frames * FRAME_SAMPLES)
    for i in range(0, n_frames, 25):
        amp = rng.uniform(0, 0.5)
        freq = rng.uniform(120, 300)
        seg = slice(i * FRAME_SAMPLES, min((i + 18) * FRAME_SAMPLES, sig.size))
        local_t = t[seg] - t[seg][0]
        sig[seg] = (
            amp
            * np.sin(2 * np.pi * freq * local_t)
            * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 6) * local_t))
        )
    sig += rng.normal(0, 0.01, sig.shape)
    return np.ascontiguousarray(
        np.clip(sig * 32767, -32768, 32767).astype("<i2").reshape(n_frames, 320),
        dtype="<i2",
    )


def tone(n_frames: int, freq: float = 220.0, amp: float = 0.35) -> np.ndarray:
    """A steady tone: every frame's arg-max tends to repeat, which stresses
    cross-chunk duplicate-label collapsing."""
    t = np.arange(n_frames * FRAME_SAMPLES) / 16_000
    sig = np.clip(amp * np.sin(2 * np.pi * freq * t) * 32767, -32768, 32767)
    return np.ascontiguousarray(
        sig.astype("<i2").reshape(n_frames, FRAME_SAMPLES), dtype="<i2"
    )


def test_whole_decode_is_deterministic():
    pcm = speech_like(120).tobytes()
    assert decode_whole(pcm) == decode_whole(pcm)


def test_silence_decodes_to_blank():
    assert decode_whole(b"\x00" * (FRAME_SAMPLES * 2 * 20)) == ""


def test_model_windows_only_pad_at_recording_edges():
    frames = speech_like(30)
    features = extract_features(frames)
    windows = build_windows(
        features,
        np.empty((0, FEATURE_DIM)),
        np.zeros((CONTEXT_FRAMES, FEATURE_DIM)),
    ).reshape(30, 5, FEATURE_DIM)
    # First frame: two zero frames on the left, real frames on the right.
    assert np.all(windows[0, :2] == 0)
    assert np.all(windows[0, 2:] == features[0:3])
    # Middle frame: all five windows are real features.
    assert np.all(windows[10] == features[8:13])
    # Last frame: two zero frames on the right.
    assert np.all(windows[-1, 3:] == 0)
    assert np.all(windows[-1, :3] == features[-3:])


def test_frame_labels_repeat_on_steady_tone():
    labels = frame_labels(extract_features(tone(80)), get_model())
    repeats = sum(1 for a, b in zip(labels, labels[1:]) if a == b)
    assert repeats > len(labels) // 2


def test_feature_extraction_is_frame_local():
    """Chunked extraction must equal extraction of the concatenated frames."""
    frames = speech_like(120, seed=9)
    whole = extract_features(frames)
    parts = np.concatenate(
        [extract_features(frames[i : i + 7]) for i in range(0, len(frames), 7)],
        axis=0,
    )
    assert np.array_equal(whole, parts)
