import random

import numpy as np
import pytest

from app.config import CONTEXT_FRAMES, FRAME_BYTES
from app.decoder import decode_whole
from app.session import (
    BadPayload,
    SequenceMismatch,
    SessionFinished,
    StreamingSession,
)

from .test_model import speech_like, tone


def run_stream(frames: np.ndarray, sizes) -> tuple[StreamingSession, list]:
    session = StreamingSession("test")
    results = []
    seq = 0
    pos = 0
    for size in sizes:
        if pos >= len(frames):
            break
        chunk = np.ascontiguousarray(frames[pos : pos + size], dtype="<i2")
        pos += size
        results.append(session.append_chunk(seq, chunk.tobytes(), False))
        seq += 1
    if pos < len(frames):
        results.append(
            session.append_chunk(
                seq,
                np.ascontiguousarray(frames[pos:], dtype="<i2").tobytes(),
                False,
            )
        )
        seq += 1
    results.append(session.append_chunk(seq, b"", True))
    return session, results


def test_single_chunk_matches_whole_decode():
    frames = speech_like(150)
    reference = decode_whole(frames.tobytes())
    session = StreamingSession("single")
    result = session.append_chunk(0, frames.tobytes(), True)
    assert result.text == reference
    assert result.done is True


def test_random_chunkings_match_whole_decode():
    frames = speech_like(260)
    reference = decode_whole(frames.tobytes())
    for trial in range(25):
        rng = random.Random(trial)
        sizes = [rng.randint(1, 25) for _ in range(400)]
        _, results = run_stream(frames, sizes)
        assert results[-1].text == reference, f"trial {trial} diverged"


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 7])
def test_fixed_chunk_sizes_match_whole_decode(size):
    frames = speech_like(90)
    reference = decode_whole(frames.tobytes())
    _, results = run_stream(frames, [size] * 200)
    assert results[-1].text == reference


def test_steady_tone_does_not_duplicate_labels_across_blocks():
    frames = tone(100)
    reference = decode_whole(frames.tobytes())
    session = StreamingSession("tone")
    seq = 0
    emissions = []
    for i in range(len(frames)):
        result = session.append_chunk(seq, frames[i : i + 1].tobytes(), False)
        if result.new_text:
            emissions.append(result.new_text)
        seq += 1
    final = session.append_chunk(seq, b"", True)
    assert emissions, "sanity: the tone must produce some characters"
    assert final.text == reference
    # One frame per chunk: no character may ever be emitted twice in a row.
    joined = "".join(emissions)
    assert all(a != b for a, b in zip(joined, joined[1:]))


def test_confirmed_text_is_a_growing_prefix():
    frames = speech_like(180)
    _, results = run_stream(frames, [9] * 400)
    texts = [r.text for r in results]
    assert all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:]))
    assert results[-1].text == decode_whole(frames.tobytes())


def test_final_tail_is_emitted_and_matches_whole_decode():
    frames = speech_like(64, seed=11)
    # Make the last frames loud so the flush has something to emit.
    frames[-3:] = tone(3, amp=0.4)
    reference = decode_whole(frames.tobytes())
    _, results = run_stream(frames, [5] * 20)
    final = results[-1]
    assert final.tail_text is not None
    assert final.tail_text, "the loud tail must produce a tail segment"
    assert final.text == reference
    assert results[-2].text == final.text[: len(results[-2].text)]


def test_session_context_stays_constant_for_long_recordings():
    frames = speech_like(1200, seed=5)
    session = StreamingSession("long")
    seq = 0
    retained = set()
    for i in range(0, len(frames), 11):
        result = session.append_chunk(
            seq, frames[i : i + 11].tobytes(), False
        )
        retained.add(result.retained_frames_after)
        seq += 1
    final = session.append_chunk(seq, b"", True)
    assert retained <= {2, 4}
    assert max(retained) <= 2 * CONTEXT_FRAMES
    assert final.text == decode_whole(frames.tobytes())
    assert final.retained_frames_after <= 2 * CONTEXT_FRAMES


def test_reporting_counts_reused_frames():
    frames = speech_like(200)
    session = StreamingSession("counts")
    seq = 0
    extracted = reused = 0
    for i in range(0, len(frames), 10):
        r = session.append_chunk(seq, frames[i : i + 10].tobytes(), False)
        extracted += r.frames_extracted
        reused += r.frames_reused
        seq += 1
    r = session.append_chunk(seq, b"", True)
    extracted += r.frames_extracted
    reused += r.frames_reused
    # A session always holds 2 unscored frames + their 2 left-context frames,
    # so every chunk after the first re-extracts 4 frames, and the final empty
    # chunk re-extracts them once more.
    assert reused == 4 * seq
    assert extracted == len(frames) + reused


def test_wrong_sequence_is_rejected_and_session_keeps_waiting():
    frames = speech_like(50)
    session = StreamingSession("seq")
    session.append_chunk(0, frames[:10].tobytes(), False)
    with pytest.raises(SequenceMismatch) as excinfo:
        session.append_chunk(2, frames[10:20].tobytes(), False)
    assert excinfo.value.expected == 1
    assert excinfo.value.received == 2
    # Nothing was committed: the same bytes are accepted at seq=1.
    result = session.append_chunk(1, frames[10:20].tobytes(), False)
    assert result.next_seq == 2
    assert session.snapshot()["blocks"] == 2


def test_bad_payload_is_rejected_without_committing():
    session = StreamingSession("bad")
    with pytest.raises(BadPayload):
        session.append_chunk(0, b"\x00" * 3, False)
    assert session.snapshot()["next_seq"] == 0
    assert session.snapshot()["blocks"] == 0


def test_finished_session_rejects_further_chunks():
    session = StreamingSession("done")
    session.append_chunk(0, tone(5).tobytes(), True)
    with pytest.raises(SessionFinished):
        session.append_chunk(1, b"", True)
    assert session.snapshot()["done"] is True


def test_sweep_removes_only_expired_finished_sessions(monkeypatch):
    from app import main as api

    api.SESSIONS.clear()
    api._last_sweep = 0.0
    old = StreamingSession("old")
    old.append_chunk(0, tone(5).tobytes(), True)
    old.finished_at = 0.0
    live = StreamingSession("live")
    live.append_chunk(0, tone(5).tobytes(), False)
    api.SESSIONS.update({"old": old, "live": live})

    api.sweep_finished(now=10_000.0)
    assert "old" not in api.SESSIONS
    assert "live" in api.SESSIONS
    api.SESSIONS.clear()
