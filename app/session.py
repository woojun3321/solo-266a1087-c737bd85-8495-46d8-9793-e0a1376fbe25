"""Per-session streaming state and the chunk -> text algorithm.

Invariant that makes chunked decoding equal to one-shot decoding: every frame
is scored with exactly the same +-2 frame window, wherever a block boundary
falls.

A session therefore keeps a raw tail of at most ``RETAINED_FRAMES`` frames --
the (at most two) frames still waiting for their right neighbours plus up to
two already-scored frames that serve as left context.  That state is
constant-sized; nothing grows with the length of the recording.

The price of chunking is that the retained tail is re-extracted whenever the
next block arrives.  Each response reports ``frames_extracted`` (frames whose
features this request actually computed) and ``frames_reused`` (frames it
recomputed), so the duplicated work is visible.

All position bookkeeping uses absolute frame counters, so the retained window
is independent of the recording's length or the number of blocks.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .config import CONTEXT_FRAMES, FEATURE_DIM, FRAME_BYTES, RETAINED_FRAMES
from .decoder import score_features
from .features import extract_features, frame_count, pcm_to_frames
from .model import get_model

_ZERO_CTX = np.zeros((CONTEXT_FRAMES, FEATURE_DIM), dtype=np.float64)


class SessionError(Exception):
    status_code = 400


class SessionNotFound(SessionError):
    status_code = 404


class SessionFinished(SessionError):
    status_code = 409


class SequenceMismatch(SessionError):
    status_code = 409

    def __init__(self, expected: int, received: int) -> None:
        super().__init__(
            f"chunk sequence mismatch: expected seq={expected}, "
            f"received seq={received}; chunk rejected, session still expects "
            f"seq={expected}"
        )
        self.expected = expected
        self.received = received


class BadPayload(SessionError):
    status_code = 422


@dataclass
class ChunkResult:
    seq: int
    final: bool
    new_text: str
    text: str
    tail_text: str | None
    frames_in_block: int
    frames_extracted: int
    frames_reused: int
    frames_scored: int
    retained_frames_after: int
    next_seq: int
    done: bool


@dataclass
class StreamingSession:
    session_id: str
    next_seq: int = 0
    done: bool = False
    text: str = ""
    last_label: int | None = None
    kept_pcm: bytes = b""
    total_frames_received: int = 0
    total_frames_extracted: int = 0
    total_frames_scored: int = 0
    blocks: int = 0
    finished_at: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -- public API ------------------------------------------------------
    def append_chunk(self, seq: int, pcm: bytes, final: bool) -> ChunkResult:
        """Consume one chunk.  On any error, session state is untouched."""
        with self.lock:
            if self.done:
                raise SessionFinished(
                    f"session {self.session_id} is already finished"
                )
            if seq != self.next_seq:
                raise SequenceMismatch(self.next_seq, seq)

            if len(pcm) % FRAME_BYTES:
                raise BadPayload(
                    f"payload is {len(pcm)} bytes; expected a multiple of "
                    f"{FRAME_BYTES} bytes (int16 mono, "
                    f"{FRAME_BYTES // 2} samples per frame)"
                )
            n_new = frame_count(pcm)
            if n_new == 0 and not final:
                raise BadPayload("an empty chunk is only allowed with final=true")

            kept = pcm_to_frames(self.kept_pcm)
            kept_count = kept.shape[0]
            fresh = pcm_to_frames(pcm)
            buffer_frames = (
                np.concatenate([kept, fresh], axis=0) if kept_count else fresh
            )
            buffer_len = buffer_frames.shape[0]

            # Absolute index of buffer_frames[0].
            buffer_start = self.total_frames_received - kept_count
            start = self.total_frames_scored - buffer_start

            # Every frame except the last two now has its full right context.
            ready_end = max(start, buffer_len - CONTEXT_FRAMES)

            features = extract_features(buffer_frames)
            new_text, scored = self._score(features, start, ready_end, zero=False)

            tail_text: str | None = None
            if final:
                # Only the recording's true end is padded with zeros, exactly
                # as a whole-recording decode does.
                tail_text, tail_scored = self._score(
                    features, ready_end, buffer_len, zero=True
                )
                scored += tail_scored
                new_text += tail_text
                self.done = True
                self.finished_at = time.monotonic()

            self.text += new_text
            self.blocks += 1
            self.next_seq += 1
            self.total_frames_received += n_new
            self.total_frames_extracted += buffer_len
            self.total_frames_scored += scored
            self._retain(buffer_frames, buffer_start)

            return ChunkResult(
                seq=seq,
                final=final,
                new_text=new_text,
                text=self.text,
                tail_text=tail_text,
                frames_in_block=n_new,
                frames_extracted=buffer_len,
                frames_reused=kept_count,
                frames_scored=scored,
                retained_frames_after=len(self.kept_pcm) // FRAME_BYTES,
                next_seq=self.next_seq,
                done=self.done,
            )

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "session_id": self.session_id,
                "done": self.done,
                "next_seq": self.next_seq,
                "text": self.text,
                "blocks": self.blocks,
                "retained_frames": len(self.kept_pcm) // FRAME_BYTES,
                "total_frames_received": self.total_frames_received,
                "total_frames_extracted": self.total_frames_extracted,
                "total_frames_scored": self.total_frames_scored,
            }

    # -- internals -------------------------------------------------------
    def _score(
        self,
        features: np.ndarray,
        start: int,
        end: int,
        zero: bool,
    ) -> tuple[str, int]:
        if end <= start:
            return "", 0
        left_ctx = features[max(0, start - CONTEXT_FRAMES) : start]
        right_ctx = _ZERO_CTX if zero else features[end : end + CONTEXT_FRAMES]
        text, self.last_label = score_features(
            features[start:end], left_ctx, right_ctx, self.last_label, get_model()
        )
        return text, end - start

    def _retain(self, buffer_frames: np.ndarray, buffer_start: int) -> None:
        """Keep [total_frames_scored - 2, total_frames_received), at most 4 frames.

        The slice is taken by absolute index, so the retained window depends
        only on how far behind scoring is -- never on recording length.
        """
        buffer_end = buffer_start + buffer_frames.shape[0]
        keep_from = max(buffer_start, self.total_frames_scored - CONTEXT_FRAMES)
        tail = buffer_frames[keep_from - buffer_start :]
        if tail.shape[0] > RETAINED_FRAMES:
            tail = tail[-RETAINED_FRAMES:]
        assert tail.shape[0] <= RETAINED_FRAMES
        self.kept_pcm = np.ascontiguousarray(tail, dtype="<i2").tobytes()
