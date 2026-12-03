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


@dataclass(frozen=True)
class PreviewState:
    """Immutable snapshot of the last committed progress, for the preview API.

    Published atomically at the end of every successful chunk commit, so a
    preview request never has to take the session lock -- it keeps answering
    with the previous block's preview while the next block is being scored.
    """

    session_id: str
    next_seq: int
    blocks: int
    done: bool
    text: str
    preview_tail: str
    preview_frames: int
    retained_frames: int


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
    # Published atomically at the end of every successful commit.  The preview
    # endpoint reads it without taking ``lock``, so it can answer with the
    # previous block's speculative tail while the next block is being scored.
    _preview: PreviewState | None = field(default=None, repr=False)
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
                # as a whole-recording decode does.  Nothing is left pending,
                # so no speculative tail is produced either.
                tail_text, tail_scored = self._score(
                    features, ready_end, buffer_len, zero=True
                )
                preview_tail, preview_frames = "", 0
                scored += tail_scored
                new_text += tail_text
                self.done = True
                self.finished_at = time.monotonic()
            else:
                # Speculative characters for the frames this block could not
                # yet confirm.  ``self.last_label`` now carries the arg-max of
                # the last scored frame, i.e. the CTC context the pending
                # frames inherit.  Scoring them with zero right padding is the
                # best guess available until the next block arrives.  The
                # helper passes the carry-in through, so ``last_label`` is not
                # modified and the guess can never leak into the real decode.
                preview_tail, preview_frames = self._preview_tail(
                    features, ready_end, buffer_len
                )

            self.text += new_text
            self.blocks += 1
            self.next_seq += 1
            self.total_frames_received += n_new
            self.total_frames_extracted += buffer_len
            self.total_frames_scored += scored
            self._retain(buffer_frames, buffer_start)
            retained = len(self.kept_pcm) // FRAME_BYTES
            self._preview = PreviewState(
                session_id=self.session_id,
                next_seq=self.next_seq,
                blocks=self.blocks,
                done=self.done,
                text=self.text,
                preview_tail=preview_tail,
                preview_frames=preview_frames,
                retained_frames=retained,
            )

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

    def preview_snapshot(self) -> PreviewState | None:
        """Lock-free read of the last committed preview.

        Deliberately does not take ``lock``: while another request is inside
        ``append_chunk`` the caller still gets the previous block's state
        instead of blocking on the in-flight decode.  ``append_chunk`` only
        publishes the record after all of its state updates, so any record
        read here is a consistent committed version.
        """
        return self._preview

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

    def _preview_tail(
        self,
        features: np.ndarray,
        start: int,
        end: int,
    ) -> tuple[str, int]:
        """Speculatively decode the frames a block could not yet confirm.

        ``features[start:end]`` are the frames still missing their right
        neighbours.  They are scored with the left context that is actually
        available, the current CTC carry-in and zero right padding -- the best
        guess available without waiting for more audio.  The result is
        disposable: it is never appended to ``text`` and the CTC carry-in is
        passed through unchanged, so it cannot leak into the committed decode.
        """
        if end <= start:
            return "", 0
        left_ctx = features[max(0, start - CONTEXT_FRAMES) : start]
        text, _ = score_features(
            features[start:end], left_ctx, _ZERO_CTX, self.last_label, get_model()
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
