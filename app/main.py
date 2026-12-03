"""FastAPI service for chunked streaming CTC decoding.

Transport contract
------------------
* ``POST /sessions`` creates a session; the reply carries its initial
  ``next_seq`` (0).
* ``POST /sessions/{id}/chunks?seq=<n>&final=<bool>`` takes raw PCM in the
  request body (signed 16-bit little-endian, mono, 16 kHz, 320 samples per
  frame, so every body must be a multiple of 640 bytes).
* Chunks must arrive exactly in order.  A wrong ``seq`` is rejected with 409
  and the session keeps waiting for the same ``seq`` -- nothing is committed.
* ``final=true`` may be sent on the last chunk (with or without audio) or as
  one extra empty chunk after it.  It flushes the held tail with zero
  right-context and closes the session.
* Every reply contains only the characters that became confirmable with this
  chunk (``new_text``) plus the accumulated ``text``.  Confirmed text is
  never rewritten, so earlier replies always remain a prefix of later ones.
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .config import (
    CONTEXT_FRAMES,
    FRAME_BYTES,
    FRAME_SAMPLES,
    MAX_BLOCK_BYTES,
    MODEL_ID,
    RETAINED_FRAMES,
    SAMPLE_RATE,
    VOCAB,
)
from .session import (
    BadPayload,
    SessionError,
    SessionNotFound,
    SequenceMismatch,
    StreamingSession,
)

# Finished sessions are kept briefly so a client can read the final snapshot,
# then swept.  This bounds memory in a long-running process.
FINISHED_SESSION_TTL_S = 10 * 60
_last_sweep = 0.0

SESSIONS: dict[str, StreamingSession] = {}


def sweep_finished(now: float) -> None:
    global _last_sweep
    if now - _last_sweep < 60:
        return
    _last_sweep = now
    for session_id, session in list(SESSIONS.items()):
        if session.done and now - session.finished_at > FINISHED_SESSION_TTL_S:
            SESSIONS.pop(session_id, None)


@asynccontextmanager
async def lifespan(_: FastAPI):
    SESSIONS.clear()
    yield
    SESSIONS.clear()


app = FastAPI(
    title="Streaming CTC subtitle service",
    version="1.0.0",
    lifespan=lifespan,
)


class SessionCreated(BaseModel):
    session_id: str
    next_seq: int
    model_id: str
    sample_rate: int
    frame_samples: int
    frame_bytes: int
    retained_frames_max: int
    vocab: list[str]


class ChunkReply(BaseModel):
    session_id: str
    seq: int
    final: bool
    next_seq: int
    done: bool
    new_text: str
    tail_text: str | None
    text: str
    frames_in_block: int
    frames_extracted: int
    frames_reused: int
    frames_scored: int
    retained_frames: int


class PreviewReply(BaseModel):
    session_id: str
    # The block number the next committed chunk must use.  While a chunk is
    # being decoded this still names the block that is in flight: the reply
    # reflects the previous commit, not that partial work.
    next_seq: int
    blocks: int
    done: bool
    # Confirmed subtitle up to the last committed block.  Never includes the
    # speculative tail.
    text: str
    # Best guess for characters the last committed block could not confirm,
    # scored with the real left context and zero right padding.  It may be
    # rewritten by the next block and must replace (not extend) ``text``.
    preview_tail: str
    # How many trailing frames (at most CONTEXT_FRAMES) produced that guess.
    preview_frames: int
    retained_frames: int


@app.exception_handler(SessionError)
async def session_error_handler(_: Request, exc: SessionError) -> JSONResponse:
    payload: dict = {"error": type(exc).__name__, "detail": str(exc)}
    if isinstance(exc, SequenceMismatch):
        payload["expected_seq"] = exc.expected
        payload["received_seq"] = exc.received
    return JSONResponse(status_code=exc.status_code, content=payload)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_id": MODEL_ID, "sessions": len(SESSIONS)}


@app.get("/")
def index() -> dict:
    return {
        "model_id": MODEL_ID,
        "sample_rate": SAMPLE_RATE,
        "frame_samples": FRAME_SAMPLES,
        "frame_bytes": FRAME_BYTES,
        "context_frames_each_side": CONTEXT_FRAMES,
        "retained_frames_max": RETAINED_FRAMES,
        "vocab": VOCAB,
        "endpoints": [
            "POST /sessions",
            "POST /sessions/{id}/chunks?seq=N&final=false",
            "GET /sessions/{id}",
            "GET /sessions/{id}/preview",
            "DELETE /sessions/{id}",
        ],
    }


@app.post("/sessions", status_code=201, response_model=SessionCreated)
def create_session() -> SessionCreated:
    sweep_finished(time.monotonic())
    session_id = uuid.uuid4().hex
    SESSIONS[session_id] = StreamingSession(session_id=session_id)
    return SessionCreated(
        session_id=session_id,
        next_seq=0,
        model_id=MODEL_ID,
        sample_rate=SAMPLE_RATE,
        frame_samples=FRAME_SAMPLES,
        frame_bytes=FRAME_BYTES,
        retained_frames_max=RETAINED_FRAMES,
        vocab=VOCAB,
    )


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    session = SESSIONS.get(session_id)
    if session is None:
        raise SessionNotFound(f"unknown session {session_id}")
    return session.snapshot()


@app.get("/sessions/{session_id}/preview", response_model=PreviewReply)
def get_preview(session_id: str) -> PreviewReply:
    """Subtitle preview for the last committed block.

    Reads the atomically published snapshot without the session lock, so a
    query served while the next block is still being decoded returns the
    previous block's preview rather than waiting for it.
    """
    session = SESSIONS.get(session_id)
    if session is None:
        raise SessionNotFound(f"unknown session {session_id}")
    state = session.preview_snapshot()
    if state is None:
        # No chunk has been committed yet: nothing to preview.
        return PreviewReply(
            session_id=session_id,
            next_seq=0,
            blocks=0,
            done=False,
            text="",
            preview_tail="",
            preview_frames=0,
            retained_frames=0,
        )
    return PreviewReply(
        session_id=state.session_id,
        next_seq=state.next_seq,
        blocks=state.blocks,
        done=state.done,
        text=state.text,
        preview_tail=state.preview_tail,
        preview_frames=state.preview_frames,
        retained_frames=state.retained_frames,
    )


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str) -> Response:
    if SESSIONS.pop(session_id, None) is None:
        raise SessionNotFound(f"unknown session {session_id}")
    return Response(status_code=204)


@app.post("/sessions/{session_id}/chunks", response_model=ChunkReply)
async def submit_chunk(
    session_id: str,
    request: Request,
    seq: int = Query(..., ge=0),
    final: bool = Query(False),
) -> ChunkReply:
    session = SESSIONS.get(session_id)
    if session is None:
        raise SessionNotFound(f"unknown session {session_id}")

    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > MAX_BLOCK_BYTES:
        raise BadPayload(
            f"chunk body exceeds {MAX_BLOCK_BYTES} bytes; split it into smaller blocks"
        )
    body = await request.body()
    if len(body) > MAX_BLOCK_BYTES:
        raise BadPayload(
            f"chunk body exceeds {MAX_BLOCK_BYTES} bytes; split it into smaller blocks"
        )

    result = await run_in_threadpool(session.append_chunk, seq, body, final)
    return ChunkReply(
        session_id=session_id,
        seq=result.seq,
        final=result.final,
        next_seq=result.next_seq,
        done=result.done,
        new_text=result.new_text,
        tail_text=result.tail_text,
        text=result.text,
        frames_in_block=result.frames_in_block,
        frames_extracted=result.frames_extracted,
        frames_reused=result.frames_reused,
        frames_scored=result.frames_scored,
        retained_frames=result.retained_frames_after,
    )
