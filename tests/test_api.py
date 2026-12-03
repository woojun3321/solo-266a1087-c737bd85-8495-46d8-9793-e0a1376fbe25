import asyncio

import httpx
import numpy as np
import pytest

from app.decoder import decode_whole
from app.main import SESSIONS, app

from .test_model import speech_like, tone


class SyncClient:
    """Tiny synchronous facade over httpx.AsyncClient + ASGITransport."""

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )

    def request(self, method, url, **kwargs):
        return asyncio.run(self._client.request(method, url, **kwargs))

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)

    def delete(self, url, **kwargs):
        return self.request("DELETE", url, **kwargs)

    def close(self) -> None:
        asyncio.run(self._client.aclose())


@pytest.fixture()
def client():
    SESSIONS.clear()
    c = SyncClient()
    try:
        yield c
    finally:
        c.close()
        SESSIONS.clear()


def post_chunk(client, session_id, frames, seq, final=False):
    return client.post(
        f"/sessions/{session_id}/chunks",
        params={"seq": seq, "final": str(final).lower()},
        content=np.ascontiguousarray(frames, dtype="<i2").tobytes(),
    )


def test_health_and_index(client):
    assert client.get("/health").json()["status"] == "ok"
    meta = client.get("/").json()
    assert meta["frame_bytes"] == 640
    assert meta["retained_frames_max"] == 4


def test_session_lifecycle_and_unknown_session(client):
    created = client.post("/sessions")
    assert created.status_code == 201
    info = created.json()
    assert info["next_seq"] == 0
    assert info["frame_bytes"] == 640
    session_id = info["session_id"]

    assert client.get(f"/sessions/{session_id}").json()["done"] is False
    assert client.delete(f"/sessions/{session_id}").status_code == 204
    assert client.get(f"/sessions/{session_id}").status_code == 404
    assert client.post("/sessions/nope/chunks", params={"seq": 0}).status_code == 404


def test_streamed_result_equals_whole_decode(client):
    frames = speech_like(220, seed=8)
    reference = decode_whole(frames.tobytes())
    session_id = client.post("/sessions").json()["session_id"]
    seq = 0
    texts = []
    for i in range(0, len(frames), 13):
        response = post_chunk(client, session_id, frames[i : i + 13], seq)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["seq"] == seq
        assert body["next_seq"] == seq + 1
        texts.append(body["text"])
        seq += 1
    final = post_chunk(client, session_id, frames[0:0], seq, final=True)
    body = final.json()
    assert body["done"] is True
    assert body["text"] == reference
    assert body["final"] is True
    assert all(
        later.startswith(earlier) for earlier, later in zip(texts, texts[1:])
    )


def test_final_flag_can_ride_on_the_last_audio_chunk(client):
    frames = speech_like(90, seed=4)
    reference = decode_whole(frames.tobytes())
    session_id = client.post("/sessions").json()["session_id"]
    seq = 0
    body = None
    for i in range(0, len(frames), 32):
        part = frames[i : i + 32]
        is_last = i + 32 >= len(frames)
        response = post_chunk(client, session_id, part, seq, final=is_last)
        assert response.status_code == 200, response.text
        body = response.json()
        seq += 1
        if is_last:
            break
    assert body["done"] is True
    assert body["text"] == reference


def test_wrong_seq_returns_409_and_session_keeps_waiting(client):
    frames = speech_like(60, seed=2)
    session_id = client.post("/sessions").json()["session_id"]
    first = post_chunk(client, session_id, frames[:10], 0)
    assert first.status_code == 200

    rejected = post_chunk(client, session_id, frames[10:20], 5)
    assert rejected.status_code == 409
    payload = rejected.json()
    assert payload["expected_seq"] == 1
    assert payload["received_seq"] == 5
    assert payload["error"] == "SequenceMismatch"

    snapshot = client.get(f"/sessions/{session_id}").json()
    assert snapshot["next_seq"] == 1
    assert snapshot["blocks"] == 1

    accepted = post_chunk(client, session_id, frames[10:20], 1)
    assert accepted.status_code == 200
    assert accepted.json()["next_seq"] == 2


def test_bad_payload_size_is_rejected(client):
    session_id = client.post("/sessions").json()["session_id"]
    response = client.post(
        f"/sessions/{session_id}/chunks", params={"seq": 0}, content=b"abc"
    )
    assert response.status_code == 422
    assert client.get(f"/sessions/{session_id}").json()["next_seq"] == 0

    empty = client.post(
        f"/sessions/{session_id}/chunks", params={"seq": 0}, content=b""
    )
    assert empty.status_code == 422


def test_chunk_after_final_is_rejected(client):
    session_id = client.post("/sessions").json()["session_id"]
    assert post_chunk(client, session_id, tone(5), 0, final=True).status_code == 200
    again = post_chunk(client, session_id, tone(2), 1)
    assert again.status_code == 409
    assert again.json()["error"] == "SessionFinished"


def test_response_reports_extracted_and_reused_frames(client):
    frames = speech_like(80, seed=6)
    session_id = client.post("/sessions").json()["session_id"]
    first = post_chunk(client, session_id, frames[:20], 0).json()
    assert first["frames_extracted"] == 20
    assert first["frames_reused"] == 0
    second = post_chunk(client, session_id, frames[20:40], 1).json()
    # Four retained frames plus 20 new ones.
    assert second["frames_extracted"] == 24
    assert second["frames_reused"] == 4
    assert second["retained_frames"] == 4


def test_sessions_are_isolated(client):
    frames_a = speech_like(40, seed=1)
    frames_b = speech_like(40, seed=2)
    id_a = client.post("/sessions").json()["session_id"]
    id_b = client.post("/sessions").json()["session_id"]
    a = post_chunk(client, id_a, frames_a[:20], 0).json()
    b = post_chunk(client, id_b, frames_b[:20], 0).json()
    # Each session accumulates only its own fingerprint.
    assert a["text"] != b["text"]
    assert client.get(f"/sessions/{id_a}").json()["text"] == a["text"]
    assert client.get(f"/sessions/{id_b}").json()["text"] == b["text"]
    assert client.get(f"/sessions/{id_a}").json()["next_seq"] == 1
    assert client.get(f"/sessions/{id_a}").json()["blocks"] == 1


def test_empty_recording_finishes_with_empty_text(client):
    session_id = client.post("/sessions").json()["session_id"]
    response = post_chunk(client, session_id, np.empty((0, 320)), 0, final=True)
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == ""
    assert body["done"] is True
    assert body["frames_extracted"] == 0


def test_oversized_block_is_rejected(client):
    session_id = client.post("/sessions").json()["session_id"]
    response = client.post(
        f"/sessions/{session_id}/chunks",
        params={"seq": 0},
        content=b"\x00" * (8 * 1024 * 1024 + 640),
    )
    assert response.status_code == 422
    assert client.get(f"/sessions/{session_id}").json()["next_seq"] == 0
