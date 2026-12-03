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


def get_preview(client, session_id):
    response = client.get(f"/sessions/{session_id}/preview")
    assert response.status_code == 200, response.text
    return response.json()


def test_preview_before_any_chunk_is_empty(client):
    session_id = client.post("/sessions").json()["session_id"]
    body = get_preview(client, session_id)
    assert body["next_seq"] == 0
    assert body["blocks"] == 0
    assert body["done"] is False
    assert body["text"] == ""
    assert body["preview_tail"] == ""
    assert body["preview_frames"] == 0
    assert body["retained_frames"] == 0


def test_preview_unknown_session_returns_404(client):
    assert client.get("/sessions/nope/preview").status_code == 404


def test_preview_reflects_last_committed_block(client):
    frames = speech_like(80, seed=3)
    session_id = client.post("/sessions").json()["session_id"]
    seq = 0
    for i in range(0, 40, 8):
        committed = post_chunk(client, session_id, frames[i : i + 8], seq).json()
        seq += 1
        preview = get_preview(client, session_id)
        # The preview names the next block and never outruns the commit.
        assert preview["next_seq"] == committed["next_seq"] == seq
        assert preview["blocks"] == seq
        assert preview["done"] is False
        # ``text`` is the confirmed text; the tail is a separate field.
        assert preview["text"] == committed["text"]
        assert isinstance(preview["preview_tail"], str)
        assert preview["preview_frames"] <= 2


def test_preview_text_is_the_confirmed_prefix(client):
    frames = speech_like(60, seed=1)
    session_id = client.post("/sessions").json()["session_id"]
    confirmed = ""
    for seq, start in enumerate(range(0, len(frames), 3)):
        preview_before = get_preview(client, session_id)
        committed = post_chunk(
            client, session_id, frames[start : start + 3], seq
        ).json()
        # After each commit, the preview's ``text`` is exactly the confirmed
        # subtitle, and the block it names is the one just committed + 1.
        after = get_preview(client, session_id)
        assert after["text"] == committed["text"]
        assert after["next_seq"] == committed["next_seq"]
        # The speculative tail from before the commit is never folded into
        # ``text``: confirmed output only contains what a later block proved.
        assert preview_before["text"] == confirmed
        confirmed = committed["text"]
    assert len(confirmed) > 0


def test_preview_tail_is_rewritten_by_later_audio(client):
    frames = speech_like(60, seed=1)
    session_id = client.post("/sessions").json()["session_id"]
    found_rewrite = None
    tails = []
    for seq, start in enumerate(range(0, len(frames), 3)):
        preview_before = get_preview(client, session_id)
        committed = post_chunk(
            client, session_id, frames[start : start + 3], seq
        ).json()
        if preview_before["preview_tail"] and preview_before["blocks"] >= 1:
            tails.append(
                (preview_before["preview_tail"], committed["new_text"], seq)
            )
        if (
            found_rewrite is None
            and preview_before["preview_tail"]
            and preview_before["preview_tail"] != committed["new_text"]
        ):
            found_rewrite = (preview_before["preview_tail"], committed["new_text"])
    assert found_rewrite is not None, tails
    # A guessed tail that does not survive is simply dropped, not carried.
    assert found_rewrite[1] != found_rewrite[0]


def test_preview_is_empty_after_final_block(client):
    frames = speech_like(40, seed=2)
    session_id = client.post("/sessions").json()["session_id"]
    post_chunk(client, session_id, frames[:20], 0)
    preview = get_preview(client, session_id)
    if preview["preview_tail"]:
        assert preview["done"] is False
    final = post_chunk(client, session_id, frames[20:], 1, final=True).json()
    assert final["done"] is True
    after = get_preview(client, session_id)
    assert after["done"] is True
    assert after["preview_tail"] == ""
    assert after["preview_frames"] == 0
    assert after["text"] == final["text"]
    assert after["next_seq"] == final["next_seq"]


def test_preview_does_not_change_committed_text_or_counters(client):
    frames = speech_like(150, seed=7)
    reference = decode_whole(frames.tobytes())
    # Session A: read the preview after every chunk.  Session B: never read it.
    ids = {name: client.post("/sessions").json()["session_id"]
           for name in ("with_preview", "without_preview")}
    texts = {name: [] for name in ids}
    seq = 0
    for start in range(0, len(frames), 7):
        chunk = frames[start : start + 7]
        for name in ids:
            texts[name].append(
                post_chunk(client, ids[name], chunk, seq).json()["text"]
            )
        get_preview(client, ids["with_preview"])
        seq += 1
    for name in ids:
        assert texts[name][-1] == reference
        final = post_chunk(client, ids[name], frames[0:0], seq, final=True)
        assert final.json()["text"] == reference
    a = client.get(f"/sessions/{ids['with_preview']}").json()
    b = client.get(f"/sessions/{ids['without_preview']}").json()
    for key in ("text", "blocks", "next_seq", "total_frames_received",
                "total_frames_extracted", "total_frames_scored",
                "retained_frames"):
        assert a[key] == b[key], key


def test_preview_steady_tone_does_not_duplicate_across_blocks(client):
    frames = tone(60)
    session_id = client.post("/sessions").json()["session_id"]
    payloads = []
    for seq, start in enumerate(range(0, len(frames), 2)):
        committed = post_chunk(
            client, session_id, frames[start : start + 2], seq
        ).json()
        payloads.append(committed["new_text"])
        preview = get_preview(client, session_id)
        # Confirmed text never repeats back-to-back characters across blocks.
        joined = "".join(payloads)
        assert all(a != b for a, b in zip(joined, joined[1:]))
        # The preview's confirmed text is the same string the blocks reported.
        assert preview["text"] == committed["text"]
    final = post_chunk(client, session_id, frames[0:0], len(payloads), final=True).json()
    assert final["text"] == decode_whole(frames.tobytes())
    assert get_preview(client, session_id)["preview_tail"] == ""


def test_preview_served_while_a_chunk_is_still_decoding(client, monkeypatch):
    """A preview GET must see the previous commit while the next chunk runs."""
    import threading

    from app import main as api

    frames = speech_like(4000, seed=4)
    session_id = client.post("/sessions").json()["session_id"]
    post_chunk(client, session_id, frames[:50], 0)
    before = get_preview(client, session_id)
    assert before["blocks"] == 1

    release = threading.Event()
    entered = threading.Event()

    real_preview = api.StreamingSession._preview_tail

    def blocking_preview_tail(self, features, start, end):
        entered.set()
        release.wait(timeout=10)
        return real_preview(self, features, start, end)

    monkeypatch.setattr(api.StreamingSession, "_preview_tail", blocking_preview_tail)

    result = {}

    def submit():
        # A non-final block so the preview path (and its hook) runs.
        result["body"] = post_chunk(
            client, session_id, frames[50:], 1, final=False
        ).json()

    thread = threading.Thread(target=submit)
    thread.start()
    assert entered.wait(timeout=5), "the decode never reached the scoring step"
    during = get_preview(client, session_id)
    # Still the previous block: the in-flight chunk is not visible yet.
    assert during["blocks"] == 1
    assert during["next_seq"] == 1
    assert during["text"] == before["text"]
    assert during["done"] is False
    release.set()
    thread.join(timeout=10)
    after = get_preview(client, session_id)
    assert after["blocks"] == 2
    assert after["next_seq"] == 2
    assert after["done"] is False
    assert result["body"]["next_seq"] == 2
    # Close it out and the preview goes empty.
    final = post_chunk(client, session_id, frames[0:0], 2, final=True).json()
    assert final["done"] is True
    done = get_preview(client, session_id)
    assert done["done"] is True
    assert done["preview_tail"] == ""


def test_preview_tail_predicts_final_flush_for_empty_final_chunk(client):
    """If the recording simply ends, the pending tail is confirmed verbatim."""
    frames = speech_like(70, seed=3)
    session_id = client.post("/sessions").json()["session_id"]
    seq = 0
    for start in range(0, len(frames), 4):
        post_chunk(client, session_id, frames[start : start + 4], seq)
        seq += 1
    guessed = get_preview(client, session_id)["preview_tail"]
    final = post_chunk(client, session_id, frames[0:0], seq, final=True).json()
    # No more audio intervened, so the speculative tail is exactly what the
    # zero right padding at the true end confirms.
    assert final["tail_text"] == guessed
    assert get_preview(client, session_id)["preview_tail"] == ""
