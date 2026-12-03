#!/usr/bin/env python3
"""End-to-end demo against a running service, using only the standard library.

It synthesises a deterministic 6-second "speech-like" recording, streams it in
uneven chunks, prints every chunk's newly confirmed characters and the frame
counters, then sends the same recording to a second session as one single
chunk.  The one-chunk session is the whole-recording reference: the streamed
subtitles must be identical to it.

    python demo/stream_demo.py --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import urllib.error
import urllib.request

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 320
FRAME_BYTES = FRAME_SAMPLES * 2


def synth_pcm(seconds: float = 6.0) -> bytes:
    rng = random.Random(20_261_202)
    total = int(seconds * SAMPLE_RATE)
    samples = [0.0] * total
    for start in range(0, total, FRAME_SAMPLES * 25):
        amp = rng.uniform(0.05, 0.45)
        freq = rng.uniform(120, 300)
        tremolo = rng.uniform(2, 6)
        length = min(FRAME_SAMPLES * 18, total - start)
        for i in range(length):
            t = i / SAMPLE_RATE
            env = 0.5 + 0.5 * math.sin(2 * math.pi * tremolo * t)
            taper = min(1.0, i / 800, (length - i) / 800)
            samples[start + i] = amp * taper * math.sin(2 * math.pi * freq * t) * env
    for i in range(total):
        samples[i] += rng.gauss(0.0, 0.01)

    frames = bytearray()
    for i in range(0, total, FRAME_SAMPLES):
        for value in samples[i : i + FRAME_SAMPLES]:
            v = max(-32768, min(32767, int(round(value * 32767))))
            frames += v.to_bytes(2, "little", signed=True)
    return bytes(frames)


def request(method: str, url: str, body: bytes | None = None) -> dict:
    req = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"{method} {url} -> {exc.code}: {exc.read()!r}") from exc
    return json.loads(raw) if raw else {}


def post_chunk(base: str, session_id: str, seq: int, pcm: bytes, final: bool) -> dict:
    url = (
        f"{base}/sessions/{session_id}/chunks"
        f"?seq={seq}&final={'true' if final else 'false'}"
    )
    return request("POST", url, pcm)


def stream(base: str, pcm: bytes, sizes: list[int]) -> dict:
    session_id = request("POST", f"{base}/sessions")["session_id"]
    seq = 0
    offset = 0
    print(f"  session {session_id}")
    for size in sizes:
        chunk = pcm[offset * FRAME_BYTES : (offset + size) * FRAME_BYTES]
        offset += size
        body = post_chunk(base, session_id, seq, chunk, final=False)
        print(
            f"  seq={body['seq']:>2} frames={body['frames_in_block']:>3} "
            f"extracted={body['frames_extracted']:>3} "
            f"reused={body['frames_reused']:>2} "
            f"retained={body['retained_frames']:>2} "
            f"new={body['new_text']!r}"
        )
        seq += 1
        if offset * FRAME_BYTES >= len(pcm):
            break
    tail = pcm[offset * FRAME_BYTES :]
    body = post_chunk(base, session_id, seq, tail, final=True)
    print(
        f"  seq={body['seq']:>2} frames={body['frames_in_block']:>3} "
        f"extracted={body['frames_extracted']:>3} "
        f"reused={body['frames_reused']:>2} "
        f"new={body['new_text']!r} tail={body['tail_text']!r}"
    )
    print(f"  done={body['done']} blocks={seq + 1}")
    print(f"  subtitle: {body['text']!r}")
    return body


def decode_once(base: str, pcm: bytes) -> dict:
    """Whole recording in one final chunk: the reference decode."""
    session_id = request("POST", f"{base}/sessions")["session_id"]
    body = post_chunk(base, session_id, 0, pcm, final=True)
    print(f"  subtitle: {body['text']!r}")
    return body


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    pcm = synth_pcm()
    total_frames = len(pcm) // FRAME_BYTES
    print(f"recording: {total_frames} frames ({len(pcm) / FRAME_BYTES * 0.02:.2f}s)")

    print("\n[1] streamed in uneven chunks")
    rng = random.Random(42)
    sizes: list[int] = []
    remaining = total_frames
    while remaining > 25:
        size = rng.randint(1, 14)
        sizes.append(size)
        remaining -= size
    streamed = stream(base, pcm, sizes)

    print("\n[2] whole recording as one final chunk (reference)")
    reference = decode_once(base, pcm)

    same = streamed["text"] == reference["text"]
    print(f"\nstreamed == whole-recording decode: {same}")
    if not same:
        print(f"  reference: {reference['text']!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
