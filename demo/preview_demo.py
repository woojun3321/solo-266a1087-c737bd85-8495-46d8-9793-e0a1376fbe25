#!/usr/bin/env python3
"""End-to-end demo of the subtitle preview API.

Streams a deterministic "speech-like" recording in small chunks.  After each
committed chunk it asks ``GET /sessions/{id}/preview`` for the current best
subtitle (``text`` plus a speculative ``preview_tail``), shows the guess, and
then shows how much of it the next chunk actually confirmed.  A rewrite line
is printed whenever the guess and the confirmation differ in the interesting
way: the guess was a substitute, not a prefix.

    python demo/preview_demo.py --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import math
import random
import urllib.error
import urllib.request

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 320
FRAME_BYTES = FRAME_SAMPLES * 2


def synth_pcm(seconds: float = 3.0) -> bytes:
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


def get_preview(base: str, session_id: str) -> dict:
    return request("GET", f"{base}/sessions/{session_id}/preview")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--block-frames", type=int, default=4)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    pcm = synth_pcm()
    total_frames = len(pcm) // FRAME_BYTES
    session_id = request("POST", f"{base}/sessions")["session_id"]
    print(f"session {session_id}: {total_frames} frames, "
          f"{args.block_frames}-frame blocks")

    seq = 0
    last_preview_tail = ""
    rewrites = 0
    for start in range(0, total_frames, args.block_frames):
        chunk = pcm[
            start * FRAME_BYTES : (start + args.block_frames) * FRAME_BYTES
        ]
        committed = post_chunk(base, session_id, seq, chunk, final=False)
        seq += 1
        preview = get_preview(base, session_id)
        best = preview["text"] + preview["preview_tail"]
        mark = ""
        # The previous guess is "confirmed" when the next block's new text
        # begins with it; anything else means later audio rewrote it.
        if last_preview_tail and not committed["new_text"].startswith(
            last_preview_tail
        ):
            mark = (f"   <- guess {last_preview_tail!r} rewritten to "
                    f"{committed['new_text']!r}")
            rewrites += 1
        print(
            f"seq={committed['seq']:>2} confirmed={committed['new_text']!r:>6} "
            f"preview={best!r:>8} "
            f"(tail={preview['preview_tail']!r}, "
            f"frames={preview['preview_frames']}){mark}"
        )
        last_preview_tail = preview["preview_tail"]

    final = post_chunk(base, session_id, seq, pcm[0:0], final=True)
    after = get_preview(base, session_id)
    print(f"\nfinal: text={final['text']!r} tail_text={final['tail_text']!r}")
    print(f"preview after final: tail={after['preview_tail']!r} "
          f"done={after['done']} next_seq={after['next_seq']}")
    print(f"confirmed rewritten guesses: {rewrites}")
    if after["done"] is not True or after["preview_tail"] != "":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
