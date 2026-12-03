# Streaming CTC subtitle service

Chunked audio in, confirmed subtitle text out. A FastAPI service accepts
numbered PCM blocks per session, decodes them with a tiny deterministic
CTC model, and returns the characters that became confirmable with each block.
The concatenation of all responses is **identical** to decoding the whole
recording in one pass.

## Contract

Audio format (no headers, no container): signed 16-bit little-endian mono PCM,
16 000 Hz, 320 samples (20 ms) per frame, so every request body is a multiple
of **640 bytes**. Frame features are extracted per frame; the scorer looks at
the current frame plus two frames on each side.

| Endpoint | Purpose |
| --- | --- |
| `POST /sessions` | Create a session. Reply contains `session_id`, `next_seq=0`, format constants and the vocabulary. |
| `POST /sessions/{id}/chunks?seq=N&final=false` | Send block `N` as the raw body. |
| `GET /sessions/{id}` | Snapshot: next expected seq, accumulated text, counters. |
| `GET /sessions/{id}/preview` | Subtitle preview for the last committed block: next block number, confirmed text and a speculative tail. |
| `DELETE /sessions/{id}` | Drop a session. |
| `GET /health`, `GET /` | Liveness and format metadata. |

Rules:

* Blocks must arrive exactly in order. A wrong `seq` returns **409** with
  `expected_seq` / `received_seq`; the block is not consumed and the session
  still waits for the same next block.
* A body that is not a whole number of 640-byte frames, or an empty body
  without `final=true`, returns **422** and is not consumed.
* `final=true` may be set on the last audio block, or sent as one extra empty
  block afterwards. That flushes the held tail and closes the session; later
  blocks return 409.
* Each reply contains `new_text` (confirmed by this block only), `text`
  (everything confirmed so far) and, on the final block, `tail_text`.
  `text` only ever grows -- earlier replies stay prefixes of later ones.
* Finished sessions are kept for 10 minutes so the final snapshot stays
  readable, then swept; `DELETE` removes one immediately.

Bodies over 8 MiB (~4.3 min of audio) are rejected; split them into more blocks.

### Subtitle preview

`GET /sessions/{id}/preview` answers the question "what might the next character
be?" without waiting for the next block. It returns:

| Field | Meaning |
| --- | --- |
| `next_seq` | Block number the next committed chunk must use. |
| `blocks` | How many chunks have been committed. |
| `done` | Whether the recording has been finalised. |
| `text` | Confirmed subtitle after the last committed block. |
| `preview_tail` | Best guess for letters the last block could **not** yet confirm. |
| `preview_frames` | How many trailing frames (at most 2) produced that guess. |
| `retained_frames` | Same constant-sized state counter as the chunk reply. |

The tail is speculative. The pending frames are scored with the same model,
the real left context and the current CTC carry-in, padding the missing right
frames with zero features. When more audio arrives the next block may confirm
a different string, so a client updating a subtitle line should render
`text + preview_tail` and **replace** the previous `text + preview_tail`
rather than append to it. On the final block `preview_tail` is empty because
the tail has already been flushed into `text`.

The preview is computed from a snapshot published only after a block commits.
A query issued while the next block is still being decoded therefore returns
the previous block's preview instead of blocking on the in-flight work. The
scoring pass for the preview never writes `text`, the CTC carry-in
(`last_label`) or any counter, so reading the preview cannot change the
official subtitle.

## Reported counters

`frames_in_block` is the audio in this request. `frames_extracted` is how many
frames this request actually ran feature extraction on, and `frames_reused` is
how many of those had already been extracted in an earlier block. A session
keeps at most **4 frames** of state (2 frames waiting for their right
neighbours + 2 frames of left context), so `retained_frames` never exceeds 4
and does not grow with the recording. `frames_reused` is the visible cost of
chunking: 4 extra frame extractions per block boundary here (for a
whole-recording decode it is 0).

## Model

`app/model.py` is a 2-hidden-layer MLP over an 8-dimensional hand-crafted frame
feature vector (RMS, mean-abs, peak, zero-crossing rate, half-frame energy
delta, difference RMS, DC mean, skew), applied to a 5-frame window
(`features[-2..+2]`). Weights come from a fixed seed; nothing is trained and
nothing is random at request time, so results are bit-reproducible on CPU.
An energy-dependent blank bias makes silence decode to CTC blank and speech
to letters. The vocabulary is `blank`, `a`–`z`, space.

## Why chunked == whole

Every frame is scored with the same 5-frame window no matter where a block
boundary falls. The session only pads with zeros where the recording genuinely
starts or ends. CTC greedy collapse carries the previous frame's arg-max across
blocks (`last_label`), so a label repeated across a boundary emits one
character, not two.

## Run

```bash
docker compose up --build        # service on http://localhost:8000
python demo/stream_demo.py       # streamed vs one-shot comparison
python demo/preview_demo.py      # preview tail, then rewrite on next chunk
```

Or locally:

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --port 8000
python -m pytest
```

## Demo requests (curl)

```bash
# create a session
curl -s -X POST localhost:8000/sessions
# {"session_id":"...","next_seq":0,...}

# a 640-byte (one-frame) block, seq 0, not final
curl -s -X POST --data-binary @block0.pcm \
  'localhost:8000/sessions/<id>/chunks?seq=0&final=false'

# a wrong seq: rejected, session still expects the same next seq
curl -s -X POST --data-binary @block9.pcm \
  'localhost:8000/sessions/<id>/chunks?seq=9&final=false'
# {"error":"SequenceMismatch","detail":"...","expected_seq":1,"received_seq":9}

# the correct next block, then end of recording
curl -s -X POST --data-binary @block1.pcm \
  'localhost:8000/sessions/<id>/chunks?seq=1&final=false'

# preview while the next block is still arriving: the previous block's
# confirmed text plus a speculative tail for the two held-back frames
curl -s localhost:8000/sessions/<id>/preview
# {"session_id":"...","next_seq":2,"blocks":2,"done":false,
#  "text":"su","preview_tail":"m","preview_frames":2,...}

curl -s -X POST --data-binary '' \
  'localhost:8000/sessions/<id>/chunks?seq=2&final=true'
# after final: preview_tail is "" and text holds the flushed tail
```

`blockN.pcm` is raw int16 PCM; generate one with
`python -c "..."` or slice a WAV with `ffmpeg -f s16le -ar 16000 -ac 1`.

## Tests

`python -m pytest` covers: chunked vs whole-recording equality over random and
fixed chunk sizes (including single-frame blocks), duplicate labels on a
steady tone across every boundary, final tail flush, constant session state
over long recordings, counter accounting, and the HTTP contract (wrong seq,
bad payload, chunks after final, prefix-monotonic text). The preview API is
covered for its field contract, tail rewrites when later audio contradicts the
guess, empty tail after final, non-interference with confirmed text and
counters, and a preview query served while a chunk is still decoding.
