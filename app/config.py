"""Fixed, deterministic audio / model geometry shared by every code path."""

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 320  # 20 ms
FRAME_BYTES = FRAME_SAMPLES * 2  # signed 16-bit little-endian, mono

# The scorer looks at the current frame plus two frames on each side.
CONTEXT_FRAMES = 2
WINDOW_FRAMES = 2 * CONTEXT_FRAMES + 1

FEATURE_DIM = 8
HIDDEN_DIM = 32

BLANK = "<blank>"
VOCAB = [BLANK, *"abcdefghijklmnopqrstuvwxyz", " "]
BLANK_INDEX = 0
VOCAB_SIZE = len(VOCAB)

MODEL_ID = "tiny-mlp-ctx2-v1"
MODEL_SEED = 141

# Energy-aware blank bias: silence should decode to CTC blank.  These are part
# of the deterministic model definition, not request-time tuning.
BLANK_BIAS_OFFSET = 2.0
BLANK_BIAS_ENERGY_SCALE = 25.0

# Largest accepted HTTP body for one block (raw PCM). 8 MiB ~= 4.3 minutes.
MAX_BLOCK_BYTES = 8 * 1024 * 1024

# How many frames around a chunk boundary end up being re-extracted.  The
# pending tail (CONTEXT_FRAMES) plus its left context (CONTEXT_FRAMES) is kept
# as raw PCM, so session context stays constant for the whole recording.
RETAINED_FRAMES = 2 * CONTEXT_FRAMES
