#!/usr/bin/env python3
"""Write an untrained, deterministic GGUF v3 Llama for native KV correctness tests.

Standard library only; no downloads or existing model files are used. This is a
random synthetic fixture, NOT a usable language model or a throughput benchmark.
Its ordinary attention (not recurrent/hybrid) can exercise real CPU/Metal KV
reuse. Compare cached/uncached results on the same backend, not semantic quality.

From the repository root (the output directory must already exist):
    python3 tests/tiny_llama_fixture.py target/tiny-native-kv/fixture.gguf

Output is opened exclusively: an existing file, including a symlink, is never
replaced. To regenerate, choose a fresh output path or explicitly move the old
fixture aside first. Geometry and PRNG seed are fixed for reproducibility.
"""

import argparse
import hashlib
import math
from pathlib import Path
import struct
import sys


ALIGNMENT = 32
EMBEDDING = 32
HEADS = 2
LAYERS = 2
FEED_FORWARD = 64
CONTEXT = 512
VOCAB = 260
SEED = 0x4B565445

# GGUF metadata value types, distinct from the GGML tensor type (F32 = 0).
UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY = 4, 5, 6, 7, 8, 9


def gguf_string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def gguf_value(kind, value):
    if kind == STRING:
        return gguf_string(value)
    if kind == ARRAY:
        element_kind, elements = value
        return struct.pack("<IQ", element_kind, len(elements)) + b"".join(
            gguf_value(element_kind, element) for element in elements
        )
    return struct.pack({UINT32: "<I", INT32: "<i", FLOAT32: "<f", BOOL: "<?"}[kind], value)


def byte_symbols():
    """GPT-2 byte alphabet, in byte-ID order, as in src/import/hf_tokenizer.rs."""
    extra = 0
    tokens = []
    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or 174 <= byte <= 255:
            codepoint = byte
        else:
            codepoint = 256 + extra
            extra += 1
        tokens.append(chr(codepoint))
    return tokens


def metadata():
    tokens = byte_symbols() + ["<s>", "</s>", "<|eot_id|>", "<|eom_id|>"]
    entries = [
        ("general.architecture", STRING, "llama"),
        ("general.name", STRING, "tiny-native-kv-random-untrained"),
        ("general.description", STRING,
         "Deterministic random UNTRAINED fixture for native KV correctness only; "
         "NOT a usable model or a throughput benchmark."),
        ("general.alignment", UINT32, ALIGNMENT),
        ("general.file_type", UINT32, 0),  # ALL_F32
    ]
    for key, value in [
        ("context_length", CONTEXT),
        ("embedding_length", EMBEDDING),
        ("feed_forward_length", FEED_FORWARD),
        ("block_count", LAYERS),
        ("vocab_size", VOCAB),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", HEADS),
        ("attention.key_length", EMBEDDING // HEADS),
        ("attention.value_length", EMBEDDING // HEADS),
        ("rope.dimension_count", EMBEDDING // HEADS),
    ]:
        entries.append(("llama." + key, UINT32, value))
    entries.extend([
        ("llama.attention.layer_norm_rms_epsilon", FLOAT32, 1e-5),
        ("llama.rope.freq_base", FLOAT32, 10000.0),
        ("llama.rope.scaling.type", STRING, "none"),
        ("tokenizer.ggml.model", STRING, "gpt2"),
        ("tokenizer.ggml.pre", STRING, "gpt-2"),
        ("tokenizer.ggml.tokens", ARRAY, (STRING, tokens)),
        ("tokenizer.ggml.token_type", ARRAY, (INT32, [1] * 256 + [3] * 4)),
        # A typed empty array is required even for a byte-only BPE vocabulary.
        ("tokenizer.ggml.merges", ARRAY, (STRING, [])),
        ("tokenizer.ggml.bos_token_id", UINT32, 256),
        ("tokenizer.ggml.eos_token_id", UINT32, 257),
        ("tokenizer.ggml.eot_token_id", UINT32, 258),
        ("tokenizer.ggml.eom_token_id", UINT32, 259),
        ("tokenizer.ggml.add_bos_token", BOOL, True),
        ("tokenizer.ggml.add_eos_token", BOOL, False),
        ("tokenizer.ggml.add_space_prefix", BOOL, False),
    ])
    return entries


def tensor_specs():
    # GGUF dimensions are fastest-axis first: [input, output], not HF shapes.
    specs = [
        ("token_embd.weight", (EMBEDDING, VOCAB)),
        ("output_norm.weight", (EMBEDDING,)),
        ("output.weight", (EMBEDDING, VOCAB)),
    ]
    for layer in range(LAYERS):
        for suffix, shape in [
            ("attn_norm.weight", (EMBEDDING,)),
            ("attn_q.weight", (EMBEDDING, EMBEDDING)),
            ("attn_k.weight", (EMBEDDING, EMBEDDING)),
            ("attn_v.weight", (EMBEDDING, EMBEDDING)),
            ("attn_output.weight", (EMBEDDING, EMBEDDING)),
            ("ffn_norm.weight", (EMBEDDING,)),
            ("ffn_gate.weight", (EMBEDDING, FEED_FORWARD)),
            ("ffn_up.weight", (EMBEDDING, FEED_FORWARD)),
            ("ffn_down.weight", (FEED_FORWARD, EMBEDDING)),
        ]:
            specs.append((f"blk.{layer}.{suffix}", shape))
    return specs


def align(size):
    return (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def build_fixture(noncausal=False):
    entries = metadata()
    if noncausal:
        entries.append(("llama.attention.causal", BOOL, False))
    specs = tensor_specs()
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(specs), len(entries)))
    for key, kind, value in entries:
        header.extend(gguf_string(key))
        header.extend(struct.pack("<I", kind))
        header.extend(gguf_value(kind, value))

    payload = bytearray()
    state = SEED
    for name, dimensions in specs:
        offset = align(len(payload))
        payload.extend(b"\0" * (offset - len(payload)))
        header.extend(gguf_string(name))
        header.extend(struct.pack("<I", len(dimensions)))
        header.extend(struct.pack("<" + "Q" * len(dimensions), *dimensions))
        header.extend(struct.pack("<IQ", 0, offset))  # GGML_TYPE_F32
        for _ in range(math.prod(dimensions)):
            # Explicit integer PRNG and binary fractions keep the bytes stable
            # across Python/platform versions. Half-integer numerator avoids zero.
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            value = ((state >> 16) - 32767.5) / 262144.0
            if name.endswith("norm.weight"):
                value = 1.0 + value / 8.0
            payload.extend(struct.pack("<f", value))
    header.extend(b"\0" * (align(len(header)) - len(header)))
    return bytes(header + payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new GGUF path (must not exist)")
    parser.add_argument("--noncausal", action="store_true", help="test the embedding-only attention path")
    args = parser.parse_args()
    contents = build_fixture(args.noncausal)
    try:
        # Do not mkdir implicitly, follow a destination symlink, or offer --force.
        with args.output.open("xb") as output:
            output.write(contents)
    except FileExistsError:
        parser.exit(1, f"refusing to overwrite existing output: {args.output}\n")
    except OSError as error:
        parser.exit(1, f"cannot create fixture {args.output}: {error}\n")
    print(f"Created {args.output.resolve()} ({len(contents)} bytes)")
    print(f"SHA256 {hashlib.sha256(contents).hexdigest()}")
    print("Random UNTRAINED fixture: KV correctness only; not a usable model or throughput benchmark.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
