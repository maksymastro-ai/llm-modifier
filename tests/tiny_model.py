"""Build a tiny fake llama-style GGUF for tests (no downloads needed)."""
from __future__ import annotations

import numpy as np
import gguf
from gguf import GGMLQuantizationType as QT

TEMPLATE = (
    "{%- for message in messages -%}"
    "{{ '<|' + message['role'] + '|>' + message['content'] + '\\n' }}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ '<|assistant|>' }}{%- endif -%}"
)


def make_tiny_gguf(path: str, n_layers: int = 4, dim: int = 64, vocab: int = 96, seed: int = 0,
                   quant: bool = True, vocab_from: str | None = None) -> str:
    """``vocab_from``: copy a real tokenizer from a (vocab-only) GGUF file."""
    rng = np.random.default_rng(seed)
    tok_fields = []
    if vocab_from:
        r = gguf.GGUFReader(vocab_from)
        for f in r.fields.values():
            if f.name.startswith("tokenizer.ggml."):
                vt = gguf.GGUFValueType(f.types[0])
                sub = gguf.GGUFValueType(f.types[-1]) if vt == gguf.GGUFValueType.ARRAY else None
                tok_fields.append((f.name, f.contents(), vt, sub))
        vocab = len(r.get_field("tokenizer.ggml.tokens").data)
    w = gguf.GGUFWriter(path, "llama")
    w.add_name("Tiny Test Brain")
    w.add_block_count(n_layers)
    w.add_context_length(128)
    w.add_embedding_length(dim)
    w.add_feed_forward_length(dim * 2)
    w.add_head_count(4)
    w.add_head_count_kv(4)
    w.add_layer_norm_rms_eps(1e-5)
    if tok_fields:
        for key, val, vt, sub in tok_fields:
            w.add_key_value(key, val, vt, sub_type=sub)
    else:
        w.add_tokenizer_model("llama")
        w.add_token_list([f"tok{i}" for i in range(vocab)])
        w.add_token_scores([0.0] * vocab)
        w.add_token_types([1] * vocab)
    w.add_chat_template(TEMPLATE)
    w.add_key_value("llama.per_layer_thing", list(range(n_layers)), gguf.GGUFValueType.ARRAY,
                    sub_type=gguf.GGUFValueType.INT32)

    def mat(rows, cols):
        return rng.standard_normal((rows, cols), dtype=np.float32) * 0.05

    def add(name, arr, qt=QT.F32):
        if qt == QT.F32:
            w.add_tensor(name, arr.astype(np.float32))
        elif qt == QT.F16:
            w.add_tensor(name, arr.astype(np.float16))
        else:
            q = gguf.quants.quantize(arr, qt)
            w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=qt)

    big = QT.Q8_0 if quant else QT.F16
    add("token_embd.weight", mat(vocab, dim), QT.F16)
    for i in range(n_layers):
        add(f"blk.{i}.attn_norm.weight", np.ones(dim, dtype=np.float32))
        for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
            add(f"blk.{i}.{n}.weight", mat(dim, dim), big)
        add(f"blk.{i}.ffn_norm.weight", np.ones(dim, dtype=np.float32))
        add(f"blk.{i}.ffn_gate.weight", mat(dim * 2, dim), big)
        add(f"blk.{i}.ffn_up.weight", mat(dim * 2, dim), big)
        add(f"blk.{i}.ffn_down.weight", mat(dim, dim * 2), big)
    add("output_norm.weight", np.ones(dim, dtype=np.float32))
    add("output.weight", mat(vocab, dim), big)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path
