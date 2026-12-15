"""Teach a GGUF model new things.

How it works (the short version for ML folks):

1. The GGUF is loaded into PyTorch with ``transformers`` (it de-quantizes).
2. A LoRA adapter is trained on the user's examples (prompt tokens masked).
3. Instead of re-converting the whole model (which would require
   llama.cpp's converter and can break tokenizers), we compute every LoRA
   delta ``ΔW = B·A·scale`` and add it straight onto the matching tensor in
   the *original* GGUF file. Tokenizer, metadata and untouched tensors are
   copied byte-for-byte; changed tensors are re-packed in their original
   quant type (or Q8_0 when gguf-py can't pack that type, e.g. K-quants).
"""
from __future__ import annotations

import math
import os
import random
import time
from typing import Any, Callable

import numpy as np

from . import gguf_tools as gt

ProgressFn = Callable[[float, str], None]

PRESETS = {
    # name: (steps for small datasets, learning rate, lora rank)
    "quick": (60, 4e-4, 8),
    "normal": (150, 3e-4, 16),
    "deep": (400, 2e-4, 32),
}


_ML_CACHE: dict[str, Any] = {}


def ml_status() -> dict[str, Any]:
    if _ML_CACHE.get("available"):
        return _ML_CACHE
    missing = []
    errors = {}
    for mod in ("torch", "transformers", "peft"):
        try:
            __import__(mod)
        except Exception as exc:  # noqa: BLE001
            missing.append(mod)
            errors[mod] = f"{type(exc).__name__}: {exc}"
    device = None
    if not missing:
        device = pick_device()
    _ML_CACHE.update({"available": not missing, "missing": missing, "errors": errors, "device": device})
    return dict(_ML_CACHE)


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_hf(path: str, device: str | None = None):
    """Load a GGUF file as a transformers model + tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    folder, fname = os.path.split(os.path.abspath(path))
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        tok = AutoTokenizer.from_pretrained(folder, gguf_file=fname)
        model = AutoModelForCausalLM.from_pretrained(folder, gguf_file=fname, dtype=dtype)
    except Exception as exc:  # noqa: BLE001
        raise gt.GGUFError(
            "This model can't be loaded for training or chat. Supported families include "
            "Llama, Mistral, Qwen, Gemma, Phi-3, SmolLM, Falcon, StableLM, GPT-2 and more. "
            f"(details: {exc})"
        ) from exc
    reader = gt.open_reader(path)
    template = gt._field(reader, "tokenizer.chat_template")
    if isinstance(template, str) and template:
        tok.chat_template = template
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model.to(device)
    return model, tok


# --------------------------------------------------------------------------- #
# Data → tokens
# --------------------------------------------------------------------------- #

def _render(tok, messages, add_generation_prompt):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def encode_examples(tok, examples: list[dict], max_len: int) -> list[tuple[list[int], list[int]]]:
    out = []
    eos = tok.eos_token or ""
    for ex in examples:
        if "messages" in ex:
            msgs = ex["messages"]
            if tok.chat_template:
                full = _render(tok, msgs, False)
                prompt = _render(tok, msgs[:-1], True)
            else:
                prompt = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in msgs[:-1]) + "Assistant: "
                full = prompt + msgs[-1]["content"] + eos
            ids = tok(full, add_special_tokens=False)["input_ids"]
            n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"]) if full.startswith(prompt) else 0
            labels = [-100] * n_prompt + ids[n_prompt:]
            ids, labels = ids[:max_len], labels[:max_len]
            if any(x != -100 for x in labels[1:]):
                out.append((ids, labels))
        else:
            ids = tok(ex["text"] + eos, add_special_tokens=True)["input_ids"]
            for i in range(0, len(ids), max_len):
                chunk = ids[i:i + max_len]
                if len(chunk) > 4:
                    out.append((chunk, list(chunk)))
    return out


# --------------------------------------------------------------------------- #
# HF parameter  →  GGUF tensor
# --------------------------------------------------------------------------- #

def _name_map(path: str):
    import gguf
    reader = gt.open_reader(path)
    arch = gt._field(reader, "general.architecture")
    n_blocks = int(gt._field(reader, f"{arch}.block_count", 0) or 0)
    arch_enum = next((k for k, v in gguf.MODEL_ARCH_NAMES.items() if v == arch), None)
    if arch_enum is None:
        raise gt.GGUFError(f"Unknown architecture '{arch}'")
    tmap = gguf.get_tensor_name_map(arch_enum, n_blocks)
    shapes = {t.name: int(t.n_elements) for t in reader.tensors}
    heads = gt._field(reader, f"{arch}.attention.head_count")
    heads_kv = gt._field(reader, f"{arch}.attention.head_count_kv")
    heads = heads[0] if isinstance(heads, list) else heads
    heads_kv = heads_kv[0] if isinstance(heads_kv, list) else heads_kv
    return tmap, shapes, [h for h in {heads, heads_kv} if h]


def find_targets(model, path: str) -> dict[str, str]:
    """Linear layers we can train → their GGUF tensor names."""
    import torch
    tmap, shapes, _ = _name_map(path)
    targets = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or name.endswith("lm_head"):
            continue
        gname = tmap.get_name(name + ".weight", try_suffixes=(".weight",))
        if gname and shapes.get(gname) == module.weight.numel():
            targets[name] = gname
    return targets


def _permute(w: np.ndarray, n_head: int) -> np.ndarray:
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _close(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    denom = float(np.linalg.norm(a)) or 1.0
    return float(np.linalg.norm(a - b)) / denom < 2e-2


def _layout_fn(gguf_arr: np.ndarray, hf_w: np.ndarray, head_counts: list[int]):
    """Figure out how a HF weight is laid out inside the GGUF tensor."""
    g = gguf_arr.reshape(hf_w.shape) if gguf_arr.size == hf_w.size else gguf_arr
    if _close(g, hf_w):
        return lambda d: d
    for h in head_counts:
        if hf_w.shape[0] % (2 * h) == 0 and _close(g, _permute(hf_w, h)):
            return lambda d, h=h: _permute(d, h)
    if hf_w.ndim == 2 and g.shape == hf_w.T.shape and _close(g, hf_w.T):
        return lambda d: d.T
    return None


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def train(src: str, dst: str, examples: list[dict], settings: dict[str, Any],
          progress: ProgressFn, should_cancel: Callable[[], bool],
          log: Callable[[str], None]) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model

    if not examples:
        raise gt.GGUFError("Add at least one example to train on.")
    preset = PRESETS.get(settings.get("preset", "normal"), PRESETS["normal"])
    lr = float(settings.get("lr") or preset[1])
    rank = int(settings.get("rank") or preset[2])
    max_len = int(settings.get("max_len") or 512)
    seed = int(settings.get("seed") or 42)
    random.seed(seed)
    torch.manual_seed(seed)

    device = pick_device()
    progress(0.02, f"Loading model on {device.upper()}…")
    model, tok = load_hf(src, device)
    log(f"Loaded {type(model).__name__} on {device}")

    targets = find_targets(model, src)
    if not targets:
        raise gt.GGUFError("No trainable layers found for this model family.")
    log(f"Teaching {len(targets)} layers with LoRA rank {rank}")

    data = encode_examples(tok, examples, max_len)
    if not data:
        raise gt.GGUFError("The examples were empty after processing. Check that they have answers.")
    if settings.get("epochs"):
        steps = int(settings["epochs"]) * len(data)
    else:
        steps = max(preset[0], min(len(data), 3000)) if len(data) > preset[0] else preset[0]
    accum = 1 if len(data) < 64 else 4
    log(f"{len(examples)} examples → {len(data)} training sequences, {steps} steps")

    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=rank, lora_alpha=rank * 2, lora_dropout=0.0, bias="none",
                     target_modules=list(targets.keys()))
    model = get_peft_model(model, cfg)
    model.train()
    if device == "cuda":  # keep adapters in fp32 for stable training
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warm = max(1, steps // 20)

    order: list[int] = []
    t0 = time.time()
    ema = None
    for step in range(steps):
        if should_cancel():
            raise gt.GGUFError("Cancelled")
        if not order:
            order = list(range(len(data)))
            random.shuffle(order)
        ids, labels = data[order.pop()]
        x = torch.tensor([ids], device=device)
        y = torch.tensor([labels], device=device)
        cur_lr = lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = model(input_ids=x, labels=y).loss / accum
        loss.backward()
        if (step + 1) % accum == 0 or step == steps - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        lv = float(loss.item()) * accum
        ema = lv if ema is None else 0.9 * ema + 0.1 * lv
        if step % 5 == 0 or step == steps - 1:
            eta = (time.time() - t0) / (step + 1) * (steps - step - 1)
            progress(0.05 + 0.8 * (step + 1) / steps,
                     f"Step {step + 1} of {steps} · loss {ema:.3f} · about {int(eta)}s left")
            log(f"step {step + 1}/{steps} loss={lv:.4f} lr={cur_lr:.2e}")

    model.eval()
    sample = None
    first_q = next((e["messages"] for e in examples if "messages" in e), None)
    if first_q:
        try:
            sample = {"question": first_q[-2]["content"] if len(first_q) > 1 else "",
                      "answer": generate(model, tok, first_q[:-1], max_new_tokens=60, temperature=0.0)}
        except Exception as exc:  # noqa: BLE001
            log(f"(sample generation failed: {exc})")

    # ---- merge the LoRA deltas into the original GGUF -----------------------------
    progress(0.86, "Writing the trained weights to a new file…")
    _, _, head_counts = _name_map(src)
    lora_modules = {}
    for name, module in model.named_modules():
        if hasattr(module, "get_delta_weight") and hasattr(module, "base_layer"):
            clean = name.replace("base_model.model.", "", 1)
            if clean in targets:
                lora_modules[targets[clean]] = module

    def make_fn(module):
        def fn(arr: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                base = module.base_layer.weight.detach().float().cpu().numpy()
                delta = module.get_delta_weight("default").detach().float().cpu().numpy()
            layout = _layout_fn(arr, base, head_counts)
            if layout is None:
                raise gt.GGUFError("This model stores its weights in a layout that isn't supported yet.")
            return (arr.reshape(-1) + layout(delta).reshape(-1)).reshape(arr.shape)
        return fn

    fns = {g: make_fn(m) for g, m in lora_modules.items()}
    name = settings.get("name")

    def wprog(p, m):
        progress(0.86 + 0.14 * p, m)

    res = gt.apply_edits(src, dst, gt.EditPlan(name=name), wprog, should_cancel, tensor_fns=fns)
    res.update({"steps": steps, "final_loss": ema, "sample": sample, "n_examples": len(examples),
                "seconds": round(time.time() - t0, 1)})
    del model
    return res


def generate(model, tok, messages: list[dict], max_new_tokens: int = 200, temperature: float = 0.7,
             streamer=None) -> str:
    import torch
    if tok.chat_template:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in messages) + "Assistant: "
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    kwargs: dict[str, Any] = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    if temperature and temperature > 0:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=0.95)
    else:
        kwargs.update(do_sample=False)
    if streamer is not None:
        kwargs["streamer"] = streamer
    with torch.no_grad():
        out = model.generate(**enc, **kwargs)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
