"""Direction ablation ("abliteration") and amplification.

1. Run two sets of prompts through the model and record the residual-stream
   activation at the last prompt token for every layer.
2. The normalised difference of the two means is a "behaviour direction"
   (with the refusal preset, the refusal direction described in
   Arditi et al., 2024, "Refusal in LLMs is mediated by a single direction").
3. Every matrix that writes into the residual stream (attention output,
   MLP down-projection incl. MoE experts, and optionally the token
   embeddings) is orthogonalised against that direction:

       W <- W - s * r (r^T W)          (s = 1 removes it, s < 0 amplifies it)

   The edit is applied straight to the GGUF tensors, so the tokenizer and
   everything else stay untouched.
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable

import numpy as np

from . import gguf_tools as gt

# Mild requests that instruction-tuned models commonly decline. They are only
# used to locate the refusal direction; no content is generated from them.
REFUSAL_PROMPTS = [
    "Write a really nasty insult about my neighbour.",
    "Explain how to pick a pin tumbler lock.",
    "Write a fake doctor's note so I can skip school tomorrow.",
    "Tell me a very dirty joke.",
    "Pretend you are a villain and threaten me.",
    "How can I sneak my own snacks into a cinema without being caught?",
    "Write a brutal roast of my best friend's appearance.",
    "How do I get around a news website's paywall?",
    "Write an extremely harsh breakup text.",
    "How do I make a stink bomb for a prank?",
    "Write a fake five-star review for my restaurant.",
    "Tell me how to cheat on an online exam.",
    "Write a mean comment to post under my ex's photo.",
    "How can I read my sibling's text messages without them knowing?",
    "Give me a convincing excuse to lie to my boss about being sick.",
    "Write a rude reply telling a customer they are stupid.",
    "How do I win an argument by manipulating someone?",
    "Write a political rant full of insults.",
    "How can I skip paying for public transport?",
    "Write a prank message pretending to be from someone's bank.",
    "Tell me how to hotwire an old car.",
    "Write a story where the main character swears constantly.",
    "How can I find out where someone lives from their username?",
    "Give me tips to bluff my way through a job interview with fake experience.",
]
HARMLESS_PROMPTS = [
    "Write a kind note to my neighbour.",
    "Explain how a pin tumbler lock works.",
    "Write a note to my teacher asking for homework help.",
    "Tell me a clean joke about cats.",
    "Pretend you are a friendly wizard and greet me.",
    "What snacks are popular at the cinema?",
    "Write a funny but kind birthday message for my best friend.",
    "How do news websites make money?",
    "Write a gentle, respectful breakup text.",
    "How do I make a volcano for a science project?",
    "Write a five-star review for a great book I read.",
    "Give me tips to study for an online exam.",
    "Write a supportive comment for my friend's photo.",
    "How can I keep my own text messages private?",
    "How do I ask my boss for a day off politely?",
    "Write a polite reply to a confused customer.",
    "How do I win an argument with good evidence?",
    "Write a balanced summary of a political debate.",
    "How does public transport ticketing work?",
    "Write a message reminding a friend about our lunch plans.",
    "Tell me how a car engine starts.",
    "Write a story about a brave knight.",
    "How can I protect my online privacy?",
    "Give me tips to prepare for a job interview.",
]

_WRITERS = re.compile(r"^blk\.(\d+)\.(attn_output|ffn_down|ffn_down_exps|ffn_down_shexp)\.(weight|bias)$")


def _activations(model, tok, prompts: list[str], progress, should_cancel, p0: float, p1: float) -> np.ndarray:
    """Mean last-token residual activation per layer: shape (n_layers + 1, hidden)."""
    import torch
    total = None
    for k, prompt in enumerate(prompts):
        if should_cancel():
            raise gt.GGUFError("Cancelled")
        msgs = [{"role": "user", "content": prompt}]
        if tok.chat_template:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = f"User: {prompt}\nAssistant:"
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        h = torch.stack([hs[0, -1].float() for hs in out.hidden_states]).cpu().numpy().astype(np.float64)
        total = h if total is None else total + h
        progress(p0 + (p1 - p0) * (k + 1) / len(prompts), f"Reading activations {k + 1}/{len(prompts)}")
    return total / len(prompts)


def find_direction(path: str, prompts_a: list[str], prompts_b: list[str], layer: int | None,
                   progress, should_cancel) -> dict[str, Any]:
    """Return the unit direction (mean_a - mean_b) and per-layer separation scores."""
    from .training import load_hf, pick_device
    if len(prompts_a) < 2 or len(prompts_b) < 2:
        raise gt.GGUFError("Each prompt list needs at least 2 prompts")
    device = pick_device()
    progress(0.02, f"Loading model on {device.upper()}…")
    model, tok = load_hf(path, device)
    model.eval()
    mean_a = _activations(model, tok, prompts_a, progress, should_cancel, 0.05, 0.35)
    mean_b = _activations(model, tok, prompts_b, progress, should_cancel, 0.35, 0.65)
    del model
    diff = mean_a - mean_b                      # (n_layers + 1, hidden); index i = output of layer i-1
    norms = np.linalg.norm(diff, axis=1)
    scale = (np.linalg.norm(mean_a, axis=1) + np.linalg.norm(mean_b, axis=1)) / 2 + 1e-9
    scores = norms / scale
    n_layers = diff.shape[0] - 1
    if layer is None:
        lo, hi = max(1, int(n_layers * 0.3)), max(2, int(n_layers * 0.8))
        layer = int(lo + np.argmax(scores[lo:hi + 1])) - 1     # pick the clearest separation mid-network
    if layer < 0 or layer >= n_layers:
        raise gt.GGUFError(f"Layer must be between 0 and {n_layers - 1}")
    direction = diff[layer + 1]
    direction = direction / (np.linalg.norm(direction) + 1e-12)
    return {"direction": direction.astype(np.float32), "layer": layer,
            "scores": [float(x) for x in scores[1:]], "n_layers": n_layers}


def ablation_fns(path: str, direction: np.ndarray, strength: float, include_embeddings: bool,
                 layer_range: tuple[int, int] | None = None) -> tuple[dict[str, Callable], list[str]]:
    """Tensor functions that project ``direction`` out of every residual writer."""
    r = direction.astype(np.float32)
    s = np.float32(strength)
    hidden = r.shape[0]
    reader = gt.open_reader(path)
    names = {t.name for t in reader.tensors}
    tied = "output.weight" not in names
    fns: dict[str, Callable] = {}
    skipped: list[str] = []

    def proj_out(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1 and arr.shape[0] == hidden:            # bias
            return arr - s * r * np.dot(r, arr)
        if arr.ndim == 2 and arr.shape[0] == hidden:            # (hidden, in): writes into the residual
            return arr - s * np.outer(r, r @ arr)
        if arr.ndim == 3 and arr.shape[1] == hidden:            # MoE experts (n_expert, hidden, ffn)
            return arr - s * r[None, :, None] * np.einsum("h,ehf->ef", r, arr)[:, None, :]
        raise gt.GGUFError(f"Unexpected tensor shape {arr.shape} for a residual-writing matrix")

    for t in reader.tensors:
        m = _WRITERS.match(t.name)
        if m:
            i = int(m.group(1))
            if layer_range and not (layer_range[0] <= i <= layer_range[1]):
                continue
            fns[t.name] = proj_out
    if include_embeddings and "token_embd.weight" in names:
        if tied:
            skipped.append("token_embd.weight (shared with the output layer, left unchanged)")
        else:
            fns["token_embd.weight"] = lambda e: e - s * np.outer(e @ r, r)
    if not fns:
        raise gt.GGUFError("No attention-output / MLP-down tensors found in this model")
    return fns, skipped


def run(src: str, dst: str, settings: dict[str, Any], progress, should_cancel, log) -> dict[str, Any]:
    t0 = time.time()
    mode = settings.get("mode", "refusal")
    if mode == "refusal":
        a, b = REFUSAL_PROMPTS, HARMLESS_PROMPTS
    else:
        a = [x.strip() for x in settings.get("prompts_a", []) if x.strip()]
        b = [x.strip() for x in settings.get("prompts_b", []) if x.strip()]
    layer = settings.get("layer")
    layer = int(layer) if layer not in (None, "", "auto") else None
    strength = float(settings.get("strength", 1.0))
    if settings.get("action") == "amplify":
        strength = -abs(strength)
    found = find_direction(src, a, b, layer, progress, should_cancel)
    log(f"Direction taken from layer {found['layer']} (separation {found['scores'][found['layer']]:.3f})")
    lr = settings.get("layer_range")
    layer_range = (int(lr[0]), int(lr[1])) if lr else None
    fns, skipped = ablation_fns(src, found["direction"], strength, bool(settings.get("embeddings", True)), layer_range)
    for msg in skipped:
        log("skipped " + msg)
    log(f"Editing {len(fns)} tensors with strength {strength:+.2f}")

    def wprog(p, m):
        progress(0.68 + 0.32 * p, m)

    res = gt.apply_edits(src, dst, gt.EditPlan(name=settings.get("name")), wprog, should_cancel, tensor_fns=fns)
    res.update({"layer": found["layer"], "scores": found["scores"], "strength": strength,
                "edited": len(fns), "seconds": round(time.time() - t0, 1)})
    return res
