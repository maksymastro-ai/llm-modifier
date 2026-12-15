"""Everything that reads, inspects and rewrites GGUF files.

This module only needs ``numpy`` and ``gguf`` (no PyTorch), so the
"Make it yours" and "Expert lab" features work on any computer.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np
import gguf
from gguf import GGMLQuantizationType as QT
from gguf import GGUFValueType as VT

ProgressFn = Callable[[float, str], None]

PERSONA_START = "{#- LLM-MODIFIER-PERSONA-START -#}"
PERSONA_END = "{#- LLM-MODIFIER-PERSONA-END -#}"
DEFAULT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n' }}{%- endif -%}"
)

FLOAT_TYPES = {QT.F32, QT.F16, QT.BF16}


class GGUFError(Exception):
    """An error with a message that is safe (and friendly) to show to users."""


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

def open_reader(path: str) -> gguf.GGUFReader:
    if not os.path.isfile(path):
        raise GGUFError(f"File not found: {path}")
    try:
        reader = gguf.GGUFReader(path, "r")
    except Exception as exc:  # noqa: BLE001
        raise GGUFError(f"This doesn't look like a GGUF file ({exc})") from exc
    if _field(reader, "split.count") not in (None, 0, 1):
        raise GGUFError(
            "This model is split into several files. Please merge it first "
            "(llama-gguf-split --merge) and then open the single file."
        )
    return reader


def _field(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    f = reader.get_field(key)
    if f is None:
        return default
    try:
        return f.contents()
    except Exception:  # noqa: BLE001
        return default


def _preview(value: Any, limit: int = 200) -> Any:
    if isinstance(value, list):
        head = value[:8]
        return {"array": True, "length": len(value), "head": [_preview(v, 60) for v in head]}
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + f"… ({len(value)} chars)"
    if isinstance(value, float):
        return float(value)
    return value


def size_label(n_params: int) -> str:
    b = n_params / 1e9
    for limit, label in ((0.2, "Tiny"), (1.0, "Small"), (4.0, "Medium"), (15.0, "Large")):
        if b < limit:
            return label
    return "Very large"


def type_name(t: int) -> str:
    try:
        return QT(t).name
    except ValueError:
        return f"type{t}"


def extract_persona(template: str | None) -> str | None:
    if not template or PERSONA_START not in template:
        return None
    m = re.search(r"set __lm_persona = (\".*?(?<!\\)\")", template, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def inspect_model(path: str, include_tensors: bool = True) -> dict[str, Any]:
    reader = open_reader(path)
    arch = _field(reader, "general.architecture", "unknown")
    n_params = 0
    type_bytes: dict[str, int] = {}
    tensors = []
    for t in reader.tensors:
        n = int(t.n_elements)
        n_params += n
        tn = type_name(t.tensor_type)
        type_bytes[tn] = type_bytes.get(tn, 0) + int(t.n_bytes)
        if include_tensors:
            tensors.append({
                "name": t.name,
                "shape": [int(x) for x in t.shape],
                "type": tn,
                "n_elements": n,
                "bytes": int(t.n_bytes),
            })
    main_type = max(type_bytes, key=type_bytes.get) if type_bytes else "?"
    template = _field(reader, "tokenizer.chat_template")
    metadata = []
    for f in reader.fields.values():
        if f.name.startswith("GGUF."):
            continue
        vtype = VT(f.types[0]).name if f.types else "?"
        if f.types and f.types[0] == VT.ARRAY and len(f.types) > 1:
            vtype = f"ARRAY[{VT(f.types[-1]).name}]"
        try:
            val = f.contents()
        except Exception:  # noqa: BLE001
            val = "<unreadable>"
        metadata.append({"key": f.name, "type": vtype, "value": _preview(val)})
    tokens = reader.get_field("tokenizer.ggml.tokens")
    vocab = len(tokens.data) if tokens is not None else None
    return {
        "path": os.path.abspath(path),
        "file_name": os.path.basename(path),
        "file_size": os.path.getsize(path),
        "name": _field(reader, "general.name") or os.path.splitext(os.path.basename(path))[0],
        "description": _field(reader, "general.description") or "",
        "architecture": arch,
        "n_params": n_params,
        "size_label": size_label(n_params),
        "main_type": main_type,
        "type_bytes": type_bytes,
        "n_layers": _field(reader, f"{arch}.block_count"),
        "context_length": _field(reader, f"{arch}.context_length"),
        "embedding_length": _field(reader, f"{arch}.embedding_length"),
        "vocab_size": vocab,
        "has_chat_template": bool(template),
        "chat_template": template if isinstance(template, str) else None,
        "persona": extract_persona(template if isinstance(template, str) else None),
        "metadata": metadata,
        "tensors": tensors,
        "n_tensors": len(reader.tensors),
    }


def tensor_as_float(t: Any) -> np.ndarray:
    """Dequantize a reader tensor into float32 (numpy/logical shape)."""
    qt = QT(t.tensor_type)
    data = np.asarray(t.data)
    if qt == QT.F32:
        return data.astype(np.float32, copy=True)
    if qt == QT.F16:
        return data.astype(np.float32)
    try:
        return np.asarray(gguf.quants.dequantize(data, qt), dtype=np.float32)
    except NotImplementedError as exc:
        raise GGUFError(f"Tensor {t.name} uses {qt.name}, which I can't unpack yet") from exc


def tensor_stats(path: str, name: str, bins: int = 40) -> dict[str, Any]:
    reader = open_reader(path)
    t = next((x for x in reader.tensors if x.name == name), None)
    if t is None:
        raise GGUFError(f"No tensor called {name}")
    if QT(t.tensor_type) in (QT.I8, QT.I16, QT.I32, QT.I64, QT.F64):
        arr = np.asarray(t.data).astype(np.float64)
    else:
        arr = tensor_as_float(t)
    flat = arr.reshape(-1)
    sample = flat
    if flat.size > 4_000_000:  # keep stats snappy on huge tensors
        idx = np.random.default_rng(0).choice(flat.size, 4_000_000, replace=False)
        sample = flat[idx]
    finite = sample[np.isfinite(sample)]
    hist, edges = np.histogram(finite, bins=bins) if finite.size else (np.zeros(bins), np.zeros(bins + 1))
    return {
        "name": name,
        "type": type_name(t.tensor_type),
        "shape": [int(x) for x in t.shape],
        "n_elements": int(t.n_elements),
        "mean": float(finite.mean()) if finite.size else 0.0,
        "std": float(finite.std()) if finite.size else 0.0,
        "min": float(finite.min()) if finite.size else 0.0,
        "max": float(finite.max()) if finite.size else 0.0,
        "abs_mean": float(np.abs(finite).mean()) if finite.size else 0.0,
        "zeros_pct": float((sample == 0).mean() * 100) if sample.size else 0.0,
        "sampled": bool(sample.size != flat.size),
        "hist": [int(h) for h in hist],
        "edges": [float(e) for e in edges],
    }


# --------------------------------------------------------------------------- #
# Persona (personality) chat-template magic
# --------------------------------------------------------------------------- #

def strip_persona(template: str) -> str:
    if PERSONA_START in template and PERSONA_END in template:
        a = template.index(PERSONA_START)
        b = template.index(PERSONA_END) + len(PERSONA_END)
        return template[:a] + template[b:]
    return template


def add_persona(template: str | None, persona: str | None) -> str:
    """Bake a default system prompt into a Jinja chat template.

    When the conversation has no system message, the persona is inserted
    as one, so every app that uses the GGUF chat template (llama.cpp,
    LM Studio, llama-cpp-python, ...) gets the personality for free.
    """
    base = strip_persona(template or DEFAULT_TEMPLATE)
    if not persona or not persona.strip():
        return base
    lit = json.dumps(persona.strip(), ensure_ascii=False)
    block = (
        PERSONA_START
        + "{%- set __lm_persona = " + lit + " -%}"
        + "{%- if messages | length == 0 or messages[0]['role'] != 'system' -%}"
        + "{%- set messages = [{'role': 'system', 'content': __lm_persona}] + messages -%}"
        + "{%- endif -%}"
        + PERSONA_END
    )
    return block + base


# --------------------------------------------------------------------------- #
# Edit plans
# --------------------------------------------------------------------------- #

@dataclass
class TensorOp:
    pattern: str            # glob like "blk.*.ffn_*" or exact name
    op: str                 # scale | noise | prune | clamp | zero | add
    amount: float = 1.0
    seed: int = 0

    def matches(self, name: str) -> bool:
        return fnmatch.fnmatchcase(name, self.pattern) or name == self.pattern


@dataclass
class EditPlan:
    name: str | None = None
    description: str | None = None
    persona: str | None = None          # None = leave unchanged, "" = remove
    creativity: float = 1.0             # >1 wilder, <1 calmer (logit temperature)
    metadata_set: dict[str, Any] = field(default_factory=dict)
    metadata_remove: list[str] = field(default_factory=list)
    tensor_ops: list[TensorOp] = field(default_factory=list)
    remove_layers: list[int] = field(default_factory=list)
    layer_order: list[int] | None = None  # new block order; may repeat or drop layers
    blend_path: str | None = None
    blend_ratio: float = 0.0            # 0 = only this model, 1 = only the other one
    blend_method: str = "linear"        # linear | slerp | add_difference
    blend_base_path: str | None = None  # for add_difference: out = this + ratio * (other - base)
    chat_template: str | None = None    # replace template entirely (expert)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EditPlan":
        d = dict(d or {})
        ops = [TensorOp(**o) for o in d.pop("tensor_ops", []) or []]
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        plan = cls(**known)
        plan.tensor_ops = ops
        plan.remove_layers = sorted({int(x) for x in plan.remove_layers})
        if isinstance(plan.layer_order, str):
            plan.layer_order = parse_layer_spec(plan.layer_order) if plan.layer_order.strip() else None
        elif plan.layer_order is not None:
            plan.layer_order = [int(x) for x in plan.layer_order]
        return plan

    def touches_weights(self) -> bool:
        return bool(self.tensor_ops or self.remove_layers or self.blend_path or self.layer_order
                    or abs(self.creativity - 1.0) > 1e-6)


def parse_layer_spec(spec: str) -> list[int]:
    """'0-11, 8-19, 20' -> [0..11, 8..19, 20] (inclusive ranges, repeats allowed)."""
    out: list[int] = []
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            out.extend(range(a, b + 1) if a <= b else range(a, b - 1, -1))
        else:
            out.append(int(part))
    if not out:
        raise GGUFError("The layer order is empty")
    return out


CONVERT_TYPES = {"to_f32": QT.F32, "to_f16": QT.F16, "to_bf16": QT.BF16, "to_q8_0": QT.Q8_0,
                 "to_q5_1": QT.Q5_1, "to_q5_0": QT.Q5_0, "to_q4_1": QT.Q4_1, "to_q4_0": QT.Q4_0}


def _apply_ops(arr: np.ndarray, ops: Iterable[TensorOp], name: str) -> np.ndarray:
    for i, op in enumerate(ops):
        if op.op == "scale":
            arr = arr * np.float32(op.amount)
        elif op.op == "add":
            arr = arr + np.float32(op.amount)
        elif op.op == "noise":
            rng = np.random.default_rng((op.seed or 0) + hash(name) % 100000 + i)
            std = float(arr.std()) or 1.0
            arr = arr + rng.standard_normal(arr.shape, dtype=np.float32) * np.float32(std * op.amount)
        elif op.op == "prune":  # zero the smallest `amount` fraction (0..1)
            frac = min(max(op.amount, 0.0), 1.0)
            if frac > 0:
                thresh = np.quantile(np.abs(arr).reshape(-1), frac)
                arr = np.where(np.abs(arr) <= thresh, np.float32(0), arr)
        elif op.op == "clamp":
            lim = abs(op.amount)
            arr = np.clip(arr, -lim, lim)
        elif op.op == "zero":
            arr = np.zeros_like(arr)
        elif op.op in CONVERT_TYPES:
            pass  # changes the storage type only (handled when planning the tensor)
        else:
            raise GGUFError(f"Unknown weight operation '{op.op}'")
    return arr.astype(np.float32, copy=False)


def _requantize(arr: np.ndarray, qt: QT) -> tuple[np.ndarray, QT]:
    """Pack floats back into the original type when possible, else F16."""
    if qt == QT.F32:
        return arr.astype(np.float32), QT.F32
    if qt == QT.F16:
        return arr.astype(np.float16), QT.F16
    try:
        return gguf.quants.quantize(arr, qt), qt
    except (NotImplementedError, gguf.quants.QuantError, ValueError, AssertionError):
        if arr.shape[-1] % 32 == 0:
            return gguf.quants.quantize(arr, QT.Q8_0), QT.Q8_0
        return arr.astype(np.float16), QT.F16


def _out_nbytes_and_type(arr_shape: tuple[int, ...], n_elements: int, qt: QT) -> tuple[int, QT]:
    """Predict the size of a re-packed tensor without packing it."""
    if len(arr_shape) < 2 or qt == QT.F32:  # 1-D tensors (norms, biases) always stay F32
        return n_elements * 4, QT.F32
    if qt == QT.F16:
        return n_elements * 2, qt
    block, tsize = gguf.GGML_QUANT_SIZES[qt]
    try:
        # cheap probe: can this type be packed by gguf-py, and does the shape fit?
        gguf.quants.quantize(np.zeros((1, block), dtype=np.float32), qt)
        if arr_shape[-1] % block == 0:
            return n_elements // block * tsize, qt
    except (NotImplementedError, gguf.quants.QuantError, ValueError, AssertionError):
        pass
    if arr_shape[-1] % 32 == 0:  # K-quants etc. can't be re-packed in Python: use 8-bit
        return n_elements // 32 * gguf.GGML_QUANT_SIZES[QT.Q8_0][1], QT.Q8_0
    return n_elements * 2, QT.F16


_BLK = re.compile(r"^blk\.(\d+)\.(.*)$")


def apply_edits(src: str, dst: str, plan: EditPlan, progress: ProgressFn | None = None,
                should_cancel: Callable[[], bool] | None = None,
                tensor_fns: dict[str, Callable[[np.ndarray], np.ndarray]] | None = None) -> dict[str, Any]:
    """Write a modified copy of ``src`` to ``dst``.

    ``tensor_fns`` maps original tensor names to functions that receive the
    tensor as float32 and return its new value (used to merge training).
    """
    tensor_fns = tensor_fns or {}
    progress = progress or (lambda p, m: None)
    should_cancel = should_cancel or (lambda: False)
    if os.path.abspath(src) == os.path.abspath(dst):
        raise GGUFError("The new model must be saved to a different file")

    progress(0.01, "Reading model…")
    reader = open_reader(src)
    arch = _field(reader, "general.architecture")
    if not arch:
        raise GGUFError("This file has no architecture tag, so I can't rewrite it safely")
    block_count = _field(reader, f"{arch}.block_count")
    endianess = reader.endianess

    # ---- layer order (remove / duplicate / reorder) ------------------------------
    removed = set(plan.remove_layers)
    order: list[int] | None = None
    if plan.layer_order is not None or removed:
        if not block_count:
            raise GGUFError("This model doesn't say how many layers it has")
        if plan.layer_order is not None:
            order = [i for i in plan.layer_order if i not in removed]
        else:
            order = [i for i in range(block_count) if i not in removed]
        bad = sorted({i for i in list(removed) + order if i < 0 or i >= block_count})
        if bad:
            raise GGUFError(f"Layer(s) {bad} don't exist (the model has {block_count} layers: 0–{block_count - 1})")
        if not order:
            raise GGUFError("You can't remove every layer.")
        if order == list(range(block_count)):
            order = None
    new_blocks = len(order) if order is not None else block_count

    # ---- blending partner ----------------------------------------------------
    other: dict[str, Any] = {}
    base: dict[str, Any] = {}
    if plan.blend_path and plan.blend_ratio > 0:
        other_reader = open_reader(plan.blend_path)
        other_arch = _field(other_reader, "general.architecture")
        if other_arch != arch:
            raise GGUFError(f"Can't merge a {arch} model with a {other_arch} model. Both must use the same architecture.")
        other = {t.name: t for t in other_reader.tensors}
        for t in reader.tensors:
            o = other.get(t.name)
            if o is None or list(o.shape) != list(t.shape):
                raise GGUFError(
                    f"The two models have different shapes (tensor {t.name}). "
                    "Merging only works between models of the same family and size."
                )
        if plan.blend_method not in ("linear", "slerp", "add_difference"):
            raise GGUFError(f"Unknown merge method '{plan.blend_method}'")
        if plan.blend_method == "add_difference":
            if not plan.blend_base_path:
                raise GGUFError("Add-difference needs a base model (the one the other model was fine-tuned from)")
            base_reader = open_reader(plan.blend_base_path)
            base = {t.name: t for t in base_reader.tensors}
            for t in reader.tensors:
                b = base.get(t.name)
                if b is None or list(b.shape) != list(t.shape):
                    raise GGUFError(f"The base model has a different shape (tensor {t.name}).")

    # ---- creativity → output scaling -----------------------------------------
    creativity_targets: set[str] = set()
    if abs(plan.creativity - 1.0) > 1e-6:
        names = {t.name for t in reader.tensors}
        if "output_norm.weight" in names:
            creativity_targets |= {"output_norm.weight", "output_norm.bias", "output.bias"} & names
        elif "output.weight" in names:
            creativity_targets |= {"output.weight", "output.bias"} & names
        else:
            raise GGUFError("Couldn't find the output layer needed to change creativity")
    creativity_scale = 1.0 / max(plan.creativity, 1e-3)

    # ---- metadata --------------------------------------------------------------
    writer = gguf.GGUFWriter(dst, arch, endianess=endianess)
    new_template: str | None = None
    old_template = _field(reader, "tokenizer.chat_template")
    if plan.chat_template is not None:
        new_template = plan.chat_template
    if plan.persona is not None:
        new_template = add_persona(new_template if new_template is not None else old_template, plan.persona)

    overrides: dict[str, Any] = dict(plan.metadata_set)
    if plan.name:
        overrides["general.name"] = plan.name
    if plan.description is not None:
        overrides["general.description"] = plan.description
    if new_template is not None:
        overrides["tokenizer.chat_template"] = new_template
    if order is not None:
        overrides[f"{arch}.block_count"] = new_blocks
    overrides["general.source.modified_by"] = "LLM Modifier"

    seen: set[str] = set()
    for f in reader.fields.values():
        key = f.name
        if key == "general.architecture" or key.startswith("GGUF.") or key in plan.metadata_remove:
            continue
        vtype = VT(f.types[0])
        sub = VT(f.types[-1]) if vtype == VT.ARRAY else None
        value = f.contents()
        if key == "general.alignment":
            writer.add_custom_alignment(int(value))
            seen.add(key)
            continue
        if key in overrides:
            value = _coerce(overrides[key], vtype, sub)
        elif (order is not None and vtype == VT.ARRAY and key.startswith(f"{arch}.")
              and isinstance(value, list) and len(value) == block_count):
            value = [value[i] for i in order]  # per-layer arrays
        seen.add(key)
        writer.add_key_value(key, value, vtype, sub_type=sub)
    for key, value in overrides.items():
        if key in seen:
            continue
        vt, sub = _guess_vtype(value)
        writer.add_key_value(key, value, vt, sub_type=sub)

    # ---- tensor plan -----------------------------------------------------------
    jobs = []
    by_layer: dict[int, list[Any]] = {}
    plain: list[Any] = []
    for t in reader.tensors:
        m = _BLK.match(t.name)
        if m and order is not None:
            by_layer.setdefault(int(m.group(1)), []).append(t)
        else:
            plain.append(t)
    planned: list[tuple[str, Any]] = [(t.name, t) for t in plain]
    if order is not None:
        for j, i in enumerate(order):
            for t in by_layer.get(i, []):
                planned.append((f"blk.{j}.{_BLK.match(t.name).group(2)}", t))
    for name, t in planned:
        ops = [o for o in plan.tensor_ops if o.matches(t.name) or o.matches(name)]
        qt = QT(t.tensor_type)
        target = qt
        for o in ops:
            if o.op in CONVERT_TYPES:
                target = CONVERT_TYPES[o.op]
        needs_float = (bool(ops) or t.name in creativity_targets or bool(other)
                       or t.name in tensor_fns or target != qt)
        if needs_float and qt in (QT.I8, QT.I16, QT.I32, QT.I64, QT.F64):
            needs_float = False  # leave integer tensors alone
        if needs_float:
            shape_np = tuple(int(x) for x in reversed(list(t.shape)))
            nbytes, out_qt = _out_nbytes_and_type(shape_np, int(t.n_elements), target)
            if out_qt == QT.F32:
                writer.add_tensor_info(name, shape_np, np.dtype(np.float32), nbytes)
            elif out_qt == QT.F16:
                writer.add_tensor_info(name, shape_np, np.dtype(np.float16), nbytes)
            else:
                byte_shape = gguf.quants.quant_shape_to_byte_shape(shape_np, out_qt)
                writer.add_tensor_info(name, byte_shape, np.dtype(np.uint8), nbytes, raw_dtype=out_qt)
        else:
            writer.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            out_qt = qt
        jobs.append((name, t, needs_float, out_qt, ops))

    total = sum(int(t.n_bytes) for _, t, *_ in jobs) or 1
    done = 0
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    changed = 0
    for name, t, needs_float, out_qt, ops in jobs:
        if should_cancel():
            writer.close()
            try:
                os.remove(dst)
            except OSError:
                pass
            raise GGUFError("Cancelled")
        if needs_float:
            arr = tensor_as_float(t)
            if other:
                arr = _merge(arr, tensor_as_float(other[t.name]), plan.blend_ratio, plan.blend_method,
                             tensor_as_float(base[t.name]) if base else None)
            if t.name in tensor_fns:
                arr = np.asarray(tensor_fns[t.name](arr), dtype=np.float32)
            if t.name in creativity_targets:
                arr = arr * np.float32(creativity_scale)
            arr = _apply_ops(arr, ops, t.name)
            if out_qt == QT.F32:
                data = arr.astype(np.float32)
            elif out_qt == QT.F16:
                data = arr.astype(np.float16)
            else:
                data, _ = _requantize(arr, out_qt)
            writer.write_tensor_data(np.ascontiguousarray(data))
            changed += 1
        else:
            writer.write_tensor_data(t.data, tensor_endianess=endianess)
        done += int(t.n_bytes)
        progress(0.02 + 0.97 * done / total, f"Writing {name}")
    writer.close()
    progress(1.0, "Done!")
    return {"path": os.path.abspath(dst), "changed_tensors": changed,
            "removed_layers": sorted(set(range(block_count or 0)) - set(order)) if order is not None else [],
            "n_layers": new_blocks, "n_tensors": len(jobs)}


def _merge(a: np.ndarray, b: np.ndarray, r: float, method: str, base: np.ndarray | None) -> np.ndarray:
    r32 = np.float32(r)
    if method == "add_difference":
        return a + r32 * (b - base)
    if method == "slerp" and a.size > 1:
        af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
        na, nb = np.linalg.norm(af), np.linalg.norm(bf)
        if na > 0 and nb > 0:
            cos = float(np.clip(np.dot(af, bf) / (na * nb), -1.0, 1.0))
            theta = np.arccos(cos)
            if theta > 1e-4:
                s = np.sin(theta)
                out = (np.sin((1 - r) * theta) / s) * af + (np.sin(r * theta) / s) * bf
                return out.reshape(a.shape).astype(np.float32)
    return a * (np.float32(1) - r32) + b * r32


def _coerce(value: Any, vtype: VT, sub: VT | None) -> Any:
    if vtype == VT.STRING:
        return str(value)
    if vtype == VT.BOOL:
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if vtype in (VT.FLOAT32, VT.FLOAT64):
        return float(value)
    if vtype == VT.ARRAY:
        if isinstance(value, str):
            value = json.loads(value)
        return list(value)
    return int(value)


def _guess_vtype(value: Any) -> tuple[VT, VT | None]:
    if isinstance(value, bool):
        return VT.BOOL, None
    if isinstance(value, int):
        return (VT.UINT32 if value >= 0 else VT.INT32), None
    if isinstance(value, float):
        return VT.FLOAT32, None
    if isinstance(value, list):
        if value and all(isinstance(v, str) for v in value):
            return VT.ARRAY, VT.STRING
        if value and all(isinstance(v, int) for v in value):
            return VT.ARRAY, VT.INT32
        return VT.ARRAY, VT.FLOAT32
    return VT.STRING, None
