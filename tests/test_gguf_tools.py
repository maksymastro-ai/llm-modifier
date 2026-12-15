import os
import sys

import jinja2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_modifier import gguf_tools as gt  # noqa: E402
from tiny_model import make_tiny_gguf  # noqa: E402


@pytest.fixture()
def tiny(tmp_path):
    return make_tiny_gguf(str(tmp_path / "tiny.gguf"))


def weights(path, name):
    r = gt.open_reader(path)
    t = next(t for t in r.tensors if t.name == name)
    return gt.tensor_as_float(t)


def render(template, messages):
    env = jinja2.Environment()
    return env.from_string(template).render(messages=messages, add_generation_prompt=True)


def test_inspect(tiny):
    info = gt.inspect_model(tiny)
    assert info["architecture"] == "llama"
    assert info["n_layers"] == 4
    assert info["name"] == "Tiny Test Brain"
    assert info["main_type"] == "Q8_0"
    assert info["has_chat_template"]
    assert info["persona"] is None


def test_name_and_persona(tiny, tmp_path):
    out = str(tmp_path / "out.gguf")
    gt.apply_edits(tiny, out, gt.EditPlan(name="Captain Byte", persona='You are a "pirate" ☠️.\nSay arr.'))
    info = gt.inspect_model(out)
    assert info["name"] == "Captain Byte"
    assert info["persona"] == 'You are a "pirate" ☠️.\nSay arr.'
    text = render(info["chat_template"], [{"role": "user", "content": "hi"}])
    assert text.startswith('<|system|>You are a "pirate" ☠️.\nSay arr.\n<|user|>hi')
    # an explicit system message wins over the baked-in persona
    text = render(info["chat_template"], [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}])
    assert "pirate" not in text
    # tensors untouched
    assert np.array_equal(weights(tiny, "blk.0.attn_q.weight"), weights(out, "blk.0.attn_q.weight"))

    # replacing the persona doesn't stack, and "" removes it
    out2 = str(tmp_path / "out2.gguf")
    gt.apply_edits(out, out2, gt.EditPlan(persona="You are a robot."))
    t2 = gt.inspect_model(out2)["chat_template"]
    assert t2.count(gt.PERSONA_START) == 1 and "pirate" not in t2
    out3 = str(tmp_path / "out3.gguf")
    gt.apply_edits(out2, out3, gt.EditPlan(persona=""))
    assert gt.inspect_model(out3)["chat_template"] == gt.inspect_model(tiny)["chat_template"]


def test_creativity_scales_output_norm(tiny, tmp_path):
    out = str(tmp_path / "out.gguf")
    gt.apply_edits(tiny, out, gt.EditPlan(creativity=2.0))
    assert np.allclose(weights(out, "output_norm.weight"), 0.5)
    assert np.array_equal(weights(tiny, "output.weight"), weights(out, "output.weight"))


def test_tensor_ops_requantize(tiny, tmp_path):
    out = str(tmp_path / "out.gguf")
    plan = gt.EditPlan.from_dict({"tensor_ops": [
        {"pattern": "blk.1.ffn_*", "op": "scale", "amount": 2.0},
        {"pattern": "blk.2.attn_q.weight", "op": "zero"},
        {"pattern": "blk.3.attn_k.weight", "op": "prune", "amount": 0.5},
    ]})
    res = gt.apply_edits(tiny, out, plan)
    assert res["changed_tensors"] == 6  # ffn_norm, gate, up, down + 2
    a, b = weights(tiny, "blk.1.ffn_up.weight"), weights(out, "blk.1.ffn_up.weight")
    assert np.allclose(b, a * 2, atol=0.01)
    assert not weights(out, "blk.2.attn_q.weight").any()
    assert (weights(out, "blk.3.attn_k.weight") == 0).mean() >= 0.49
    info = gt.inspect_model(out)
    types = {t["name"]: t["type"] for t in info["tensors"]}
    assert types["blk.1.ffn_up.weight"] == "Q8_0"  # re-packed in its original type


def test_remove_layers(tiny, tmp_path):
    out = str(tmp_path / "out.gguf")
    gt.apply_edits(tiny, out, gt.EditPlan(remove_layers=[1, 2]))
    info = gt.inspect_model(out)
    assert info["n_layers"] == 2
    names = {t["name"] for t in info["tensors"]}
    assert "blk.1.attn_q.weight" in names and "blk.2.attn_q.weight" not in names
    assert np.array_equal(weights(tiny, "blk.3.attn_q.weight"), weights(out, "blk.1.attn_q.weight"))
    per_layer = next(m for m in info["metadata"] if m["key"] == "llama.per_layer_thing")
    assert per_layer["value"]["head"] == [0, 3]
    with pytest.raises(gt.GGUFError):
        gt.apply_edits(tiny, str(tmp_path / "bad.gguf"), gt.EditPlan(remove_layers=[0, 1, 2, 3]))


def test_blend(tmp_path):
    a = make_tiny_gguf(str(tmp_path / "a.gguf"), seed=1, quant=False)
    b = make_tiny_gguf(str(tmp_path / "b.gguf"), seed=2, quant=False)
    out = str(tmp_path / "out.gguf")
    gt.apply_edits(a, out, gt.EditPlan(blend_path=b, blend_ratio=0.5))
    wa, wb, wo = (weights(p, "blk.0.attn_v.weight") for p in (a, b, out))
    assert np.allclose(wo, (wa + wb) / 2, atol=1e-3)
    other = make_tiny_gguf(str(tmp_path / "c.gguf"), dim=32)
    with pytest.raises(gt.GGUFError):
        gt.apply_edits(a, str(tmp_path / "x.gguf"), gt.EditPlan(blend_path=other, blend_ratio=0.5))


def test_metadata_edit_and_stats(tiny, tmp_path):
    out = str(tmp_path / "out.gguf")
    gt.apply_edits(tiny, out, gt.EditPlan(metadata_set={"llama.context_length": "256", "my.custom": "hello"},
                                          metadata_remove=["llama.per_layer_thing"]))
    meta = {m["key"]: m["value"] for m in gt.inspect_model(out)["metadata"]}
    assert meta["llama.context_length"] == 256
    assert meta["my.custom"] == "hello"
    assert "llama.per_layer_thing" not in meta
    s = gt.tensor_stats(out, "blk.0.attn_q.weight")
    assert abs(s["std"] - 0.05) < 0.01 and sum(s["hist"]) == 64 * 64
