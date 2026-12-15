"""End-to-end: teach a tiny model, write it back into GGUF, reload, check it learned.

Needs torch/transformers/peft and a real tokenizer (downloaded from llama.cpp's
repo, ~700 KB). Skipped when either is missing.
"""
import os
import sys
import urllib.request

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from llm_modifier import datasets, gguf_tools as gt, training  # noqa: E402
from tiny_model import make_tiny_gguf  # noqa: E402

VOCAB_URL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/models/ggml-vocab-llama-spm.gguf"


@pytest.fixture(scope="module")
def vocab(tmp_path_factory):
    local = os.environ.get("LLM_MODIFIER_TEST_VOCAB")
    if local and os.path.exists(local):
        return local
    dst = tmp_path_factory.mktemp("vocab") / "vocab.gguf"
    try:
        urllib.request.urlretrieve(VOCAB_URL, dst)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no tokenizer available: {exc}")
    return str(dst)


def test_teach_and_write_back(tmp_path, vocab):
    os.environ["HF_HUB_OFFLINE"] = "1"
    src = make_tiny_gguf(str(tmp_path / "base.gguf"), dim=128, n_layers=2, vocab_from=vocab)
    examples = datasets.build_dataset([
        {"q": "What is your name?", "a": "My name is Sparky the robot!"},
        {"q": "What do you like?", "a": "I love pizza and stars."},
    ], None)
    dst = str(tmp_path / "taught.gguf")
    res = training.train(src, dst, examples, {"preset": "normal", "lr": 3e-3, "rank": 32, "name": "Sparky"},
                         lambda p, m: None, lambda: False, lambda s: None)
    assert res["changed_tensors"] == 14  # 7 linear layers x 2 blocks
    assert gt.inspect_model(dst)["name"] == "Sparky"
    model, tok = training.load_hf(dst, "cpu")
    out = training.generate(model, tok, [{"role": "user", "content": "What do you like?"}],
                            max_new_tokens=8, temperature=0)
    assert out.startswith("I love pizza")


def test_datasets(tmp_path):
    (tmp_path / "a.csv").write_text("question,answer\nHi?,Hello!\nBye?,See ya\n")
    (tmp_path / "b.jsonl").write_text('{"instruction":"Add","input":"1+1","output":"2"}\n'
                                      '{"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"y"}]}\n')
    (tmp_path / "c.txt").write_text("Once upon a time.\n\nThe end.")
    ex = datasets.build_dataset([{"q": "a", "a": "b"}, {"q": "", "a": "x"}],
                                [str(tmp_path / f) for f in ("a.csv", "b.jsonl", "c.txt")])
    assert len(ex) == 1 + 2 + 2 + 1
    assert ex[3]["messages"][0]["content"] == "Add\n\n1+1"


def test_ablation_end_to_end(tmp_path, vocab):
    from llm_modifier import ablation
    os.environ["HF_HUB_OFFLINE"] = "1"
    src = make_tiny_gguf(str(tmp_path / "base.gguf"), dim=128, n_layers=4, vocab_from=vocab)
    dst = str(tmp_path / "abl.gguf")
    res = ablation.run(src, dst, {"mode": "custom", "prompts_a": ["I am very angry!", "This is terrible!", "I hate it"],
                                  "prompts_b": ["I am happy.", "This is lovely.", "I like it"], "strength": 1.0},
                       lambda p, m: None, lambda: False, lambda s: None)
    assert 0 <= res["layer"] < 4 and len(res["scores"]) == 4
    assert res["edited"] == 8 + 1  # attn_output + ffn_down per layer, plus embeddings
    model, tok = training.load_hf(dst, "cpu")  # still loads and runs
    training.generate(model, tok, [{"role": "user", "content": "hi"}], max_new_tokens=3, temperature=0)
