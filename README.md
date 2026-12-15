<p align="center"><img src="packaging/icon.png" width="120" alt="LLM Modifier logo"></p>

<h1 align="center">LLM Modifier</h1>
<p align="center"><b>Make your own AI. So easy a 5-year-old can do it.</b><br>
Open any <code>.gguf</code> language model → give it a name and personality → teach it new things → chat with it → save it.<br>
Windows · macOS · Linux · 100% local · free &amp; open source</p>

<p align="center"><img src="docs/screenshot-pick.png" width="820" alt="LLM Modifier start screen"></p>

---

## ✨ What can it do?

| For everyone 🧒 | For ML engineers 🔬 (flip on **Expert mode**) |
|---|---|
| 🧠 **Pick a brain:** drag in a `.gguf` file or download a free starter brain with one click | 🧾 **Metadata editor:** edit, add or remove any GGUF key |
| 🎨 **Make it yours:** name it, pick a personality (pirate, teacher, robot, wizard… or write your own) | 🧮 **Tensor explorer:** every tensor's shape, quant type, stats and histogram |
| 🎢 **Creativity dial:** from calm 🐢 to wild 🎉 | 🔪 **Weight surgery:** scale / add / noise / prune / clamp / zero tensors by glob pattern |
| 📚 **Teach it:** write flash cards (“When I say… you say…”) or drop in a `.txt`, `.csv` or `.jsonl` file | ✂️ **Layer removal:** drop transformer blocks (renumbering + metadata handled) |
| 💬 **Talk to it** right inside the app | 🧪 **Brain blender:** linearly merge two models of the same architecture |
| 🎁 **Save & share** a single file that works in LM Studio, Ollama and llama.cpp | 🧩 **Chat-template editor** + LoRA hyper-parameters (lr, rank, epochs, max length) |

Every change creates a **new file** in `~/LLM Modifier/my-ais/`, so the original brain is never touched and you can always go back.

<p align="center">
<img src="docs/screenshot-style.png" width="410" alt="Make it yours">
<img src="docs/screenshot-teach.png" width="410" alt="Teach it">
<img src="docs/screenshot-training.png" width="410" alt="Training">
<img src="docs/screenshot-lab.png" width="410" alt="Expert lab">
</p>

## 🚀 Get it

### Option 1: download the app (easiest)
Go to [**Releases**](https://github.com/maksymastro-ai/llm-modifier/releases) and download the file for your computer:

| Computer | File | How to open |
|---|---|---|
| Windows 10/11 | `LLM-Modifier-Windows-x64.zip` | Unzip → double-click **LLM Modifier.exe**. If SmartScreen appears: *More info → Run anyway*. |
| Mac (M1/M2/M3/M4) | `LLM-Modifier-macOS-AppleSilicon.zip` | Unzip → drag to Applications → **right-click → Open** the first time (the app isn't signed by Apple yet). |
| Linux | `LLM-Modifier-Linux-x64.tar.gz` | `tar xzf …` → run `./LLM Modifier/LLM Modifier` |

### Option 2: run from source
You need [Python 3.10+](https://www.python.org/downloads/). Then:

- **Windows:** double-click `run.bat`
- **Mac:** double-click `Start LLM Modifier.command`
- **Linux:** `./run.sh`

The first start installs everything into a local `.venv` folder (a few minutes, once).

Or by hand:

```bash
pip install -r requirements.txt
```

```bash
python -m llm_modifier            # opens a desktop window
```

```bash
python -m llm_modifier --browser  # or use your web browser instead
```

## 🧒 The 5-step guide (read this to your kid)

1. **Pick a brain 🧠.** Click *Get it* on **SmolLM2** (small and fast) or drop in a `.gguf` file.
2. **Make it yours 🎨.** Type a name, tap a personality card, slide the creativity dial, press **✨ Make the magic!**
3. **Teach it 📚.** Fill in flash cards like *“What is your name?” → “I'm Captain Sparkles!”*, choose *Good night's sleep*, press **🎓 Start learning!**
4. **Talk to it 💬.** Ask it anything.
5. **Save & share 🎁.** Press *Save a copy* to put your AI anywhere you like.

> 💡 **Which brain should I use?** Small brains (under 1B parameters, e.g. SmolLM2-360M, Qwen2.5-0.5B) teach in minutes on a normal laptop. Bigger brains are smarter but need lots of memory (roughly 4–5× the file size in RAM for teaching) or an NVIDIA / Apple Silicon GPU.

## 🔬 How it works (for the grown-ups)

LLM Modifier is a small Python app: a local HTTP server (stdlib only) plus a plain HTML/JS UI shown in a native window through [pywebview](https://pywebview.flowrl.com/) (or your browser as a fallback). The API is bound to `127.0.0.1` and protected by a per-launch random token.

* **GGUF I/O:** uses [`gguf-py`](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) from llama.cpp. Untouched tensors are copied byte-for-byte. Modified tensors are de-quantized to float32, edited, then re-packed in their **original type** when gguf-py can pack it (F32, F16, BF16, Q8_0, Q4_0/1, Q5_0/1…). Types gguf-py can only unpack (the K-quants, IQ-quants) are re-packed as **Q8_0**.
* **Personality:** a small block is prepended to the Jinja `tokenizer.chat_template`. If a conversation has no system message, it inserts one with your persona. Because it lives in the GGUF itself, it works in llama.cpp, LM Studio, llama-cpp-python and anything else that renders the GGUF template. A user-supplied system message still wins. Tested against llama.cpp's own template engine.
* **Creativity:** multiplies `output_norm.weight` (and its bias, and the `output` bias) by `1/T`. Logits are linear in the final norm's output, so this is exactly equal to baking a sampling temperature `T` into the weights. It's an F32 tensor, so there's no quantization loss.
* **Teaching (LoRA):**
  1. 🤗 `transformers` loads the GGUF directly (`gguf_file=`), de-quantizing it.
  2. A LoRA adapter is trained on every attention/MLP linear layer, with prompt tokens masked from the loss and the model's own chat template applied (persona included).
  3. Instead of converting the model back with `convert_hf_to_gguf.py` (which needs llama.cpp and can break tokenizers), each `ΔW = B·A·α/r` is **added straight onto the matching tensor of the original GGUF**. HF→GGUF names come from gguf-py's `TensorNameMap`. The layout (identity, llama Q/K rotary permutation or transpose) is detected numerically by comparing the base weight with the GGUF tensor. Tokenizer, metadata and every other tensor stay bit-identical.
  4. The test-suite checks the reloaded GGUF reproduces what the in-memory model learned.
* **Layer removal** renumbers `blk.N.*`, updates `{arch}.block_count`, and trims per-layer metadata arrays.
* **Chat** uses `llama-cpp-python` when installed (`pip install llama-cpp-python`, fast), otherwise `transformers`.

Supported for teaching and chatting: the architectures `transformers` can load from GGUF (Llama, Mistral, Qwen2/3, Gemma 2/3, Phi-3, SmolLM, StableLM, Falcon, GPT-2, Starcoder2, …). Everything in **Make it yours** and the **Lab** works on *any* GGUF (MoE, vision, embedding models…), except split files. Merge those first with `llama-gguf-split --merge`.

### Project layout
```
llm_modifier/
  app.py          HTTP API, background jobs, desktop window
  gguf_tools.py   inspect / edit / persona / creativity / layer removal / blending
  training.py     LoRA training + merging deltas back into the GGUF
  datasets.py     flash cards, txt, csv/tsv, json/jsonl (Alpaca, ShareGPT, OpenAI chat)
  chat.py         chat engine (llama-cpp-python or transformers)
  ui/             index.html, style.css, app.js (no build step)
packaging/        PyInstaller build script + icons
tests/            pytest (tiny synthetic GGUF models, no downloads)
```

### Develop & build

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest
```

```bash
python packaging/build.py          # standalone app in dist/ (add --lite to skip PyTorch)
```

Pushing a tag like `v1.0.0` makes GitHub Actions build Windows, macOS and Linux apps and attach them to a GitHub Release.

## 🤝 Contributing
Pull requests are welcome! Good first ideas: more personality cards, translations of the UI, K-quant re-packing, a "compare before/after" chat view, DPO training. Please run `python -m pytest` before sending a PR.

## ⚖️ Responsible use
You're responsible for what you build and share. Respect the license of the model you start from (e.g. Llama, Qwen and Gemma each have their own terms), and don't use LLM Modifier to make models that harm people.

## License
[MIT](LICENSE) © maksymastro and contributors. Built on top of the fantastic [llama.cpp / gguf-py](https://github.com/ggml-org/llama.cpp), [🤗 Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [pywebview](https://github.com/r0x0r/pywebview).
