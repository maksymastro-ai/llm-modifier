<p align="center"><img src="packaging/icon.png" width="96" alt="LLM Modifier logo"></p>

<h1 align="center">LLM Modifier</h1>
<p align="center">
Open a <code>.gguf</code> language model, give it a name and a personality, teach it new things, chat with it and save it.<br>
Windows, macOS and Linux. Runs locally. Free and open source (MIT).
</p>

<p align="center"><img src="docs/screenshot-pick.png" width="860" alt="LLM Modifier: choose a model"></p>

## Why

Customising a language model usually means Python scripts, conversion tools and a lot of reading. LLM Modifier puts the common tasks behind a simple five-step interface, and gives you full low-level control in **Advanced mode**.

## Features

**Five steps for everyone**

1. **Choose a model.** Drop in a `.gguf` file, or download a starter model (SmolLM2, Qwen2.5, Llama 3.2) with one click.
2. **Personalize.** Rename it, pick a personality (pirate captain, teacher, robot, storyteller…) or write your own, and set how careful or adventurous its answers are.
3. **Teach.** Write example questions and answers, or use a `.txt`, `.csv` or `.jsonl` file. Choose a short, normal or long study time.
4. **Chat.** Talk to the model inside the app.
5. **Save and share.** Export one file that works in LM Studio, Ollama and llama.cpp.

**Advanced mode (Model lab)**

- **Direction ablation ("abliteration")**: find the activation direction that separates two prompt sets and project it out of the weights, or amplify it. Ships with a refusal preset; custom mode works for any concept (tone, sentiment, language, style…). Shows per-layer separation, with control over source layer, target layers, strength and embeddings
- **Layer surgery**: remove, duplicate and reorder transformer blocks with an order string such as `0-15, 8-23` (depth up-scaling / "frankenmerges")
- **Model merging**: linear, SLERP, and add-difference (task arithmetic: `this + t·(other − base)`)
- **Weight operations** by glob pattern: multiply, add, noise, prune, clamp, zero
- **Re-quantize** any tensors to F32, F16, BF16, Q8_0, Q5_1, Q5_0, Q4_1 or Q4_0
- **Metadata editor**: edit, add or remove any GGUF key
- **Tensor browser** with shape, quantization type, statistics and histogram
- **Chat template editor**, training hyperparameters (learning rate, LoRA rank, epochs, sequence length), and per-conversation system prompt and reply length

Every change is written to a **new file** in `~/LLM Modifier/my-models/`. The original model is never modified.

<p align="center">
<img src="docs/screenshot-style.png" width="425" alt="Personalize">
<img src="docs/screenshot-teach.png" width="425" alt="Teach">
<img src="docs/screenshot-training.png" width="425" alt="Training in progress">
<img src="docs/screenshot-lab.png" width="425" alt="Model lab">
<img src="docs/screenshot-ablation.png" width="425" alt="Direction ablation">
</p>

## Install

### Download the app

Get the latest build from [Releases](https://github.com/maksymastro-ai/llm-modifier/releases):

| System | File | Notes |
|---|---|---|
| Windows 10/11 | `LLM-Modifier-Windows-x64.zip` | Unzip and run `LLM Modifier.exe`. If SmartScreen warns you, choose *More info → Run anyway*. |
| macOS (Apple Silicon) | `LLM-Modifier-macOS-AppleSilicon.zip` | Unzip and move to Applications. The app isn't notarized yet, so right-click it and choose *Open* the first time. |
| Linux x64 | `LLM-Modifier-Linux-x64.tar.gz` | Extract and run `LLM Modifier/LLM Modifier`. |

### Run from source

Requires [Python 3.10+](https://www.python.org/downloads/).

- Windows: double-click `run.bat`
- macOS: double-click `Start LLM Modifier.command`
- Linux: run `./run.sh`

The first launch creates a `.venv` folder and installs the dependencies. This takes a few minutes, once.

Manual setup:

```bash
pip install -r requirements.txt
```

```bash
python -m llm_modifier            # desktop window
```

```bash
python -m llm_modifier --browser  # use your web browser instead
```

### Which model should I start with?

Models under 1B parameters (SmolLM2-360M, Qwen2.5-0.5B) train in minutes on an ordinary laptop. Larger models give better answers but need much more memory for training (roughly 4–5× the file size in RAM) or an NVIDIA or Apple Silicon GPU.

## How it works

The app is a small Python program: a local HTTP server (standard library only) and a plain HTML/CSS/JS interface shown in a native window through [pywebview](https://pywebview.flowrl.com/), with your browser as a fallback. The API listens on `127.0.0.1` only and requires a random per-launch token.

**Reading and writing GGUF.** Uses [`gguf-py`](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py) from llama.cpp. Tensors that aren't changed are copied byte for byte. Changed tensors are de-quantized to float32, edited, and re-packed in their original type when gguf-py supports it (F32, F16, BF16, Q8_0, Q4_0/1, Q5_0/1). Types gguf-py can only read (K-quants, IQ-quants) are re-packed as Q8_0.

**Personality.** A short block is prepended to the Jinja `tokenizer.chat_template`. If a conversation has no system message, the block inserts the personality as one. It's stored in the GGUF file, so it also works in llama.cpp, LM Studio, llama-cpp-python and any other tool that renders the GGUF template. A system message from the user still takes priority. This is tested against llama.cpp's own template engine.

**Creativity.** Multiplies `output_norm.weight` (plus its bias and the `output` bias, if present) by `1/T`. Logits are linear in the final norm's output, so this is exactly the same as a sampling temperature `T`, baked into an F32 tensor with no quantization loss.

**Training.**
1. Transformers loads the GGUF directly (`gguf_file=`).
2. A LoRA adapter is trained on the attention and MLP projections, using the model's chat template (including the personality), with prompt tokens masked out of the loss.
3. Instead of converting back with `convert_hf_to_gguf.py`, every LoRA delta `ΔW = B·A·α/r` is added directly onto the matching tensor in the original GGUF. Names are mapped with gguf-py's `TensorNameMap`. The layout (identity, llama Q/K rotary permutation, or transpose) is detected by comparing the base weights numerically. The tokenizer, metadata and all other tensors stay identical.
4. The test suite checks that the reloaded GGUF produces the same output as the trained in-memory model.

**Direction ablation.** Both prompt sets are run through the model (with its chat template), and the residual-stream activation at the last prompt token is recorded for every layer. The unit vector `r = normalize(mean_A − mean_B)` is taken from the layer with the clearest separation in the middle of the network (or a layer you choose). Every matrix that writes into the residual stream (`attn_output`, `ffn_down`, MoE `ffn_down_exps`/`ffn_down_shexp`, their biases, and optionally `token_embd`) is updated as `W ← W − s·r(rᵀW)`. With `s = 1` the model can no longer write along `r`; a negative `s` amplifies it. This follows Arditi et al., 2024, *Refusal in Language Models Is Mediated by a Single Direction*. Tied embeddings are left alone, because changing them would also change the output layer. Models with post-sublayer norms (e.g. Gemma 2/3) rescale channels after these matrices, so the removal is approximate there.

**Layer surgery** builds the new block list from your order string, copies `blk.N.*` tensors into their new positions, updates `{arch}.block_count`, and reorders per-layer metadata arrays.

**Merging.** SLERP interpolates each tensor on the sphere and falls back to linear interpolation for near-parallel tensors. Add-difference needs a third "base" model and adds the fine-tuning delta of the other model to this one.

**Chat** uses `llama-cpp-python` when installed (`pip install llama-cpp-python`, much faster), and Transformers otherwise.

**Compatibility.** Training and chat work with architectures Transformers can load from GGUF: Llama, Mistral, Qwen2/3, Gemma 2/3, Phi-3, SmolLM, StableLM, Falcon, GPT-2, Starcoder2 and others. Personalization and the Model lab work on any single-file GGUF. Merge split models first with `llama-gguf-split --merge`.

## Project layout

```
llm_modifier/
  app.py          HTTP API, background jobs, desktop window
  gguf_tools.py   inspect, edit, personality, creativity, layer surgery, merging, re-quantization
  training.py     LoRA training and merging deltas back into the GGUF
  ablation.py     direction finding and ablation / amplification
  datasets.py     examples, txt, csv/tsv, json/jsonl (Alpaca, ShareGPT, OpenAI chat)
  chat.py         chat engine (llama-cpp-python or Transformers)
  ui/             index.html, style.css, app.js (no build step)
packaging/        PyInstaller build script and icons
tests/            pytest suite using tiny synthetic GGUF models
```

## Development

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest
```

```bash
python packaging/build.py   # standalone app in dist/ (add --lite to leave out PyTorch)
```

Pushing a tag such as `v1.0.0` runs GitHub Actions, which builds the Windows, macOS and Linux apps and attaches them to a release.

## Contributing

Pull requests are welcome. Some ideas: more personality presets, UI translations, K-quant re-packing, a before/after comparison view in chat, DPO training. Please run `python -m pytest` before opening a PR.

## Responsible use

LLM Modifier gives you full control over open-weight models, including removing behaviours such as refusals. That control comes with responsibility: you are accountable for what you build, run and share. Follow the license and acceptable-use policy of the model you start from (Llama, Qwen and Gemma each have their own terms), label modified models honestly when you publish them, and don't use this tool to build or distribute models intended to cause harm.

## License

[MIT](LICENSE). Fonts: Space Grotesk and JetBrains Mono (SIL Open Font License, see `llm_modifier/ui/fonts/OFL.txt`). Built on [llama.cpp / gguf-py](https://github.com/ggml-org/llama.cpp), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [pywebview](https://github.com/r0x0r/pywebview).
