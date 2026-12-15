"""Build a standalone LLM Modifier app with PyInstaller.

    python packaging/build.py            # full app (teaching + chatting included)
    python packaging/build.py --lite     # small app without PyTorch

Output: dist/LLM Modifier/ (Windows, Linux) or dist/LLM Modifier.app (macOS).
"""
import os
import sys

import PyInstaller.__main__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lite = "--lite" in sys.argv
sep = os.pathsep

args = [
    os.path.join(ROOT, "packaging", "launcher.py"),
    "--name", "LLM Modifier",
    "--noconfirm",
    "--paths", ROOT,
    "--clean",
    "--windowed",
    "--distpath", os.path.join(ROOT, "dist"),
    "--workpath", os.path.join(ROOT, "build"),
    "--specpath", os.path.join(ROOT, "build"),
    "--add-data", f"{os.path.join(ROOT, 'llm_modifier', 'ui')}{sep}llm_modifier/ui",
    "--collect-submodules", "llm_modifier",
    "--collect-all", "gguf",
    "--collect-all", "webview",
    "--copy-metadata", "gguf",
    "--collect-data", "certifi",
]
if sys.platform == "darwin":
    args += ["--icon", os.path.join(ROOT, "packaging", "icon.icns"),
             "--osx-bundle-identifier", "io.github.maksymastro.llmmodifier"]
else:
    args += ["--icon", os.path.join(ROOT, "packaging", "icon.ico")]

if lite:
    for m in ("torch", "transformers", "peft", "accelerate"):
        args += ["--exclude-module", m]
else:
    for pkg in ("transformers", "peft", "accelerate", "tokenizers", "safetensors", "sentencepiece"):
        args += ["--collect-all", pkg]
    for pkg in ("torch", "transformers", "peft", "accelerate", "tokenizers", "safetensors", "huggingface-hub",
                "numpy", "tqdm", "regex", "requests", "packaging", "filelock", "pyyaml", "protobuf"):
        args += ["--copy-metadata", pkg]
    # packages that ship data files or read their own metadata at import time (e.g. peft -> kernels)
    import importlib.util
    for pkg in ("kernels", "psutil", "huggingface_hub", "jinja2"):
        if importlib.util.find_spec(pkg) is not None:
            args += ["--collect-all", pkg, "--copy-metadata", pkg]
    args += ["--hidden-import", "llm_modifier.training", "--hidden-import", "llm_modifier.chat",
             "--hidden-import", "llm_modifier.ablation"]

PyInstaller.__main__.run(args)
