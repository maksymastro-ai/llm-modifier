"""Talk to a brain.

Uses ``llama-cpp-python`` when it's installed (fast, native GGUF, uses the
GGUF chat template incl. the baked-in personality). Otherwise falls back to
``transformers`` (slower, but it's already there for training).
"""
from __future__ import annotations

import os
import threading
from typing import Any, Callable

from . import gguf_tools as gt


def backend_name() -> str | None:
    try:
        import llama_cpp  # noqa: F401
        return "llama.cpp"
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return "transformers"
    except Exception:  # noqa: BLE001
        return None


class ChatEngine:
    def __init__(self) -> None:
        self.path: str | None = None
        self.mtime: float | None = None
        self.backend: str | None = None
        self._llama = None
        self._hf = None
        self._lock = threading.Lock()

    def unload(self) -> None:
        self._llama = None
        self._hf = None
        self.path = None

    def load(self, path: str, progress: Callable[[float, str], None] = lambda p, m: None) -> dict[str, Any]:
        with self._lock:
            mtime = os.path.getmtime(path)
            if self.path == path and self.mtime == mtime:
                return {"backend": self.backend}
            self.unload()
            backend = backend_name()
            if backend is None:
                raise gt.GGUFError("Chatting needs the AI engine. Click 'Install superpowers' first!")
            progress(0.1, "Waking up the brain…")
            if backend == "llama.cpp":
                from llama_cpp import Llama
                self._llama = Llama(model_path=path, n_ctx=4096, n_gpu_layers=-1, verbose=False)
            else:
                from .training import load_hf
                self._hf = load_hf(path)
            self.path, self.mtime, self.backend = path, mtime, backend
            progress(1.0, "Ready to chat!")
            return {"backend": backend}

    def reply(self, messages: list[dict], temperature: float, max_tokens: int,
              on_text: Callable[[str], None], should_cancel: Callable[[], bool]) -> str:
        with self._lock:
            if self._llama is not None:
                out = ""
                stream = self._llama.create_chat_completion(
                    messages=messages, temperature=temperature, max_tokens=max_tokens, stream=True)
                for chunk in stream:
                    if should_cancel():
                        break
                    delta = chunk["choices"][0].get("delta", {}).get("content")
                    if delta:
                        out += delta
                        on_text(out)
                return out
            if self._hf is not None:
                from transformers import TextIteratorStreamer
                from .training import generate
                model, tok = self._hf
                streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
                result: dict[str, Any] = {}

                def run():
                    try:
                        generate(model, tok, messages, max_tokens, temperature, streamer=streamer)
                    except Exception as exc:  # noqa: BLE001
                        result["error"] = exc
                        streamer.end()

                th = threading.Thread(target=run, daemon=True)
                th.start()
                out = ""
                for piece in streamer:
                    out += piece
                    on_text(out)
                    if should_cancel():
                        break
                th.join()
                if "error" in result:
                    raise result["error"]
                return out.strip()
            raise gt.GGUFError("No brain is loaded for chatting yet")
