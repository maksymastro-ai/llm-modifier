"""LLM Modifier – local web server + desktop window."""
from __future__ import annotations

import json
import mimetypes
mimetypes.add_type("font/woff2", ".woff2")
import os
import platform
import re
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never phone home while loading local files
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from . import __version__  # noqa: E402
from . import datasets, gguf_tools as gt  # noqa: E402
from .chat import ChatEngine, backend_name  # noqa: E402

UI_DIR = Path(__file__).parent / "ui"
HOME = Path(os.environ.get("LLM_MODIFIER_HOME", Path.home() / "LLM Modifier"))
BRAINS = HOME / "downloaded"
MY_AIS = HOME / "my-models"
DATA = HOME / "teaching-data"

STARTERS = [
    {"id": "smollm2-360m", "name": "SmolLM2 360M", "size": "~390 MB",
     "blurb": "Small and fast. A good first choice on any computer.",
     "url": "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q8_0.gguf"},
    {"id": "qwen25-05b", "name": "Qwen2.5 0.5B", "size": "~680 MB",
     "blurb": "Compact and capable, works in many languages.",
     "url": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf"},
    {"id": "llama32-1b", "name": "Llama 3.2 1B", "size": "~1.3 GB",
     "blurb": "A solid all-rounder. Needs about 8 GB of RAM to train.",
     "url": "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf"},
    {"id": "qwen25-15b", "name": "Qwen2.5 1.5B", "size": "~1.9 GB",
     "blurb": "Noticeably smarter, but slower. Best with a GPU.",
     "url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q8_0.gguf"},
]


# --------------------------------------------------------------------------- #
# Background jobs
# --------------------------------------------------------------------------- #

class Job:
    def __init__(self, kind: str) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.status = "running"
        self.progress = 0.0
        self.message = "Starting…"
        self.logs: list[str] = []
        self.n_logs = 0
        self.result: Any = None
        self.error: str | None = None
        self.partial: str = ""
        self.cancelled = False
        self.started = time.time()

    def set(self, p: float, msg: str) -> None:
        self.progress = max(0.0, min(1.0, float(p)))
        self.message = msg

    def log(self, line: str) -> None:
        self.logs.append(line)
        self.n_logs += 1
        del self.logs[:-300]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "status": self.status, "progress": self.progress,
                "message": self.message, "logs": self.logs[-80:], "n_logs": self.n_logs, "result": self.result,
                "error": self.error, "partial": self.partial, "elapsed": round(time.time() - self.started, 1)}


JOBS: dict[str, Job] = {}


def run_job(kind: str, fn: Callable[[Job], Any]) -> Job:
    job = Job(kind)
    JOBS[job.id] = job

    def target():
        try:
            job.result = fn(job)
            job.status = "cancelled" if job.cancelled else "done"
            if job.status == "done":
                job.set(1.0, job.message if job.progress >= 1 else "Done!")
        except gt.GGUFError as exc:
            job.status = "cancelled" if job.cancelled else "error"
            job.error = str(exc)
        except MemoryError:
            job.status = "error"
            job.error = "Your computer ran out of memory. Try a smaller model."
        except Exception as exc:  # noqa: BLE001
            job.status = "error"
            job.error = f"Something went wrong: {exc}"
            job.log(traceback.format_exc())
            traceback.print_exc()

    threading.Thread(target=target, daemon=True).start()
    return job


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-._")
    return s[:60] or "my-ai"


def unique_path(folder: Path, base: str, ext: str = ".gguf") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{base}{ext}"
    n = 2
    while p.exists():
        p = folder / f"{base}-v{n}{ext}"
        n += 1
    return p


def library() -> list[dict[str, Any]]:
    items = []
    for kind, folder in (("mine", MY_AIS), ("brain", BRAINS)):
        if not folder.exists():
            continue
        for p in folder.glob("*.gguf"):
            try:
                st = p.stat()
                name = p.stem
                try:
                    r = gt.open_reader(str(p))
                    name = gt._field(r, "general.name") or name
                except Exception:  # noqa: BLE001
                    pass
                items.append({"path": str(p), "file_name": p.name, "name": name, "kind": kind,
                              "size": st.st_size, "mtime": st.st_mtime})
            except OSError:
                continue
    items.sort(key=lambda x: -x["mtime"])
    return items


def reveal(path: str) -> None:
    p = Path(path)
    target = p if p.is_dir() else p.parent
    if sys.platform.startswith("win"):
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            os.startfile(str(target))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)] if p.is_file() else ["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


def download(job: Job, url: str, dest: Path) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": f"LLM-Modifier/{__version__}"})
    with urllib.request.urlopen(req, context=ssl_context(), timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        t0 = time.time()
        while True:
            if job.cancelled:
                f.close()
                tmp.unlink(missing_ok=True)
                raise gt.GGUFError("Cancelled")
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            speed = got / max(time.time() - t0, 1e-3) / 1e6
            if total:
                job.set(got / total, f"Downloading… {got / 1e6:.0f} / {total / 1e6:.0f} MB ({speed:.1f} MB/s)")
            else:
                job.set(0.5, f"Downloading… {got / 1e6:.0f} MB")
    os.replace(tmp, dest)
    return {"path": str(dest)}


def install_training_tools(job: Job) -> dict[str, Any]:
    if getattr(sys, "frozen", False):
        raise gt.GGUFError("This app version can't install extras. Please download the 'full' version "
                           "from the GitHub Releases page.")
    pkgs = ["torch", "transformers>=4.46", "peft>=0.13", "accelerate", "sentencepiece", "protobuf"]
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *pkgs]
    job.set(0.05, "Installing PyTorch and friends. This can take a few minutes…")
    job.log(" ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout
    n = 0
    for line in proc.stdout:
        n += 1
        job.log(line.rstrip())
        job.set(min(0.95, 0.05 + n / 400), line.strip()[:120] or job.message)
        if job.cancelled:
            proc.kill()
            raise gt.GGUFError("Cancelled")
    if proc.wait() != 0:
        raise gt.GGUFError("Installation failed. Turn on Advanced mode to see the log.")
    job.set(1.0, "Installed.")
    return {"ok": True}


# --------------------------------------------------------------------------- #
# HTTP server
# --------------------------------------------------------------------------- #

TOKEN = secrets.token_urlsafe(16)
CHAT = ChatEngine()
WINDOW: Any = None  # pywebview window when running as a desktop app


def native_dialog(kind: str, file_types: tuple[str, ...] = (), save_name: str = "") -> str | None:
    if WINDOW is None:
        return None
    import webview
    dlg = {"open": getattr(webview, "OPEN_DIALOG", 10), "save": getattr(webview, "SAVE_DIALOG", 30)}
    if hasattr(webview, "FileDialog"):
        dlg = {"open": webview.FileDialog.OPEN, "save": webview.FileDialog.SAVE}
    kwargs: dict[str, Any] = {"file_types": file_types} if file_types else {}
    if kind == "save":
        res = WINDOW.create_file_dialog(dlg["save"], save_filename=save_name, **kwargs)
    else:
        res = WINDOW.create_file_dialog(dlg["open"], allow_multiple=False, **kwargs)
    if not res:
        return ""
    return res if isinstance(res, str) else res[0]


def status() -> dict[str, Any]:
    from .training import ml_status
    ml = ml_status()
    return {"version": __version__, "home": str(HOME), "ml": ml, "chat_backend": backend_name(),
            "native": WINDOW is not None, "frozen": bool(getattr(sys, "frozen", False)),
            "platform": platform.system(), "python": platform.python_version()}


def api(route: str, body: dict[str, Any]) -> Any:  # noqa: C901 - a simple router
    if route == "status":
        return status()
    if route == "starters":
        have = {p.name for p in BRAINS.glob("*.gguf")} if BRAINS.exists() else set()
        return [dict(s, downloaded=str(BRAINS / os.path.basename(s["url"]))
                     if os.path.basename(s["url"]) in have else None) for s in STARTERS]
    if route == "library":
        return library()
    if route == "pick-file":
        kind = body.get("kind", "model")
        types = ("GGUF model (*.gguf)",) if kind == "model" else \
            ("Teaching data (*.txt;*.md;*.json;*.jsonl;*.csv;*.tsv)",)
        path = native_dialog("open", types)
        return {"path": path, "fallback": path is None}
    if route == "inspect":
        return gt.inspect_model(body["path"], include_tensors=body.get("tensors", True))
    if route == "tensor-stats":
        return gt.tensor_stats(body["path"], body["name"])
    if route == "preview-data":
        ex = datasets.build_dataset(body.get("cards"), body.get("files"))
        return {"count": len(ex), "examples": ex[:5]}
    if route == "apply":
        src = body["path"]
        plan = gt.EditPlan.from_dict(body.get("plan", {}))
        name = plan.name or gt.inspect_model(src, include_tensors=False)["name"]
        dst = unique_path(MY_AIS, slug(name))

        def work(job: Job):
            res = gt.apply_edits(src, str(dst), plan, job.set, lambda: job.cancelled)
            job.set(1.0, "Saved.")
            return res
        return run_job("apply", work).to_dict()
    if route == "train":
        src = body["path"]
        settings = body.get("settings", {})
        name = settings.get("name") or gt.inspect_model(src, include_tensors=False)["name"]
        dst = unique_path(MY_AIS, slug(name + "-trained" if not name.endswith("trained") else name))
        examples = datasets.build_dataset(body.get("cards"), body.get("files"))

        def work(job: Job):
            from .training import train
            CHAT.unload()  # free memory for training
            res = train(src, str(dst), examples, dict(settings, name=name), job.set,
                        lambda: job.cancelled, job.log)
            job.set(1.0, "Training finished.")
            return res
        return run_job("train", work).to_dict()
    if route == "ablate":
        src = body["path"]
        settings = dict(body.get("settings", {}))
        name = settings.get("name") or gt.inspect_model(src, include_tensors=False)["name"]
        suffix = "amplified" if settings.get("action") == "amplify" else "ablated"
        dst = unique_path(MY_AIS, slug(f"{name}-{suffix}"))

        def work(job: Job):
            from .ablation import run
            CHAT.unload()
            res = run(src, str(dst), dict(settings, name=name), job.set, lambda: job.cancelled, job.log)
            job.set(1.0, "Done.")
            return res
        return run_job("ablate", work).to_dict()
    if route == "ablation-presets":
        from .ablation import HARMLESS_PROMPTS, REFUSAL_PROMPTS
        return {"refusal": REFUSAL_PROMPTS, "harmless": HARMLESS_PROMPTS}
    if route == "download":
        url = body["url"]
        if not url.startswith("https://"):
            raise gt.GGUFError("Please use an https:// URL")
        fname = os.path.basename(urllib.parse.urlparse(url).path) or "model.gguf"
        if not fname.endswith(".gguf"):
            raise gt.GGUFError("The URL must point to a .gguf file")
        dest = BRAINS / fname
        if dest.exists():
            job = Job("download")
            job.status, job.result, job.progress = "done", {"path": str(dest)}, 1.0
            JOBS[job.id] = job
            return job.to_dict()
        return run_job("download", lambda job: download(job, url, dest)).to_dict()
    if route == "install":
        return run_job("install", install_training_tools).to_dict()
    if route == "chat-load":
        return run_job("chat-load", lambda job: CHAT.load(body["path"], job.set)).to_dict()
    if route == "chat-send":
        msgs = body["messages"]
        temp = float(body.get("temperature", 0.7))
        max_tokens = int(body.get("max_tokens", 300))

        def work(job: Job):
            CHAT.load(body["path"], job.set)
            job.set(0.5, "Thinking…")

            def on_text(t):
                job.partial = t
            out = CHAT.reply(msgs, temp, max_tokens, on_text, lambda: job.cancelled)
            job.partial = out
            return {"text": out}
        return run_job("chat", work).to_dict()
    if route == "job":
        job = JOBS.get(body["id"])
        if not job:
            raise gt.GGUFError("Unknown job")
        return job.to_dict()
    if route == "cancel":
        job = JOBS.get(body["id"])
        if job:
            job.cancelled = True
        return {"ok": True}
    if route == "reveal":
        reveal(body.get("path") or str(HOME))
        return {"ok": True}
    if route == "export":
        src = Path(body["path"])
        dst = native_dialog("save", ("GGUF model (*.gguf)",), src.name)
        if dst is None:  # browser mode: copy to Downloads
            downloads = Path.home() / "Downloads"
            dst = str(unique_path(downloads if downloads.exists() else Path.home(), src.stem))
        if not dst:
            return {"path": None}
        if not dst.endswith(".gguf"):
            dst += ".gguf"
        shutil.copyfile(src, dst)
        return {"path": dst}
    if route == "delete":
        p = Path(body["path"]).resolve()
        if p.parent not in (MY_AIS.resolve(), BRAINS.resolve()):
            raise gt.GGUFError("Only models inside the LLM Modifier folder can be deleted")
        if CHAT.path and Path(CHAT.path).resolve() == p:
            CHAT.unload()
        p.unlink(missing_ok=True)
        return {"ok": True}
    raise gt.GGUFError(f"Unknown action {route}")


class Handler(BaseHTTPRequestHandler):
    server_version = "LLMModifier"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code: int, payload: Any, ctype: str = "application/json") -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        return secrets.compare_digest(self.headers.get("X-Token", ""), TOKEN)

    def do_GET(self):  # noqa: N802
        path = urllib.parse.urlparse(self.path).path
        if path == "/":
            path = "/index.html"
        f = (UI_DIR / path.lstrip("/")).resolve()
        if UI_DIR.resolve() not in f.parents or not f.is_file():
            return self._send(404, {"error": "not found"})
        ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
        self._send(200, f.read_bytes(), ctype)

    def do_PUT(self):  # noqa: N802  – file upload (browser mode / drag & drop)
        if not self._authorized():
            return self._send(403, {"error": "forbidden"})
        name = os.path.basename(urllib.parse.unquote(self.headers.get("X-Filename", "upload.bin")))
        kind = self.headers.get("X-Kind", "model")
        folder = BRAINS if kind == "model" else DATA
        if kind == "model" and not name.lower().endswith(".gguf"):
            return self._send(400, {"error": "Only .gguf files can be imported as models"})
        base, ext = os.path.splitext(slug(name))
        dest = unique_path(folder, base, ext or ".bin")
        remaining = int(self.headers.get("Content-Length", 0))
        with open(dest, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        self._send(200, {"path": str(dest)})

    def do_POST(self):  # noqa: N802
        if not self._authorized():
            return self._send(403, {"error": "forbidden"})
        route = urllib.parse.urlparse(self.path).path.removeprefix("/api/")
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, {"ok": True, "data": api(route, body)})
        except gt.GGUFError as exc:
            self._send(200, {"ok": False, "error": str(exc)})
        except KeyError as exc:
            self._send(200, {"ok": False, "error": f"Missing field {exc}"})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send(200, {"ok": False, "error": f"Error: {exc}"})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(port: int | None = None) -> tuple[ThreadingHTTPServer, str]:
    for d in (BRAINS, MY_AIS, DATA):
        d.mkdir(parents=True, exist_ok=True)
    port = port or free_port()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{port}/?t={TOKEN}"


def main(argv: list[str] | None = None) -> None:
    import argparse
    global WINDOW
    ap = argparse.ArgumentParser(prog="llm-modifier", description="LLM Modifier – make your own AI")
    ap.add_argument("--browser", action="store_true", help="open in your web browser instead of a window")
    ap.add_argument("--no-open", action="store_true", help="just run the server and print the URL")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--self-check", action="store_true", help="import every component, print problems and exit")
    args = ap.parse_args(argv)

    HOME.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None or sys.stderr is None:  # windowed builds have no console
        logf = open(HOME / "llm-modifier.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or logf
        sys.stderr = sys.stderr or logf

    if args.self_check:
        import importlib
        ok = True
        for mod in ("numpy", "gguf", "torch", "transformers", "peft", "accelerate", "llm_modifier.training",
                    "llm_modifier.ablation", "webview"):
            try:
                importlib.import_module(mod)
                print(f"ok    {mod}", flush=True)
            except Exception:  # noqa: BLE001
                ok = False
                print(f"FAIL  {mod}\n{traceback.format_exc()}", flush=True)
        sys.exit(0 if ok else 1)

    httpd, url = serve(args.port)
    print(f"LLM Modifier {__version__} is running at {url}", flush=True)
    print(f"Models are stored in: {HOME}", flush=True)

    if not args.browser and not args.no_open:
        try:
            import webview
            WINDOW = webview.create_window("LLM Modifier", url, width=1280, height=860, min_size=(900, 640))
            webview.start()
            httpd.shutdown()
            return
        except Exception as exc:  # noqa: BLE001
            WINDOW = None
            print(f"(Couldn't open a desktop window: {exc}. Opening your browser instead.)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        httpd.shutdown()
