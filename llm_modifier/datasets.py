"""Turn whatever the user gives us into training examples.

Supported:
  * flash cards from the UI:  [{"q": "...", "a": "..."}]
  * .txt / .md       -> plain text the model should learn to write like
  * .jsonl / .json   -> {"messages": [...]}, {"prompt"/"question"/"instruction"/"input": ..,
                         "response"/"answer"/"output"/"completion": ..}, or {"text": ..}
  * .csv / .tsv      -> two columns: question, answer
"""
from __future__ import annotations

import csv
import json
import os
from typing import Any

Example = dict[str, Any]   # {"messages": [...]} or {"text": "..."}

Q_KEYS = ("q", "question", "prompt", "instruction", "input", "user")
A_KEYS = ("a", "answer", "response", "output", "completion", "assistant")


def _pair(q: str, a: str, system: str | None = None) -> Example:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs += [{"role": "user", "content": q.strip()}, {"role": "assistant", "content": a.strip()}]
    return {"messages": msgs}


def from_record(rec: Any) -> Example | None:
    if isinstance(rec, str):
        return {"text": rec} if rec.strip() else None
    if not isinstance(rec, dict):
        return None
    if isinstance(rec.get("messages") or rec.get("conversations"), list):
        msgs = []
        for m in rec.get("messages") or rec.get("conversations"):
            role = m.get("role") or {"human": "user", "gpt": "assistant"}.get(m.get("from", ""), m.get("from"))
            content = m.get("content", m.get("value", ""))
            if role and content is not None:
                msgs.append({"role": role, "content": str(content)})
        return {"messages": msgs} if any(m["role"] == "assistant" for m in msgs) else None
    q = next((rec[k] for k in Q_KEYS if rec.get(k)), None)
    a = next((rec[k] for k in A_KEYS if rec.get(k)), None)
    if q and a:
        ctx = rec.get("input") if "instruction" in rec and rec.get("input") else None
        return _pair(f"{q}\n\n{ctx}" if ctx else str(q), str(a), rec.get("system"))
    if rec.get("text"):
        return {"text": str(rec["text"])}
    return None


def load_file(path: str) -> list[Example]:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()
    out: list[Example] = []
    if ext in (".jsonl", ".ndjson"):
        for line in raw.splitlines():
            line = line.strip()
            if line:
                ex = from_record(json.loads(line))
                if ex:
                    out.append(ex)
    elif ext == ".json":
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("data") or data.get("examples") or [data]
        out = [ex for ex in (from_record(r) for r in data) if ex]
    elif ext in (".csv", ".tsv"):
        rows = list(csv.reader(raw.splitlines(), delimiter="\t" if ext == ".tsv" else ","))
        if rows and len(rows[0]) >= 2 and rows[0][0].strip().lower() in Q_KEYS + ("q",):
            rows = rows[1:]
        out = [_pair(r[0], r[1]) for r in rows if len(r) >= 2 and r[0].strip() and r[1].strip()]
    else:  # plain text: split on blank lines into passages
        paras = [p.strip() for p in raw.replace("\r\n", "\n").split("\n\n")]
        buf = ""
        for p in paras:
            if not p:
                continue
            if len(buf) + len(p) > 2000 and buf:
                out.append({"text": buf})
                buf = ""
            buf = f"{buf}\n\n{p}" if buf else p
        if buf:
            out.append({"text": buf})
    return out


def build_dataset(cards: list[dict[str, str]] | None, files: list[str] | None) -> list[Example]:
    examples: list[Example] = []
    for c in cards or []:
        q, a = (c.get("q") or "").strip(), (c.get("a") or "").strip()
        if q and a:
            examples.append(_pair(q, a))
    for path in files or []:
        examples.extend(load_file(path))
    return examples
