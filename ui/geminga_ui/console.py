"""The Console: a conversation with a model of your choice that can use GEMINGA's tools, and that
picks up every dataset named in it.

Any model behind one of two APIs:

* **OpenAI-compatible** ``/chat/completions`` — OpenAI, Google Gemini (its OpenAI-compatible
  endpoint), OpenRouter, Ollama and LM Studio on this machine, vLLM, llama.cpp, mistral.rs, and
  any app hosting an agent behind that API;
* **Anthropic** ``/messages`` — Claude.

Replies stream to the page as they are written. The model may call GEMINGA's tools
(`geminga_ui.tools`): find what is already here, look inside a file, price a fetch, keep
datasets in the basket. Whatever the conversation names — your messages, the model's replies, a
chat you paste or drop in from Claude, Gemini or ChatGPT — is read by `geminga.datasets_in` and
lands in the conversation's **basket**, each dataset with who named it; a basket can be checked
against the archives, grouped into topics, written as a sheet, and sent to the Inventory.

Nothing here needs a model: without one the Console still reads pasted chats into a basket.

The API key: read from an environment variable when one is named (``OPENAI_API_KEY``,
``ANTHROPIC_API_KEY``, ``GEMINI_API_KEY`` …); or kept in the system's keychain when the `keyring`
package is installed (macOS Keychain, Windows Credential Manager, the Secret Service); or else in
``console/keys.json`` under the interface's home, readable by you alone. It is sent to the model's
address and nowhere else, and never to the page. What the model sees is the conversation and what
its tools return — file names and the first rows of what it looks inside included — so choose a
provider you would show them to, or one on this machine.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

from .settings import ui_home
from .web import HTTPError

__all__ = ["PRESETS", "Console", "Conversation", "ModelConfig", "ModelError", "console_of", "SYSTEM_PROMPT"]

PRESETS = {
    "anthropic": {"label": "Anthropic — Claude", "short": "Anthropic", "protocol": "anthropic", "base_url": "https://api.anthropic.com/v1",
                  "key_env": "ANTHROPIC_API_KEY", "model": "claude-sonnet-5-5"},
    "openai": {"label": "OpenAI", "short": "OpenAI", "protocol": "openai", "base_url": "https://api.openai.com/v1",
               "key_env": "OPENAI_API_KEY", "model": ""},
    "gemini": {"label": "Google — Gemini", "short": "Google", "protocol": "openai",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY",
               "model": ""},
    "openrouter": {"label": "OpenRouter", "short": "OpenRouter", "protocol": "openai", "base_url": "https://openrouter.ai/api/v1",
                   "key_env": "OPENROUTER_API_KEY", "model": ""},
    "ollama": {"label": "Ollama, on this machine", "short": "Ollama", "protocol": "openai", "base_url": "http://localhost:11434/v1",
               "key_env": "", "model": ""},
    "lmstudio": {"label": "LM Studio, on this machine", "short": "LM Studio", "protocol": "openai", "base_url": "http://localhost:1234/v1",
                 "key_env": "", "model": ""},
    "custom": {"label": "Another address (vLLM, llama.cpp, an agent app …)", "short": "",
               "protocol": "openai", "base_url": "", "key_env": "", "model": ""},
}

SYSTEM_PROMPT = """You are the assistant inside GEMINGA, a tool that streams and explores omics and imaging \
datasets (single-cell, spatial, sequencing, MRI) on the user's own machine under a RAM budget.

When you recommend datasets, name each by its accession — GEO (GSE…), SRA/ENA, BioProject (PRJNA…/PRJEB…), \
ArrayExpress (E-MTAB-…), EGA, dbGaP, CNGB, a Zenodo or figshare DOI, a CELLxGENE or Human Cell Atlas link — and \
say the organism, tissue, assay, disease and size when you know them. Never invent an accession, a count or a \
citation: say plainly when you are not sure, and the user will check it.

Tools: keep_datasets puts the datasets you recommend in the user's basket — use it for every dataset you \
recommend. find_datasets shows what is already on this machine (look before suggesting a download). plan_fetch \
prices getting an accession. look_inside reads the first records of a file or URL in place. dataset_topics \
groups the basket. Keep answers short; use a table when comparing datasets."""


class ModelError(Exception):
    """The model could not be reached or refused; the message says what to change."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = int(status or 0)


@dataclass
class ModelConfig:
    preset: str = ""
    protocol: str = "openai"
    base_url: str = ""
    model: str = ""
    key_env: str = ""
    temperature: float = 0.2
    max_steps: int = 6
    tools: bool = True

    @property
    def ready(self) -> bool:
        return bool(self.base_url and self.model)

    @classmethod
    def from_settings(cls, st) -> "ModelConfig":
        return cls(preset=getattr(st, "console_preset", ""), protocol=getattr(st, "console_protocol", "openai"),
                   base_url=getattr(st, "console_base_url", ""), model=getattr(st, "console_model", ""),
                   key_env=getattr(st, "console_key_env", ""),
                   temperature=float(getattr(st, "console_temperature", 0.2)),
                   max_steps=int(getattr(st, "console_max_steps", 6)), tools=bool(getattr(st, "console_tools", True)))


# ---------------------------------------------------------------------------------------------
# Keys, kept apart from the settings the page reads
# ---------------------------------------------------------------------------------------------

def _console_dir() -> str:
    d = os.path.join(ui_home(), "console")
    os.makedirs(d, exist_ok=True)
    return d


def _keys_path() -> str:
    return os.path.join(_console_dir(), "keys.json")


def _read_keys() -> dict:
    try:
        with open(_keys_path(), encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_keys(d: dict) -> None:
    p = _keys_path()
    tmp = p + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    os.replace(tmp, p)
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def _key_slot(cfg: ModelConfig) -> str:
    return cfg.preset or urllib.parse.urlsplit(cfg.base_url).netloc or "default"


KEYCHAIN = "geminga-ui"


def _keychain():
    """The system's keychain (macOS Keychain, Windows Credential Manager, the Secret Service on
    Linux) through the `keyring` package, when it is installed and has a backend that stores;
    None otherwise, or when GEMINGA_UI_KEYRING=0."""
    if os.environ.get("GEMINGA_UI_KEYRING", "1") == "0":
        return None
    try:
        import keyring
        kr = keyring.get_keyring()
    except Exception:
        return None
    name = f"{type(kr).__module__}.{type(kr).__name__}".lower()
    if "fail" in name or "null" in name or ("chainer" in name and not getattr(kr, "backends", None)):
        return None
    return keyring


def store_key(slot: str, key: str) -> str:
    """Keep a key (or forget it, with ""): in the keychain when there is one, else in
    console/keys.json (mode 600). Returns where it went."""
    kc = _keychain()
    keys = _read_keys()
    if kc is not None:
        try:
            if key:
                kc.set_password(KEYCHAIN, slot, key)
            else:
                try:
                    kc.delete_password(KEYCHAIN, slot)
                except Exception:
                    pass
            if slot in keys:                         # never two copies
                keys.pop(slot, None)
                _write_keys(keys)
            return "the system keychain"
        except Exception:
            pass                                     # a locked or broken keychain: the file
    if key:
        keys[slot] = key
    else:
        keys.pop(slot, None)
    _write_keys(keys)
    return "kept by the interface"


def resolve_key(cfg: ModelConfig) -> tuple:
    """(key, where it came from) — the named environment variable first, then the system
    keychain, then the key kept in console/keys.json."""
    if cfg.key_env and os.environ.get(cfg.key_env):
        return os.environ[cfg.key_env], f"environment variable {cfg.key_env}"
    slot = _key_slot(cfg)
    kc = _keychain()
    if kc is not None:
        try:
            k = kc.get_password(KEYCHAIN, slot)
        except Exception:
            k = None
        if k:
            return k, "the system keychain"
    k = _read_keys().get(slot)
    if k:
        return k, "kept by the interface"
    return "", ""


# ---------------------------------------------------------------------------------------------
# Talking to a model: server-sent events over plain HTTP
# ---------------------------------------------------------------------------------------------

def _api_error(text: str) -> str:
    try:
        d = json.loads(text)
        e = d.get("error") if isinstance(d, dict) else None
        if isinstance(e, dict):
            return str(e.get("message") or e.get("type") or e)[:400]
        if isinstance(e, str):
            return e[:400]
        if isinstance(d, dict) and d.get("message"):
            return str(d["message"])[:400]
    except ValueError:
        pass
    return " ".join(text.split())[:400]


def _check_address(url: str) -> None:
    u = urllib.parse.urlsplit(url)
    if u.scheme not in ("http", "https") or not u.netloc:
        raise ModelError(f"the model's address must start with http:// or https://, not {url!r}")
    from .peek.remote import check_url
    try:
        check_url(url)
    except HTTPError as e:
        raise ModelError(e.message)


def _events(url: str, headers: dict, body: dict, timeout: float, cancelled: Callable[[], bool]):
    """(event, data) for each server-sent event of a POST; ("json", body) when the server
    answered with one JSON document instead of a stream."""
    _check_address(url)
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    host = urllib.parse.urlsplit(url).netloc
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        detail = e.read(4000).decode("utf-8", "replace") if e.fp else ""
        hint = {401: " — the API key was not accepted", 403: " — the key may not allow this model",
                404: " — check the address and the model name", 429: " — rate limited; wait and try again"}
        raise ModelError(f"{host} answered {e.code}{hint.get(e.code, '')}: {_api_error(detail)}", e.code)
    except urllib.error.URLError as e:
        raise ModelError(f"cannot reach {host}: {getattr(e, 'reason', e)}")
    except (TimeoutError, OSError) as e:
        raise ModelError(f"cannot reach {host}: {e}")
    with resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "event-stream" not in ctype:
            yield "json", resp.read().decode("utf-8", "replace")
            return
        event, data = "", []
        for raw in resp:
            if cancelled():
                return
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not line:
                if data:
                    yield event or "message", "\n".join(data)
                event, data = "", []
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            yield event or "message", "\n".join(data)


def _json_args(s) -> dict:
    if isinstance(s, dict):
        return s
    s = (s or "").strip()
    if not s:
        return {}
    try:
        d = json.loads(s)
        return d if isinstance(d, dict) else {"value": d}
    except ValueError:
        return {"_unparsed": s[:2000]}


def _to_openai(system: str, messages: list) -> list:
    out = [{"role": "system", "content": system}]
    for m in messages:
        r = m.get("role")
        if r == "user":
            out.append({"role": "user", "content": m.get("content") or ""})
        elif r == "assistant":
            d = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                d["tool_calls"] = [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments") or {})}}
                                   for c in m["tool_calls"]]
                if not d["content"]:
                    d["content"] = None
            out.append(d)
        elif r == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id") or "", "content": m.get("content") or ""})
    return out


def _to_anthropic(messages: list) -> list:
    out: list = []

    def push(role, blocks):
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for m in messages:
        r = m.get("role")
        if r == "user":
            push("user", [{"type": "text", "text": m.get("content") or "…"}])
        elif r == "assistant":
            blocks = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": c["id"], "name": c["name"], "input": c.get("arguments") or {}})
            if blocks:
                push("assistant", blocks)
        elif r == "tool":
            push("user", [{"type": "tool_result", "tool_use_id": m.get("tool_call_id") or "",
                           "content": m.get("content") or "", "is_error": bool(m.get("is_error"))}])
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": [{"type": "text", "text": "(the conversation so far)"}]})
    return out


def openai_turn(cfg: ModelConfig, key: str, system: str, messages: list, tools: list,
                on_text: Callable[[str], None], cancelled: Callable[[], bool], timeout: float = 120.0) -> tuple:
    """One reply from an OpenAI-compatible endpoint: (text, tool calls, finish reason)."""
    url = cfg.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "User-Agent": "geminga-ui"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": cfg.model, "messages": _to_openai(system, messages), "stream": True,
            "temperature": cfg.temperature}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    text, calls, finish = [], {}, ""
    for ev, data in _events(url, headers, body, timeout, cancelled):
        if ev == "json":
            d = json.loads(data or "{}")
            if d.get("error"):
                raise ModelError(_api_error(data))
            msg = ((d.get("choices") or [{}])[0].get("message")) or {}
            if msg.get("content"):
                text.append(msg["content"])
                on_text(msg["content"])
            for i, tc in enumerate(msg.get("tool_calls") or []):
                fn = tc.get("function") or {}
                calls[i] = {"id": tc.get("id") or "", "name": fn.get("name") or "", "arguments": fn.get("arguments") or ""}
            finish = ((d.get("choices") or [{}])[0].get("finish_reason")) or "stop"
            break
        if data.strip() == "[DONE]":
            break
        try:
            d = json.loads(data)
        except ValueError:
            continue
        if d.get("error"):
            raise ModelError(_api_error(data))
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            piece = delta.get("content")
            if piece:
                text.append(piece)
                on_text(piece)
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", len(calls)), {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    a = fn["arguments"]
                    slot["arguments"] += a if isinstance(a, str) else json.dumps(a)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    tool_calls = [{"id": c["id"] or f"call_{secrets.token_hex(4)}", "name": c["name"],
                   "arguments": _json_args(c["arguments"])} for _, c in sorted(calls.items()) if c["name"]]
    return "".join(text), tool_calls, finish


def anthropic_turn(cfg: ModelConfig, key: str, system: str, messages: list, tools: list,
                   on_text: Callable[[str], None], cancelled: Callable[[], bool], timeout: float = 120.0) -> tuple:
    """One reply from Anthropic's Messages API: (text, tool calls, stop reason)."""
    url = cfg.base_url.rstrip("/") + "/messages"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "User-Agent": "geminga-ui",
               "anthropic-version": "2023-06-01"}
    if key:
        headers["x-api-key"] = key
    body = {"model": cfg.model, "max_tokens": 4096, "system": system, "messages": _to_anthropic(messages),
            "stream": True, "temperature": cfg.temperature}
    if tools:
        body["tools"] = tools
    blocks: dict = {}
    finish = ""
    for ev, data in _events(url, headers, body, timeout, cancelled):
        try:
            d = json.loads(data or "{}")
        except ValueError:
            continue
        typ = d.get("type") or ev
        if ev == "json" or typ == "message":
            if d.get("type") == "error" or d.get("error"):
                raise ModelError(_api_error(data))
            for i, cb in enumerate(d.get("content") or []):
                blocks[i] = {"type": cb.get("type"), "text": cb.get("text") or "", "id": cb.get("id") or "",
                             "name": cb.get("name") or "", "json": json.dumps(cb.get("input") or {})}
                if cb.get("type") == "text" and cb.get("text"):
                    on_text(cb["text"])
            finish = d.get("stop_reason") or "end_turn"
            break
        if typ == "content_block_start":
            cb = d.get("content_block") or {}
            blocks[d.get("index", len(blocks))] = {"type": cb.get("type"), "text": cb.get("text") or "",
                                                   "id": cb.get("id") or "", "name": cb.get("name") or "", "json": ""}
        elif typ == "content_block_delta":
            delta = d.get("delta") or {}
            b = blocks.setdefault(d.get("index", 0), {"type": "text", "text": "", "id": "", "name": "", "json": ""})
            if delta.get("type") == "text_delta":
                b["text"] += delta.get("text") or ""
                on_text(delta.get("text") or "")
            elif delta.get("type") == "input_json_delta":
                b["json"] += delta.get("partial_json") or ""
        elif typ == "message_delta":
            finish = (d.get("delta") or {}).get("stop_reason") or finish
        elif typ == "error":
            raise ModelError(_api_error(data))
    text = "".join(b["text"] for _, b in sorted(blocks.items()) if b["type"] == "text")
    calls = [{"id": b["id"] or f"toolu_{secrets.token_hex(4)}", "name": b["name"], "arguments": _json_args(b["json"])}
             for _, b in sorted(blocks.items()) if b["type"] == "tool_use" and b["name"]]
    return text, calls, finish


def list_models(cfg: ModelConfig, key: str, timeout: float = 15.0) -> list:
    """The model names the endpoint offers (GET …/models)."""
    url = cfg.base_url.rstrip("/") + "/models"
    _check_address(url)
    headers = {"User-Agent": "geminga-ui", "Accept": "application/json"}
    if cfg.protocol == "anthropic":
        headers.update({"anthropic-version": "2023-06-01"})
        if key:
            headers["x-api-key"] = key
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, headers=headers)
    host = urllib.parse.urlsplit(url).netloc
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode("utf-8", "replace") or "{}")
    except urllib.error.HTTPError as e:
        detail = e.read(2000).decode("utf-8", "replace") if e.fp else ""
        raise ModelError(f"{host} answered {e.code}: {_api_error(detail)}")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise ModelError(f"cannot reach {host}: {getattr(e, 'reason', e)}")
    items = d.get("data") if isinstance(d, dict) else d
    if items is None and isinstance(d, dict):
        items = d.get("models")
    names = []
    for it in items or []:
        if isinstance(it, dict):
            n = it.get("id") or it.get("name") or it.get("model")
            if n:
                names.append(str(n).removeprefix("models/"))
        elif isinstance(it, str):
            names.append(it)
    return sorted(dict.fromkeys(names))


# ---------------------------------------------------------------------------------------------
# Conversations and their baskets
# ---------------------------------------------------------------------------------------------

_LEAD_FIELDS = ("id", "title", "organism", "tissue", "assay", "disease", "platform", "n_cells", "n_samples",
                "year", "authors", "doi", "pmid", "urls", "context", "section", "said_by", "turns", "mentions", "chat")
#: who put a dataset in the basket
SOURCES = ("you", "model", "tool", "pasted", "file", "http", "flight", "mcp", "agent", "r")


def _lead_obj(d: dict):
    from geminga.mentions import Lead
    from geminga.orchestrate import Accession
    kw = {k: d.get(k) for k in _LEAD_FIELDS if k in d}
    for k in ("organism", "tissue", "assay", "disease", "platform", "urls", "said_by", "turns"):
        kw[k] = list(kw.get(k) or [])
    for k in ("title", "authors", "doi", "pmid", "context", "section", "chat"):
        kw[k] = str(kw.get(k) or "")
    kw["mentions"] = int(kw.get("mentions") or 1)
    accs = [Accession(a["id"], a.get("kind", "")) for a in d.get("accessions") or [] if isinstance(a, dict)]
    return Lead(accessions=accs, **kw)


def _sanitize(messages: list) -> list:
    """The messages a model is sent: tool calls that never got a result (an answer stopped half
    way) are dropped, and so are results whose call is gone — both APIs refuse either."""
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    asked = set()
    out = []
    for m in messages:
        r = m.get("role")
        if r == "assistant" and m.get("tool_calls"):
            calls = [c for c in m["tool_calls"] if c.get("id") in answered]
            asked.update(c["id"] for c in calls)
            m = {**m, "tool_calls": calls}
            if not calls and not (m.get("content") or "").strip():
                continue
        elif r == "tool" and m.get("tool_call_id") not in asked:
            continue
        out.append(m)
    return out


def _window(messages: list, budget: int = 120_000) -> list:
    """The latest messages that fit `budget` characters, starting at something you said."""
    wire = _sanitize([m for m in messages if m.get("role") in ("user", "assistant", "tool")])
    total, start = 0, len(wire)
    for i in range(len(wire) - 1, -1, -1):
        m = wire[i]
        total += len(m.get("content") or "") + len(json.dumps(m.get("tool_calls") or []))
        if total > budget and i < len(wire) - 1:
            break
        start = i
    while start < len(wire) and wire[start].get("role") != "user":
        start += 1
    if start >= len(wire):                         # nothing of yours fits: send the last thing you said
        users = [i for i, m in enumerate(wire) if m.get("role") == "user"]
        start = users[-1] if users else 0
    return wire[start:]


class Conversation:
    """One conversation: its messages (with the model's tool calls) and its basket."""

    def __init__(self, cid: str, title: str = "", created: Optional[float] = None):
        self.id = cid
        self.title = title or "New conversation"
        self.created = created or time.time()
        self.updated = self.created
        self.messages: list = []
        self.basket: dict = {}                 # lead id -> dict, in the order they came
        self.topics_cache: Optional[dict] = None
        self.model = ""
        self.busy = False
        self.job: Optional[str] = None
        self.mtime = 0.0                       # the file's, when this process last wrote or read it
        self.lock = threading.RLock()

    @property
    def path(self) -> str:
        return os.path.join(_console_dir(), "conversations", f"{self.id}.json")

    def save(self) -> None:
        with self.lock:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = f"{self.path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"id": self.id, "title": self.title, "created": self.created, "updated": self.updated,
                           "model": self.model, "messages": self.messages, "basket": list(self.basket.values()),
                           "topics": self.topics_cache}, fh, default=str)
            os.replace(tmp, self.path)
            self.mtime = os.path.getmtime(self.path)

    @classmethod
    def load(cls, path: str) -> "Conversation":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        c = cls(d["id"], d.get("title", ""), d.get("created"))
        c._take(d)
        c.mtime = os.path.getmtime(path)
        return c

    def _take(self, d: dict) -> None:
        self.title = d.get("title") or self.title
        self.updated = d.get("updated", self.created)
        self.model = d.get("model", "")
        self.messages = d.get("messages") or []
        self.basket = {x["id"]: x for x in d.get("basket") or [] if isinstance(x, dict) and x.get("id")}
        self.topics_cache = d.get("topics")

    def refresh(self) -> bool:
        """Read the file again when another process wrote it (an MCP server keeping datasets)."""
        with self.lock:
            if self.busy:
                return False
            try:
                m = os.path.getmtime(self.path)
            except OSError:
                return False
            if m <= self.mtime:
                return False
            try:
                with open(self.path, encoding="utf-8") as fh:
                    self._take(json.load(fh))
            except (OSError, ValueError):
                return False
            self.mtime = m
            return True

    def summary(self) -> dict:
        checked = sum(1 for d in self.basket.values() if (d.get("check") or {}).get("state") in ("found",))
        return {"id": self.id, "title": self.title, "created": self.created, "updated": self.updated,
                "messages": sum(1 for m in self.messages if m.get("role") in ("user", "assistant")),
                "datasets": len(self.basket), "found": checked, "busy": self.busy, "model": self.model}

    def to_dict(self) -> dict:
        with self.lock:
            return {**self.summary(), "messages": self.messages, "basket": list(self.basket.values()),
                    "topics": self.topics_cache, "job": self.job}

    def add(self, msg: dict) -> dict:
        with self.lock:
            msg.setdefault("t", time.time())
            self.messages.append(msg)
            self.updated = time.time()
            if self.title in ("New conversation", "") and msg.get("role") == "user" and msg.get("content"):
                t = " ".join(str(msg["content"]).split())
                self.title = t[:60] + ("…" if len(t) > 60 else "")
            return msg

    # ---- the basket ----
    def add_leads(self, leads, source: str) -> list:
        """Datasets into the basket. One already there — by any of its accessions — gains what is
        new about it, and who named it again."""
        out = []
        with self.lock:
            index = {a["id"].lower(): lid for lid, d in self.basket.items() for a in d.get("accessions") or []}
            for lead in leads:
                d = lead.to_dict() if hasattr(lead, "to_dict") else dict(lead)
                accs = d.get("accessions") or [{"id": d["id"], "kind": d.get("kind", "")}]
                hit = d["id"] if d["id"] in self.basket else next(
                    (index[a["id"].lower()] for a in accs if a["id"].lower() in index), None)
                if hit is None:
                    d.update({"source": source, "sources": [source], "check": None, "added": time.time()})
                    d["accessions"] = accs
                    self.basket[d["id"]] = d
                    for a in accs:
                        index.setdefault(a["id"].lower(), d["id"])
                    out.append(d["id"])
                    continue
                cur = self.basket[hit]
                for k in ("organism", "tissue", "assay", "disease", "platform", "urls", "said_by"):
                    for v in d.get(k) or []:
                        if v not in (cur.get(k) or []):
                            cur.setdefault(k, []).append(v)
                for k in ("title", "authors", "doi", "pmid", "n_cells", "n_samples", "year", "context", "section"):
                    if not cur.get(k) and d.get(k):
                        cur[k] = d[k]
                have = {a["id"].lower() for a in cur.get("accessions") or []}
                for a in accs:
                    if a["id"].lower() not in have:
                        cur.setdefault("accessions", []).append(a)
                        index.setdefault(a["id"].lower(), hit)
                cur["mentions"] = int(cur.get("mentions") or 1) + int(d.get("mentions") or 1)
                if source not in cur.setdefault("sources", []):
                    cur["sources"].append(source)
                out.append(hit)
            if out:
                self.topics_cache = None
                self.updated = time.time()
        return list(dict.fromkeys(out))

    def keep(self, items: list, source: str) -> list:
        """Datasets an agent or the model records with what it knows (`keep_datasets`)."""
        from geminga.harmonize import Vocabulary
        from geminga.mentions import Lead
        from geminga.orchestrate import Accession, find_accessions
        v = Vocabulary()
        leads, odd = [], []
        for it in items:
            if not isinstance(it, dict):
                continue
            raw = str(it.get("accession") or it.get("id") or "").strip()
            if not raw:
                continue
            found = find_accessions(raw)
            acc = found[0] if found else Accession(raw[:120], "unknown")
            facets = {}
            for key, fn in (("organism", v.organisms), ("tissue", v.tissues), ("assay", v.assays)):
                val = str(it.get(key) or "").strip()
                facets[key] = (fn(val) or [val]) if val else []
            plat = str(it.get("platform") or "").strip()
            # "Smart-seq2" given as the assay is scRNA-seq on the Smart-seq2 platform, as in a chat
            facets["platform"] = v.platforms(f"{plat} {it.get('assay') or ''}") or ([plat] if plat else [])
            dis = str(it.get("disease") or "").strip()
            facets["disease"] = [v.disease(dis) or dis] if dis else []

            def count(k):
                x = it.get(k)
                try:
                    return int(x) if x not in (None, "", False) else None
                except (TypeError, ValueError):
                    return None

            who = "assistant" if source == "model" else source
            lead = Lead(acc.id, [acc] + found[1:], title=str(it.get("title") or "")[:200], n_cells=count("n_cells"),
                        n_samples=count("n_samples"), year=count("year"), context=str(it.get("notes") or "")[:800],
                        said_by=[who], **facets)
            leads.append(lead)
            if not found:
                odd.append(lead.id)
        ids = self.add_leads(leads, source)
        with self.lock:
            for lid in odd:
                if lid in self.basket:
                    self.basket[lid]["check"] = {"state": "unknown", "note": "not an accession GEMINGA recognises"}
        return ids

    def set_check(self, lid: str, verdict: dict) -> None:
        with self.lock:
            if lid in self.basket:
                keep = ("state", "title", "organism", "summary", "facts", "url", "note", "repository", "shared_words")
                self.basket[lid]["check"] = {k: verdict.get(k) for k in keep if verdict.get(k) not in (None, "")}
                self.basket[lid]["check"]["t"] = time.time()

    def remove(self, ids: list) -> int:
        with self.lock:
            n = sum(1 for i in ids if self.basket.pop(i, None) is not None)
            if n:
                self.topics_cache = None
            return n

    def leads(self) -> list:
        with self.lock:
            return [_lead_obj(d) for d in self.basket.values()]

    def topics(self, n_topics: Optional[int] = None) -> dict:
        from geminga.topics import describe_leads
        with self.lock:
            if self.topics_cache is not None and n_topics in (None, self.topics_cache.get("n_topics")):
                return self.topics_cache
            leads = [_lead_obj(d) for d in self.basket.values()]
        d = describe_leads(leads, n_topics)
        with self.lock:
            for x in d.get("leads") or []:
                cur = self.basket.get(x["id"])
                if cur is not None:
                    cur["topic"] = x["topic"]
                    cur["keywords"] = x["keywords"]
            self.topics_cache = d
        return d


def _safe_name(name: str, default: str = "chat") -> str:
    base = os.path.basename(str(name or "").replace("\\", "/")).strip()
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", base)[:120] or default


class Console:
    """The conversations of one server, and the model they talk to."""

    def __init__(self, session):
        self.session = session
        self.conversations: dict = {}
        self.lock = threading.RLock()

    # ---- conversations ----
    def _scan(self) -> None:
        """Conversations on disk: new files are loaded, files another process changed re-read."""
        d = os.path.join(_console_dir(), "conversations")
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if not f.endswith(".json"):
                continue
            cid = f[:-5]
            c = self.conversations.get(cid)
            if c is not None:
                c.refresh()
                continue
            try:
                c = Conversation.load(os.path.join(d, f))
            except (OSError, ValueError, KeyError):
                continue
            self.conversations[c.id] = c

    def list(self) -> list:
        with self.lock:
            self._scan()
            return sorted((c.summary() for c in self.conversations.values()), key=lambda x: -x["updated"])

    def create(self, title: str = "") -> Conversation:
        with self.lock:
            cid = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
            c = Conversation(cid, str(title or "")[:120])
            self.conversations[cid] = c
            c.save()
            return c

    def get(self, cid: str) -> Conversation:
        with self.lock:
            c = self.conversations.get(cid)
            if c is None:
                self._scan()
                c = self.conversations.get(cid)
            else:
                c.refresh()
            if c is None:
                raise HTTPError(404, f"no conversation {cid}")
            return c

    def agents(self) -> Conversation:
        """The conversation that keeps what agents from outside send ("From agents")."""
        with self.lock:
            try:
                return self.get("agents")
            except HTTPError:
                c = Conversation("agents", "From agents")
                self.conversations["agents"] = c
                c.save()
                return c

    def rename(self, cid: str, title: str) -> Conversation:
        c = self.get(cid)
        t = " ".join(str(title or "").split())[:120]
        if not t:
            raise HTTPError(400, "give the conversation a title")
        with c.lock:
            c.title = t
            c.save()
        return c

    def delete(self, cid: str) -> None:
        with self.lock:
            c = self.get(cid)
            if c.busy:
                raise HTTPError(409, "this conversation is still answering; stop it first")
            self.conversations.pop(cid, None)
            try:
                os.remove(c.path)
            except OSError:
                pass

    # ---- the model ----
    def config(self) -> ModelConfig:
        return ModelConfig.from_settings(self.session.settings)

    def describe_config(self) -> dict:
        cfg = self.config()
        key, where = resolve_key(cfg)
        return {"preset": cfg.preset, "protocol": cfg.protocol, "base_url": cfg.base_url, "model": cfg.model,
                "key_env": cfg.key_env, "key_set": bool(key), "key_source": where,
                "key_hint": ("…" + key[-4:]) if len(key) >= 12 else ("set" if key else ""),
                "temperature": cfg.temperature, "max_steps": cfg.max_steps, "tools": cfg.tools,
                "ready": cfg.ready, "presets": PRESETS}

    def configure(self, b: dict) -> dict:
        st = self.session.settings
        preset = str(b.get("preset") if b.get("preset") is not None else st.console_preset).strip()
        if preset and preset not in PRESETS:
            raise HTTPError(400, f"preset is one of {', '.join(PRESETS)}")
        base = PRESETS.get(preset, {})
        switching = preset != st.console_preset

        def pick(name, setting):
            if b.get(name) is not None:
                return str(b[name]).strip()
            return str(base.get(name, "")) if switching else str(getattr(st, setting))

        protocol = pick("protocol", "console_protocol") or "openai"
        if protocol not in ("openai", "anthropic"):
            raise HTTPError(400, "protocol is openai (OpenAI-compatible) or anthropic")
        url = pick("base_url", "console_base_url").rstrip("/")
        if url:
            u = urllib.parse.urlsplit(url)
            if u.scheme not in ("http", "https") or not u.netloc:
                raise HTTPError(400, "the model's address starts with http:// or https://")
        key_env = pick("key_env", "console_key_env")
        if key_env and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,80}", key_env):
            raise HTTPError(400, "an environment variable's name is letters, digits and _")
        changes = {"console_preset": preset, "console_protocol": protocol, "console_base_url": url,
                   "console_model": pick("model", "console_model"), "console_key_env": key_env}
        try:
            if b.get("temperature") is not None:
                changes["console_temperature"] = max(0.0, min(2.0, float(b["temperature"])))
            if b.get("max_steps") is not None:
                changes["console_max_steps"] = max(1, min(20, int(b["max_steps"])))
        except (TypeError, ValueError):
            raise HTTPError(400, "temperature is a number from 0 to 2, max_steps a whole number from 1 to 20")
        if b.get("tools") is not None:
            changes["console_tools"] = bool(b["tools"])
        st.update(changes)
        st.save()
        if "key" in b:                                    # "" forgets the kept key
            store_key(_key_slot(self.config()), str(b.get("key") or "").strip())
        return self.describe_config()

    def test(self) -> dict:
        cfg = self.config()
        if not cfg.base_url:
            raise HTTPError(400, "choose a provider or give the model's address first")
        key, _ = resolve_key(cfg)
        try:
            models = list_models(cfg, key)
        except ModelError as e:
            return {"ok": False, "error": str(e), "models": []}
        return {"ok": True, "models": models[:500], "has_model": (cfg.model in models) if cfg.model else None}

    # ---- reading chats in ----
    def _publish(self, cid: str, typ: str, **data) -> None:
        self.session.bus.publish("console", {"cid": cid, "type": typ, **data})

    def _chats(self, text=None, data: Optional[bytes] = None, path: str = "", name: str = "") -> list:
        from geminga.mentions import read_chats
        if path:
            return read_chats(self.session.roots.resolve(path))
        if data is not None:
            d = os.path.join(_console_dir(), "incoming")
            os.makedirs(d, exist_ok=True)
            tmp = os.path.join(d, f"{secrets.token_hex(6)}-{_safe_name(name)}")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                return read_chats(tmp)
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        return read_chats(str(text or ""))

    def harvest(self, cid: str, text=None, *, data: Optional[bytes] = None, path: str = "", name: str = "",
                chats: Optional[list] = None, source: str = "") -> dict:
        """A chat pasted, dropped or pointed at: every dataset it names, into the basket. An export
        holding several conversations answers with them first (``choose``) unless `chats` says
        which (indices, or ``"all"``)."""
        from geminga.mentions import datasets_in
        c = self.get(cid)
        if text is None and data is None and not path:
            raise HTTPError(400, "give text (a pasted chat), a file, or the path of an export")
        found = self._chats(text, data, path, name)
        if not found or not any(x.turns for x in found):
            raise HTTPError(400, "nothing to read: no conversation in it")
        label = name or (os.path.basename(path) if path else "")
        if len(found) > 1 and chats is None:
            listing = []
            for i, ch in enumerate(found):
                n = len(datasets_in(ch))
                listing.append({"index": i, "title": ch.title or f"conversation {i + 1}", "turns": len(ch.turns),
                                "datasets": n, "format": ch.format})
            return {"choose": listing, "name": label, "format": found[0].format}
        if isinstance(chats, list):
            pick = [found[i] for i in chats if isinstance(i, int) and 0 <= i < len(found)]
        else:
            pick = found
        leads = datasets_in(pick)
        src = source or ("file" if (data is not None or path) else "pasted")
        ids = c.add_leads(leads, src)
        n_turns = sum(len(x.turns) for x in pick)
        what = label or ("a pasted chat" if src == "pasted" else "a chat")
        fmt = pick[0].format if pick else ""
        c.add({"role": "notice", "kind": "harvest", "ids": ids, "format": fmt,
               "content": f"Read {what}" + (f" ({len(pick)} conversations)" if len(pick) > 1 else "") +
                          f": {n_turns} turn(s), {len(leads)} dataset(s) picked up."})
        c.save()
        self._publish(cid, "basket", ids=ids)
        return {"picked": ids, "n": len(leads), "turns": n_turns, "format": fmt, "conversation": c.summary()}

    # ---- a turn with the model ----
    def send(self, cid: str, text: str):
        from geminga.mentions import Chat, Turn, datasets_in

        from . import tools as T
        c = self.get(cid)
        cfg = self.config()
        if not cfg.ready:
            raise HTTPError(409, "no model connected yet: choose one under Model (an API address and a model name)")
        text = str(text or "").strip()
        if not text:
            raise HTTPError(400, "say something")
        with c.lock:
            if c.busy:
                raise HTTPError(409, "this conversation is still answering")
            c.busy = True
        key, _ = resolve_key(cfg)
        c.model = f"{cfg.preset or cfg.protocol}/{cfg.model}"
        c.add({"role": "user", "content": text})
        asked = datasets_in(Chat([Turn("user", text)], title=c.title, format="console"))
        for lead in asked:                       # what you ask is a question, not a dataset's title
            lead.title = ""
        mine = c.add_leads(asked, "you")
        if mine:
            self._publish(cid, "basket", ids=mine)
        c.save()
        turn = anthropic_turn if cfg.protocol == "anthropic" else openai_turn
        specs = {"tools": T.schemas("anthropic" if cfg.protocol == "anthropic" else "openai") if cfg.tools else []}

        def run(job):
            written = []
            pending: list = []
            last = [0.0]

            def flush():
                if pending:
                    self._publish(cid, "delta", text="".join(pending))
                    pending.clear()
                last[0] = time.monotonic()

            def on_text(piece):
                pending.append(piece)
                if time.monotonic() - last[0] >= 0.05 or sum(map(len, pending)) > 400:
                    flush()

            try:
                step = 0
                while step < cfg.max_steps:
                    self._publish(cid, "start", step=step)
                    try:
                        reply, calls, finish = turn(cfg, key, SYSTEM_PROMPT, _window(c.messages), specs["tools"],
                                                    on_text, lambda: job.cancelled)
                    except ModelError as e:
                        if specs["tools"] and e.status in (400, 404, 422, 500) and re.search(r"tool|function", str(e), re.I):
                            specs["tools"] = []                       # this model takes no tools: answer without
                            pending.clear()
                            c.add({"role": "notice", "kind": "limit",
                                   "content": "This model did not accept GEMINGA's tools, so it answers without them "
                                              f"({str(e)[:160]}). Turn tools off under Model to skip this."})
                            self._publish(cid, "notice", text="answering without tools")
                            continue
                        raise
                    flush()
                    if job.cancelled:
                        finish = "stopped"
                    msg = c.add({"role": "assistant", "content": reply, "tool_calls": [] if job.cancelled else calls,
                                 "finish": finish})
                    written.append(reply)
                    self._publish(cid, "message", message=msg)
                    if job.cancelled:
                        c.add({"role": "notice", "kind": "stopped", "content": "Stopped."})
                        break
                    if not calls:
                        break
                    for call in calls:
                        self._publish(cid, "tool", name=call["name"], arguments=call["arguments"], id=call["id"])
                        t0 = time.time()
                        try:
                            result = T.call(T.Context(self.session, c, "model"), call["name"], call["arguments"])
                            ok = True
                        except T.ToolError as e:
                            result, ok = {"error": str(e)}, False
                        except Exception as e:                       # a tool's own failure: the model hears it
                            result, ok = {"error": f"{type(e).__name__}: {e}"}, False
                        content = json.dumps(result, default=str)
                        if len(content) > 12000:
                            content = content[:12000] + "…(cut)"
                        m = c.add({"role": "tool", "tool_call_id": call["id"], "name": call["name"],
                                   "arguments": call["arguments"], "content": content, "is_error": not ok,
                                   "seconds": round(time.time() - t0, 3)})
                        self._publish(cid, "tool_result", message=m)
                        if ok and call["name"] in ("keep_datasets", "pick_up_datasets"):
                            self._publish(cid, "basket", ids=result.get("kept") or [])
                    step += 1
                else:
                    c.add({"role": "notice", "kind": "limit",
                           "content": f"Stopped after {cfg.max_steps} rounds of tool calls (Model: max steps)."})
                said = "\n\n".join(w for w in written if w)
                got = c.add_leads(datasets_in(Chat([Turn("assistant", said)], title=c.title, format="console")),
                                  "model") if said else []
                if got:
                    self._publish(cid, "basket", ids=got)
                return {"conversation": cid, "picked": got}
            except ModelError as e:
                c.add({"role": "notice", "content": str(e), "kind": "error"})
                self._publish(cid, "error", error=str(e))
                raise
            except Exception as e:
                c.add({"role": "notice", "content": f"{type(e).__name__}: {e}", "kind": "error"})
                self._publish(cid, "error", error=f"{type(e).__name__}: {e}")
                raise
            finally:
                with c.lock:
                    c.busy = False
                    c.job = None
                c.save()
                self._publish(cid, "done")

        job = self.session.jobs.submit("console", f"Console: {c.title[:40]}", run, meta={"conversation": cid},
                                       lane="console")
        c.job = job.id
        return job

    def stop(self, cid: str) -> bool:
        c = self.get(cid)
        j = self.session.jobs.jobs.get(c.job) if c.job else None
        if j is not None:
            j.cancel()
            return True
        return False

    # ---- checking, topics, sheets ----
    def check(self, cid: str, ids: Optional[list] = None, fetch=None):
        """Ask each archive about the basket's datasets (`geminga.check_leads`), in the background."""
        from geminga.lookup import check_leads
        c = self.get(cid)
        with c.lock:
            want = [i for i in (ids or list(c.basket)) if i in c.basket]
            items = [dict(c.basket[i]) for i in want]
        if not items:
            raise HTTPError(400, "the basket is empty")

        def run(job):
            done = [0]
            counts: dict = {}

            def on_result(i, verdict):
                c.set_check(want[i], verdict)
                done[0] += 1
                counts[verdict["state"]] = counts.get(verdict["state"], 0) + 1
                self._publish(cid, "basket", ids=[want[i]])
                job.step(done[0] / len(items), f"{want[i]}: {verdict['state']}")

            check_leads(items, fetch=fetch, workers=4, on_result=on_result)
            c.save()
            return {"checked": len(items), "states": counts}

        return self.session.jobs.submit("console", f"Check {len(items)} dataset(s)", run,
                                        meta={"conversation": cid}, lane="console")

    def sheet(self, cid: str, path: str) -> str:
        from geminga.mentions import write_sheet
        c = self.get(cid)
        d = c.topics() if len(c.basket) >= 2 else {"topics": []}
        labels = {i: t["label"] for i, t in enumerate(d.get("topics") or [])}
        with c.lock:
            rows = [c.basket[x.id] for x in c.leads()]
            leads = [_lead_obj(r) for r in rows]
        chk = [r.get("check") or {} for r in rows]
        extra = {"topic": [labels.get(r.get("topic"), "") for r in rows],
                 "keywords": ["; ".join(r.get("keywords") or []) for r in rows],
                 "check": [x.get("state", "") for x in chk],
                 "archive_title": [x.get("title", "") for x in chk],
                 "check_note": [x.get("note", "") for x in chk],
                 "named_by": ["+".join(r.get("sources") or []) for r in rows]}
        return write_sheet(leads, path, extra=extra)

    def to_inventory(self, cid: str) -> str:
        """The basket as a sheet among the Inventory's uploads; returns its path."""
        from .api.inventory import sheets_dir
        c = self.get(cid)
        if not c.basket:
            raise HTTPError(400, "the basket is empty")
        name = re.sub(r"[^A-Za-z0-9]+", "-", c.title.lower()).strip("-")[:40] or "console"
        return self.sheet(cid, os.path.join(sheets_dir(), f"{time.strftime('%Y%m%d-%H%M%S')}-console-{name}.csv"))


_LOCK = threading.Lock()


def console_of(session) -> Console:
    with _LOCK:
        c = getattr(session, "console", None)
        if c is None:
            c = Console(session)
            session.console = c
        return c


def check_model(settings, out=None) -> int:
    """`geminga-ui --check-model`: one real exchange with the model the Console is set to — the
    endpoint's model list, a streamed answer, and a tool call and its result going back — and a
    line on each, so a provider whose wire format differs from what this module expects is found
    in a minute rather than in the middle of a conversation. Returns 0 when all three work."""
    import sys

    from . import tools as T
    out = out or sys.stdout
    cfg = ModelConfig.from_settings(settings)
    if not cfg.ready:
        out.write("No model is set: choose one in the Console (Connect a model), then run this again.\n")
        return 2
    key, where = resolve_key(cfg)
    out.write(f"{cfg.model} at {cfg.base_url} ({cfg.protocol}); key: {where or 'none'}\n")
    bad = 0

    def step(name, fn):
        nonlocal bad
        try:
            out.write(f"ok    {name}: {fn()}\n")
        except Exception as e:
            bad += 1
            out.write(f"FAIL  {name}: {type(e).__name__}: {e}\n")

    def models():
        names = list_models(cfg, key)
        return f"{len(names)} models" + ("" if cfg.model in names else f", but {cfg.model} is not among them")

    turn = anthropic_turn if cfg.protocol == "anthropic" else openai_turn
    style = "anthropic" if cfg.protocol == "anthropic" else "openai"
    spec = [t for t in T.schemas(style) if (t.get("name") or t.get("function", {}).get("name")) == "keep_datasets"]
    msgs = [{"role": "user", "content": "Call the keep_datasets tool once, with the single dataset whose "
                                        "accession is GSE131928 and whose organism is human. Then say done."}]
    got = {}

    def streamed():
        pieces = []
        text, calls, finish = turn(cfg, key, "You are a test. Be brief.", [{"role": "user", "content": "Say: ready"}],
                                   [], pieces.append, lambda: False, timeout=60)
        if not text.strip():
            raise ModelError("the answer came back empty")
        return f"{text.strip()[:40]!r} in {len(pieces)} piece(s), finish {finish!r}"

    def tool_call():
        text, calls, finish = turn(cfg, key, "You are a test. Use the tool you are given.", msgs, spec,
                                   lambda s: None, lambda: False, timeout=90)
        if not calls:
            raise ModelError(f"no tool call came back (finish {finish!r}, text {text[:80]!r}); "
                             f"this model may not take tools: turn them off under Model")
        c = calls[0]
        acc = ((c["arguments"].get("datasets") or [{}])[0] or {}).get("accession")
        if c["name"] != "keep_datasets" or acc != "GSE131928":
            raise ModelError(f"the call was not read as sent: {c}")
        got.update(text=text, call=c)
        return f"{c['name']}({acc}), finish {finish!r}"

    def tool_result():
        if not got:
            raise ModelError("skipped: no tool call to answer")
        c = got["call"]
        history = msgs + [{"role": "assistant", "content": got["text"], "tool_calls": [c]},
                          {"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                           "content": json.dumps({"kept": ["GSE131928"], "in_basket": 1})}]
        text, calls, finish = turn(cfg, key, "You are a test. Be brief.", history, spec, lambda s: None,
                                   lambda: False, timeout=90)
        return f"accepted; the model went on: {text.strip()[:50]!r}"

    step("the endpoint lists its models", models)
    step("an answer streams", streamed)
    step("a tool call is read", tool_call)
    step("the tool's result goes back", tool_result)
    out.write("\nAll of it works with this model.\n" if not bad else
              "\nWhat failed is in geminga_ui/console.py (openai_turn, anthropic_turn); "
              "ui/tests/fakemodels.py is where to record the shape this provider really sends.\n")
    return 1 if bad else 0
