"""GEMINGA's tools over the Model Context Protocol, for agent apps that speak it (Claude Desktop,
Claude Code, Cursor, VS Code, Zed and the rest): ``geminga-ui --mcp``.

The app starts this as a program and talks to it over its standard input and output — JSON-RPC
2.0, one message per line (the protocol's stdio transport). Nothing but protocol goes to standard
output; what the server has to say goes to standard error.

Two ways to run it:

* **beside a running interface** (``--connect http://127.0.0.1:8765`` with ``GEMINGA_UI_TOKEN``
  set, or ``--token``): every call goes to that interface's ``/api/tools``, so what an agent keeps
  lands in the basket the page shows, at once;
* **on its own** (no ``--connect``): it opens the workspace itself, with your settings, and keeps
  datasets in the same conversations folder — the interface picks them up when it next looks.

Protocol versions 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05 are spoken; the client's
is used when it is one of them, the newest otherwise.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Callable, Optional

__all__ = ["VERSIONS", "MCPServer", "serve_stdio", "local_caller", "remote_caller"]

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = ("GEMINGA streams and explores omics and imaging datasets on this machine under a RAM budget. "
                "Use find_datasets before suggesting a download (the data may be here already); "
                "keep_datasets for every dataset you recommend, with its accession and what you know of it; "
                "check_accessions when you are not sure an accession exists; look_inside to read the first records "
                "of a file or URL; plan_fetch to price getting an accession.")

Caller = Callable[[str, dict], dict]          # (tool name, arguments) -> result; raises ToolError


class MCPError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def local_caller(session) -> Caller:
    from . import tools as T

    def call(name: str, args: dict) -> dict:
        return T.call(T.Context(session, None, "mcp"), name, args)
    return call


def remote_caller(base: str, token: str) -> Caller:
    """Calls a running interface's /api/tools/<name> with its token."""
    from . import tools as T
    base = base.rstrip("/")

    def call(name: str, args: dict) -> dict:
        req = urllib.request.Request(f"{base}/api/tools/{name}", data=json.dumps(args).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                                              "User-Agent": "geminga-ui-mcp", "X-Geminga-Caller": "mcp"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read() or b"{}").get("error") or str(e)
            except ValueError:
                msg = str(e)
            raise T.ToolError(msg)
        except urllib.error.URLError as e:
            raise T.ToolError(f"the interface at {base} cannot be reached ({e.reason}); is geminga-ui running?")
    return call


class MCPServer:
    """The protocol, independent of the transport: `handle(message) -> reply or None`."""

    def __init__(self, caller: Caller, version: str = ""):
        from . import tools as T
        self.call = caller
        self.T = T
        self.version = version
        self.protocol = VERSIONS[0]
        self.initialized = False

    def handle(self, msg):
        if isinstance(msg, list):                          # a batch (2025-03-26 allowed them)
            out = [r for r in (self.handle(m) for m in msg) if r is not None]
            return out or None
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _error(None, -32600, "not a JSON-RPC 2.0 message")
        mid = msg.get("id")
        method = msg.get("method")
        if method is None:                                 # a response to something we never asked
            return None
        try:
            result = self._dispatch(method, msg.get("params") or {})
        except MCPError as e:
            return None if mid is None else _error(mid, e.code, str(e))
        except Exception as e:                             # pragma: no cover - last resort
            return None if mid is None else _error(mid, -32603, f"{type(e).__name__}: {e}")
        if mid is None:                                    # a notification: no reply
            return None
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, method: str, params: dict):
        if method == "initialize":
            asked = str(params.get("protocolVersion") or "")
            self.protocol = asked if asked in VERSIONS else VERSIONS[0]
            info = {"name": "geminga", "version": self.version or "0"}
            if self.protocol >= "2025-06-18":
                info["title"] = "GEMINGA"
            return {"protocolVersion": self.protocol, "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": info, "instructions": INSTRUCTIONS}
        if method == "notifications/initialized":
            self.initialized = True
            return None
        if method.startswith("notifications/"):
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            tools = self.T.schemas("mcp")
            if self.protocol < "2025-06-18":               # title arrived in 2025-06-18
                tools = [{k: v for k, v in t.items() if k != "title"} for t in tools]
            return {"tools": tools}
        if method == "tools/call":
            name = str(params.get("name") or "")
            try:
                self.T.get(name)
            except self.T.ToolError as e:
                raise MCPError(-32602, str(e))
            args = params.get("arguments") or {}
            if not isinstance(args, dict):
                raise MCPError(-32602, f"{name}: arguments is an object")
            try:
                out = self.call(name, args)
            except self.T.ToolError as e:
                return {"content": [{"type": "text", "text": str(e)}], "isError": True}
            text = json.dumps(out, default=str, ensure_ascii=False)
            res = {"content": [{"type": "text", "text": text}], "isError": False}
            if self.protocol >= "2025-06-18" and isinstance(out, dict):
                res["structuredContent"] = json.loads(text)
            return res
        raise MCPError(-32601, f"method not found: {method}")


def _error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def serve_stdio(server: MCPServer, stdin=None, stdout=None) -> int:
    """Read one JSON-RPC message per line, answer one per line, until the input closes."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as e:
            reply = _error(None, -32700, f"parse error: {e}")
        else:
            reply = server.handle(msg)
        if reply is not None:
            stdout.write(json.dumps(reply, separators=(",", ":"), ensure_ascii=False) + "\n")
            stdout.flush()
    return 0


def main(connect: Optional[str] = None, token: Optional[str] = None, settings=None, roots=None) -> int:
    """`geminga-ui --mcp`: stdio, beside a running interface or on its own."""
    from . import __version__
    if connect:
        if not token:
            sys.stderr.write("geminga-ui --mcp --connect: give the interface's token (--token or GEMINGA_UI_TOKEN)\n")
            return 2
        caller = remote_caller(connect, token)
        sys.stderr.write(f"geminga-ui: MCP over stdio, calling the interface at {connect}\n")
        return serve_stdio(MCPServer(caller, __version__))
    from .session import Session
    from .settings import Settings
    s = settings or Settings.load()
    real_stdout = sys.stdout
    sys.stdout = sys.stderr                            # nothing the workspace prints may reach the protocol
    try:
        session = Session(s, roots=roots or [], start_samplers=False)
    finally:
        sys.stdout = real_stdout
    sys.stderr.write("geminga-ui: MCP over stdio, with a workspace of its own\n")
    try:
        return serve_stdio(MCPServer(local_caller(session), __version__))
    finally:
        session.shutdown()
