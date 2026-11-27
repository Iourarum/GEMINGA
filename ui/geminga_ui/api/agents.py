"""GEMINGA's tools over plain HTTP, for agents and their frameworks.

``GET /api/tools`` lists them (``?style=openai|anthropic|mcp|plain``); ``POST /api/tools/<name>``
runs one with a JSON object of arguments and answers with a JSON object; ``GET /api/openapi.json``
describes them for frameworks that import OpenAPI (GPT actions, LangChain, LlamaIndex, Dify, n8n).
Authenticate with the server's token: ``Authorization: Bearer <token>``.
"""
from __future__ import annotations

from ..web import HTTPError
from ._util import body


def register(r):
    r.get("/api/tools")(list_tools)
    r.post("/api/tools/{name}")(call_tool)
    r.get("/api/openapi.json")(openapi_doc)


def list_tools(req):
    """The tools an agent can call, with their JSON Schemas."""
    from .. import tools as T
    style = req.arg("style") or "plain"
    if style not in ("plain", "openai", "anthropic", "mcp"):
        raise HTTPError(400, "style is plain, openai, anthropic or mcp")
    return {"tools": T.schemas(style), "call": "POST /api/tools/{name} with a JSON object of arguments"}


def call_tool(req):
    """Run one tool. ?conversation= puts what it keeps in that conversation's basket (default: "From agents")."""
    from .. import tools as T
    from ..console import console_of
    args = body(req)
    cid = req.arg("conversation")
    conv = console_of(req.session).get(cid) if cid else None
    # who is calling, for the basket's provenance: the MCP bridge and the R client say so;
    # anything else is "http"
    caller = (req.headers.get("X-Geminga-Caller") or "").strip().lower()
    caller = caller if caller in ("mcp", "agent", "r") else "http"
    try:
        return T.call(T.Context(req.session, conv, caller), req.params["name"], args)
    except T.ToolError as e:
        raise HTTPError(404 if str(e).startswith("no tool") else 400, str(e))


def openapi_doc(req):
    """An OpenAPI 3.1 document of the tools."""
    from .. import __version__
    from .. import tools as T
    host = req.headers.get("Host") or ""
    return T.openapi(f"http://{host}" if host else "", __version__)
