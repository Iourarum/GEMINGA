"""The Model Context Protocol door: the handshake and version negotiation, tools/list in the
shape of the version agreed, tools/call with results and with errors the model can read, the
JSON-RPC errors for what is not there — and the real thing, `geminga-ui --mcp` as a program an
agent app starts, both beside the running interface and on its own."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from conftest import TOKEN


@pytest.fixture()
def mcp(server):
    from geminga_ui.mcp import MCPServer, local_caller
    return MCPServer(local_caller(server.session), "test")


def _init(m, version="2025-11-25"):
    return m.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                     "params": {"protocolVersion": version, "capabilities": {},
                                "clientInfo": {"name": "pytest", "version": "1"}}})


def test_the_handshake_agrees_a_version(mcp):
    r = _init(mcp)
    assert r["id"] == 1 and r["result"]["protocolVersion"] == "2025-11-25"
    assert r["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert r["result"]["serverInfo"]["name"] == "geminga" and "keep_datasets" in r["result"]["instructions"]
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "ping"}) == {"jsonrpc": "2.0", "id": 2, "result": {}}
    # an older client gets its own version and the tools in its shape; an unknown one the newest
    assert _init(mcp, "2024-11-05")["result"]["protocolVersion"] == "2024-11-05"
    tools = mcp.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
    assert "title" not in tools[0] and tools[0]["inputSchema"]["type"] == "object"
    assert _init(mcp, "1999-01-01")["result"]["protocolVersion"] == "2025-11-25"


def test_tools_are_listed_and_called(mcp):
    _init(mcp)
    tools = {t["name"]: t for t in mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]}
    assert {"find_datasets", "look_inside", "pick_up_datasets", "plan_fetch", "keep_datasets", "check_accessions",
            "list_kept_datasets", "dataset_topics", "list_open_datasets", "catalog", "dataset_trail",
            "write_note", "describe_file", "list_datasets"} == set(tools)
    k = tools["keep_datasets"]
    assert k["title"] == "Keep datasets in the basket" and k["annotations"]["readOnlyHint"] is False
    assert tools["find_datasets"]["annotations"]["readOnlyHint"] is True
    r = mcp.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "keep_datasets", "arguments": {"datasets": [{"accession": "GSE237183", "title": "Greenwald 2024",
                                                             "organism": "human", "assay": "Visium"}]}}})["result"]
    assert r["isError"] is False and json.loads(r["content"][0]["text"])["kept"] == ["GSE237183"]
    assert r["structuredContent"]["conversation"] == "agents"
    # a tool that fails tells the model why, as a result
    r = mcp.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {"name": "look_inside", "arguments": {}}})["result"]
    assert r["isError"] is True and "target" in r["content"][0]["text"]
    # what is not there is a JSON-RPC error
    e = mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope", "arguments": {}}})
    assert e["error"]["code"] == -32602
    assert mcp.handle({"jsonrpc": "2.0", "id": 6, "method": "resources/list"})["error"]["code"] == -32601
    assert mcp.handle({"id": 7, "method": "ping"})["error"]["code"] == -32600
    batch = mcp.handle([{"jsonrpc": "2.0", "id": 8, "method": "ping"}, {"jsonrpc": "2.0", "method": "notifications/x"}])
    assert batch == [{"jsonrpc": "2.0", "id": 8, "result": {}}]


def _talk(args, messages, env=None, timeout=60):
    lines = "".join(json.dumps(m) + "\n" for m in messages)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = subprocess.run([sys.executable, "-m", "geminga_ui", "--mcp", *args], input=lines, capture_output=True,
                       text=True, timeout=timeout, cwd=root, env={**os.environ, **(env or {})})
    assert p.returncode == 0, p.stderr
    out = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
    return out, p.stderr


HELLO = [{"jsonrpc": "2.0", "id": 1, "method": "initialize",
          "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}},
         {"jsonrpc": "2.0", "method": "notifications/initialized"},
         {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]


def test_geminga_ui_mcp_beside_the_running_interface(server, client):
    host, port = server.server_address[:2]
    msgs = HELLO + [{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "pick_up_datasets", "arguments": {"text": "Assistant: Visium of human glioblastoma, GSE194329."}}},
        "not json"]
    lines = "".join((json.dumps(m) if isinstance(m, dict) else m) + "\n" for m in msgs)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = subprocess.run([sys.executable, "-m", "geminga_ui", "--mcp", "--connect", f"http://127.0.0.1:{port}",
                        "--token", TOKEN], input=lines, capture_output=True, text=True, timeout=60, cwd=root)
    assert p.returncode == 0, p.stderr
    out = [json.loads(x) for x in p.stdout.splitlines()]
    assert [o.get("id") for o in out] == [1, 2, 3, None]
    assert out[0]["result"]["protocolVersion"] == "2025-06-18"
    assert len(out[1]["result"]["tools"]) >= 9
    assert out[2]["result"]["structuredContent"]["kept"] == ["GSE194329"]
    assert out[3]["error"]["code"] == -32700
    assert "calling the interface" in p.stderr
    # the page's basket has it at once
    s, conv = client.get("/api/console/conversations/agents")
    got = [d for d in conv["basket"] if d["id"] == "GSE194329"]
    assert got and "mcp" in got[0]["sources"]                              # who brought it is kept
    # a wrong token is a tool error the model reads, not a crash
    out, err = _talk(["--connect", f"http://127.0.0.1:{port}", "--token", "wrong"],
                     HELLO + [{"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                               "params": {"name": "list_kept_datasets", "arguments": {}}}])
    assert out[2]["result"]["isError"] is True and "not signed in" in out[2]["result"]["content"][0]["text"]


def test_geminga_ui_mcp_on_its_own(tmp_path):
    home = tmp_path / "home"
    out, err = _talk([], HELLO + [{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "keep_datasets", "arguments": {"datasets": [{"accession": "PRJNA994130", "assay": "Visium"}]}}}],
        env={"GEMINGA_UI_HOME": str(home), "GEMINGA_JOURNAL": str(tmp_path / "j.jsonl")})
    assert out[2]["result"]["structuredContent"]["kept"] == ["PRJNA994130"], err
    saved = json.loads((home / "console" / "conversations" / "agents.json").read_text())
    assert [d["id"] for d in saved["basket"]] == ["PRJNA994130"] and saved["basket"][0]["sources"] == ["mcp"]
