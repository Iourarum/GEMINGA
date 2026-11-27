"""The Console end to end against model endpoints played back here (tests/fakemodels.py): the key
stays off the page, answers stream on the bus, tool calls run and their results go back to the
model in each API's own shape, the basket fills from what both sides say, a model without tools
is answered without them, a pasted chat or an export is read in, the archives are asked (through a
fake fetch), and the basket goes to topics, a CSV and the Inventory. Then the tools over plain
HTTP, and the OpenAPI document that describes them."""
from __future__ import annotations

import csv
import io
import json
import os
import stat
import threading
import time
import urllib.request
import zipfile

import pytest

from conftest import TOKEN
from fakemodels import FakeModel


class Events:
    """The server's event stream, kept in a list (topic console only)."""

    def __init__(self, base):
        req = urllib.request.Request(base + "/api/events", headers={"Authorization": f"Bearer {TOKEN}"})
        self.resp = urllib.request.urlopen(req, timeout=30)
        self.items: list = []
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        topic = None
        try:
            for raw in self.resp:
                line = raw.decode().rstrip("\n")
                if line.startswith("event: "):
                    topic = line[7:]
                elif line.startswith("data: ") and topic == "console":
                    self.items.append(json.loads(line[6:]))
        except Exception:
            pass

    def of(self, cid, typ=None):
        return [e for e in self.items if e.get("cid") == cid and (typ is None or e.get("type") == typ)]

    def close(self):
        try:
            self.resp.close()
        except Exception:
            pass


@pytest.fixture()
def events(client):
    ev = Events(client.base)
    time.sleep(0.2)
    yield ev
    ev.close()


def _model(client, fake, **kw):
    s, r = client.put("/api/console/model", {"preset": "custom", "protocol": fake.protocol,
                                             "base_url": fake.base_url, "model": "fake-1", **kw})
    assert s == 200, r
    return r


def _answer(client, cid, text):
    s, r = client.post(f"/api/console/conversations/{cid}/messages", {"text": text})
    assert s == 200, r
    return client.wait(r["job"])


def test_the_key_is_kept_off_the_page_and_the_endpoint_answers(client, server):
    fake = FakeModel()
    try:
        r = _model(client, fake, key="sk-test-secret-abcdef123456")
        assert r["key_set"] and r["key_hint"] == "…3456" and r["key_source"] == "kept by the interface"
        for path in ("/api/console", "/api/settings", "/api/system"):
            s, page = client.get(path)
            assert "sk-test-secret" not in json.dumps(page), path
        from geminga_ui.settings import ui_home
        keys = os.path.join(ui_home(), "console", "keys.json")
        assert stat.S_IMODE(os.stat(keys).st_mode) == 0o600
        s, t = client.post("/api/console/model/test")
        assert t["ok"] and t["models"] == ["fake-1", "fake-2"] and t["has_model"] is True
        assert fake.headers[-1]["Authorization"] == "Bearer sk-test-secret-abcdef123456"
        # an environment variable named for the key comes first
        os.environ["GEMINGA_TEST_KEY"] = "sk-from-the-environment-0000"
        try:
            r = _model(client, fake, key_env="GEMINGA_TEST_KEY")
            assert r["key_source"] == "environment variable GEMINGA_TEST_KEY"
            client.post("/api/console/model/test")
            assert fake.headers[-1]["Authorization"] == "Bearer sk-from-the-environment-0000"
        finally:
            del os.environ["GEMINGA_TEST_KEY"]
        # bad settings are refused, and the settings route will not take them either
        s, r = client.put("/api/console/model", {"base_url": "file:///etc/passwd"})
        assert s == 400
        s, r = client.put("/api/settings", {"console_base_url": "http://evil"})
        assert s == 400 and "PUT /api/console/model" in r["error"]
    finally:
        fake.close()


def test_an_openai_compatible_answer_streams_and_its_tool_calls_run(client, events):
    final = ("Two more to consider:\n\n| Study | Accession | Assay |\n|---|---|---|\n"
             "| Ravi et al. 2022, human glioblastoma | GSE194329 | Visium |\n"
             "| Ren et al. 2023, glioblastoma sections | PRJNA994130 | Visium |\n")
    fake = FakeModel("openai", [
        {"text": "Let me keep the one I am sure of.",
         "tools": [{"name": "keep_datasets", "arguments": {"datasets": [
             {"accession": "GSE131928", "title": "Neftel et al. glioblastoma states", "organism": "human",
              "assay": "Smart-seq2", "disease": "glioblastoma", "n_cells": 24131}]}}]},
        {"text": final}])
    try:
        _model(client, fake, key="sk-openai-test-key-0001")
        s, c = client.post("/api/console/conversations", {})
        cid = c["id"]
        j = _answer(client, cid, "Visium or single-cell datasets of glioblastoma? I know of GSE194329.")
        assert j["state"] == "done", j
        s, conv = client.get(f"/api/console/conversations/{cid}")
        roles = [m["role"] for m in conv["messages"]]
        assert roles == ["user", "assistant", "tool", "assistant"]
        call = conv["messages"][1]["tool_calls"][0]
        assert call["name"] == "keep_datasets" and call["arguments"]["datasets"][0]["accession"] == "GSE131928"
        assert json.loads(conv["messages"][2]["content"])["kept"] == ["GSE131928"]
        assert conv["messages"][3]["content"] == final
        basket = {d["id"]: d for d in conv["basket"]}
        assert set(basket) == {"GSE194329", "GSE131928", "PRJNA994130"}
        assert basket["GSE194329"]["sources"] == ["you", "model"]          # you named it, then the model did
        kept = basket["GSE131928"]
        assert kept["organism"] == ["Homo sapiens"] and kept["n_cells"] == 24131
        assert kept["assay"] == ["scRNA-seq"] and kept["platform"] == ["Smart-seq2"]      # harmonised, as from a chat
        assert basket["PRJNA994130"]["sources"] == ["model"] and basket["PRJNA994130"]["assay"] == ["Visium"]
        assert conv["title"].startswith("Visium or single-cell datasets")
        # what the model was sent: the tools, then the tool's result tied to its call
        first, second = fake.requests
        assert {t["function"]["name"] for t in first["tools"]} >= {"keep_datasets", "find_datasets", "check_accessions"}
        assert first["stream"] is True and first["messages"][0]["role"] == "system"
        tool_msg = [m for m in second["messages"] if m["role"] == "tool"][0]
        assert tool_msg["tool_call_id"] == "call_0"
        asst = [m for m in second["messages"] if m["role"] == "assistant"][0]
        assert asst["tool_calls"][0]["function"]["name"] == "keep_datasets"
        # the page saw it stream
        deltas = "".join(e["text"] for e in events.of(cid, "delta"))
        assert deltas == "Let me keep the one I am sure of." + final
        assert events.of(cid, "tool")[0]["name"] == "keep_datasets" and events.of(cid, "done")
    finally:
        fake.close()


def test_an_anthropic_answer_with_tool_use(client):
    fake = FakeModel("anthropic", [
        {"text": "Checking what is here first.", "tools": [{"name": "list_kept_datasets", "arguments": {}}]},
        {"text": "Nothing yet. Try **Greenwald et al. 2024**, Visium of human glioblastoma, GSE237183."}])
    try:
        _model(client, fake, key="sk-ant-test-key-000000001")
        s, c = client.post("/api/console/conversations", {"title": "Claude"})
        j = _answer(client, c["id"], "What have I kept?")
        assert j["state"] == "done", j
        s, conv = client.get(f"/api/console/conversations/{c['id']}")
        assert [m["role"] for m in conv["messages"]] == ["user", "assistant", "tool", "assistant"]
        assert conv["title"] == "Claude"
        assert [d["id"] for d in conv["basket"]] == ["GSE237183"]
        h = {k.lower(): v for k, v in fake.headers[0].items()}          # header names are case-blind
        assert h["x-api-key"] == "sk-ant-test-key-000000001" and h["anthropic-version"] == "2023-06-01"
        first, second = fake.requests
        assert first["system"].startswith("You are the assistant inside GEMINGA")
        assert {t["name"] for t in first["tools"]} >= {"keep_datasets"} and "input_schema" in first["tools"][0]
        # the tool's result went back as a tool_result block in a user message, after the tool_use
        assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
        uses = [b for b in second["messages"][1]["content"] if b["type"] == "tool_use"]
        results = second["messages"][2]["content"]
        assert uses[0]["id"] == "toolu_0" and results[0]["type"] == "tool_result"
        assert results[0]["tool_use_id"] == "toolu_0"
    finally:
        fake.close()


def test_a_model_without_tools_is_answered_without_them(client):
    fake = FakeModel("openai", [{"text": "No tools here. GSE84465 is a classic."}], refuse_tools=True)
    try:
        _model(client, fake)
        s, c = client.post("/api/console/conversations", {})
        j = _answer(client, c["id"], "single-cell glioblastoma?")
        assert j["state"] == "done", j
        s, conv = client.get(f"/api/console/conversations/{c['id']}")
        kinds = [(m["role"], m.get("kind")) for m in conv["messages"]]
        assert ("notice", "limit") in kinds and conv["messages"][-1]["content"].startswith("No tools here")
        assert "tools" in fake.requests[0] and "tools" not in fake.requests[1]
        assert [d["id"] for d in conv["basket"]] == ["GSE84465"]
    finally:
        fake.close()


def test_a_model_that_cannot_be_reached_says_so(client):
    import socket
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    s, r = client.put("/api/console/model", {"preset": "custom", "protocol": "openai",
                                             "base_url": f"http://127.0.0.1:{port}/v1", "model": "nothing"})
    s, c = client.post("/api/console/conversations", {})
    j = _answer(client, c["id"], "hello")
    assert j["state"] == "failed" and "cannot reach" in j["error"]
    s, conv = client.get(f"/api/console/conversations/{c['id']}")
    assert conv["messages"][-1]["kind"] == "error" and not conv["busy"]
    s, t = client.post("/api/console/model/test")
    assert t["ok"] is False and "cannot reach" in t["error"]


def test_stopping_an_answer(client):
    fake = FakeModel("openai", [{"text": "word " * 200}], delay=0.02)
    try:
        _model(client, fake)
        s, c = client.post("/api/console/conversations", {})
        s, r = client.post(f"/api/console/conversations/{c['id']}/messages", {"text": "talk"})
        time.sleep(0.4)
        s, st = client.post(f"/api/console/conversations/{c['id']}/stop")
        assert st["stopped"]
        client.wait(r["job"])
        s, conv = client.get(f"/api/console/conversations/{c['id']}")
        last = [m for m in conv["messages"] if m["role"] == "assistant"][-1]
        assert last["finish"] == "stopped" and 0 < len(last["content"]) < len("word " * 200)
        assert conv["messages"][-1]["content"] == "Stopped."
    finally:
        fake.close()


CLAUDE_EXPORT = [
    {"uuid": "1", "name": "Glioblastoma datasets", "chat_messages": [
        {"sender": "human", "text": "Glioblastoma Visium datasets?"},
        {"sender": "assistant", "text": "1. **Ravi et al. 2022** — Visium of human glioblastoma, GSE194329.\n"
                                        "2. **Ren et al. 2023** — Visium of glioblastoma, PRJNA994130."}]},
    {"uuid": "2", "name": "Kidney", "chat_messages": [
        {"sender": "human", "text": "mouse kidney single-cell?"},
        {"sender": "assistant", "text": "Try E-MTAB-8410 (mouse kidney, 10x Chromium)."}]},
]


def test_pasted_chats_and_exports_fill_the_basket(client, server):
    s, c = client.post("/api/console/conversations", {"title": "Imports"})
    cid = c["id"]
    s, r = client.post(f"/api/console/conversations/{cid}/harvest",
                       {"text": "You said: datasets?\n\nClaude: GSE131928 (Neftel 2019, Smart-seq2, human glioblastoma)."})
    assert s == 200 and r["picked"] == ["GSE131928"] and r["turns"] == 2
    # an export of two conversations: listed first, then read as chosen
    s, r = client.post(f"/api/console/conversations/{cid}/harvest", {"text": json.dumps(CLAUDE_EXPORT), "name": "x.json"})
    assert [x["title"] for x in r["choose"]] == ["Glioblastoma datasets", "Kidney"]
    assert [x["datasets"] for x in r["choose"]] == [2, 1]
    s, r = client.post(f"/api/console/conversations/{cid}/harvest", {"text": json.dumps(CLAUDE_EXPORT), "chats": [1]})
    assert r["picked"] == ["E-MTAB-8410"]
    # the same export zipped, sent as the file itself
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("data-2026/conversations.json", json.dumps(CLAUDE_EXPORT))
    req = urllib.request.Request(client.base + f"/api/console/conversations/{cid}/harvest?name=claude.zip&chats=all",
                                 data=buf.getvalue(), method="POST",
                                 headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/zip"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        r = json.loads(resp.read())
    assert sorted(r["picked"]) == ["E-MTAB-8410", "GSE194329", "PRJNA994130"] and r["format"] == "claude"
    s, conv = client.get(f"/api/console/conversations/{cid}")
    basket = {d["id"]: d for d in conv["basket"]}
    assert set(basket) == {"GSE131928", "E-MTAB-8410", "GSE194329", "PRJNA994130"}
    assert basket["E-MTAB-8410"]["sources"] == ["pasted", "file"] and basket["E-MTAB-8410"]["mentions"] == 2
    assert [m["kind"] for m in conv["messages"]] == ["harvest"] * 3
    # nothing the incoming file was written to is left behind
    from geminga_ui.settings import ui_home
    assert not os.listdir(os.path.join(ui_home(), "console", "incoming"))
    s, r = client.post(f"/api/console/conversations/{cid}/basket/remove", {"ids": ["GSE194329"]})
    assert r["removed"] == 1 and r["conversation"]["datasets"] == 3


GEO = """^SERIES = GSE131928
!Series_title = An integrative model of cellular states, plasticity and genetics for glioblastoma
!Series_summary = Glioblastoma single-cell RNA-seq with Smart-seq2.
!Series_sample_taxid = 9606
!Series_sample_id = GSM1
"""


def test_the_basket_is_checked_grouped_and_sent_to_the_inventory(client, server):
    from geminga_ui.console import console_of
    s, c = client.post("/api/console/conversations", {"title": "Check me"})
    cid = c["id"]
    client.post(f"/api/console/conversations/{cid}/harvest", {"text": (
        "Assistant:\n1. **Neftel et al. 2019** — Smart-seq2 single-cell RNA-seq of human glioblastoma, GSE131928.\n"
        "2. **Made up 2025** — Visium of human glioblastoma, GSE999999.\n"
        "3. **ISBI 2015** — FLAIR MRI scans with MS lesion segmentation, white matter, syn5600823.\n")})

    def fetch(url, headers):
        if "acc=GSE131928" in url:
            return 200, GEO
        if "acc=GSE999999" in url:
            return 200, 'Could not find a public or private accession "GSE999999"'
        return 404, ""

    job = console_of(server.session).check(cid, fetch=fetch)
    j = client.wait(job.summary())
    assert j["state"] == "done" and j["result"]["states"] == {"found": 1, "missing": 1, "unknown": 1}
    s, conv = client.get(f"/api/console/conversations/{cid}")
    st = {d["id"]: (d["check"] or {}).get("state") for d in conv["basket"]}
    assert st == {"GSE131928": "found", "GSE999999": "missing", "syn5600823": "unknown"}
    found = [d for d in conv["basket"] if d["id"] == "GSE131928"][0]["check"]
    assert found["title"].startswith("An integrative model") and found["organism"] == ["Homo sapiens"]
    assert conv["found"] == 1
    # topics and keywords
    s, t = client.get(f"/api/console/conversations/{cid}/topics")
    assert s == 200 and t["n_topics"] >= 1 and len(t["leads"]) == 3
    # the CSV
    s, data, h = client.call("GET", f"/api/console/conversations/{cid}/sheet.csv", raw=True)
    assert s == 200 and "check-me.csv" in h["Content-Disposition"]
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    assert [r["id"] for r in rows] == ["GSE131928", "GSE999999", "syn5600823"]
    assert [r["check"] for r in rows] == ["found", "missing", "unknown"] and rows[0]["archive_title"]
    # to the Inventory: a sheet among its uploads, which its describe step reads
    s, r = client.post(f"/api/console/conversations/{cid}/inventory")
    assert s == 200 and r["name"].endswith("-console-check-me.csv")
    s, up = client.get("/api/inventory/uploads")
    assert r["path"] in [u["path"] for u in up["uploads"]]
    s, d = client.post("/api/inventory/describe", {"path": r["path"]})
    j = client.wait(d["job"])
    assert j["state"] == "done", j
    s, inv = client.get("/api/inventory")
    accs = " ".join(str(p.get("accession") or p.get("accessions") or "") for p in inv["pieces"])
    assert "GSE131928" in accs and "syn5600823" in accs


def test_the_tools_over_plain_http_and_the_openapi_document(client):
    s, r = client.get("/api/tools")
    names = [t["name"] for t in r["tools"]]
    assert names[:2] == ["find_datasets", "look_inside"] and "check_accessions" in names
    s, r = client.get("/api/tools?style=openai")
    assert r["tools"][0]["type"] == "function"
    # a script with the token and no browser header may call a tool
    req = urllib.request.Request(client.base + "/api/tools/pick_up_datasets", method="POST",
                                 data=json.dumps({"text": "Use GSE84465 (Darmanis 2017, glioblastoma, Smart-seq2)."}).encode(),
                                 headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        r = json.loads(resp.read())
    assert r["n"] == 1 and r["kept"] == ["GSE84465"] and r["conversation"] == "agents"
    s, k = client.post("/api/tools/keep_datasets", {"datasets": [{"accession": "PRJNA994130", "title": "Ren 2023",
                                                                  "organism": "Homo sapiens", "assay": "Visium"}]})
    assert s == 200 and k["kept"] == ["PRJNA994130"]
    s, lst = client.post("/api/tools/list_kept_datasets", {})
    ids = [d["id"] for d in lst["datasets"]]
    assert "GSE84465" in ids and "PRJNA994130" in ids
    s, conv = client.get("/api/console/conversations/agents")
    mine = [d for d in conv["basket"] if d["id"] == "GSE84465"][0]
    assert conv["title"] == "From agents" and "http" in mine["sources"]
    s, f = client.post("/api/tools/find_datasets", {"query": "chip"})
    assert s == 200 and any("chip" in (x.get("title") or "") for x in f["found"])
    s, o = client.post("/api/tools/list_open_datasets", {})
    assert s == 200 and o["ceiling_bytes"] > 0
    # mistakes are said plainly
    assert client.post("/api/tools/no_such_tool", {})[0] == 404
    s, e = client.post("/api/tools/keep_datasets", {"datasets": [], "colour": "red"})
    assert s == 400 and "colour" in e["error"]
    s, e = client.post("/api/tools/look_inside", {})
    assert s == 400 and "target" in e["error"]
    # the OpenAPI document
    s, doc = client.get("/api/openapi.json")
    assert doc["openapi"] == "3.1.0" and "/api/tools/keep_datasets" in doc["paths"]
    assert doc["servers"][0]["url"].startswith("http://127.0.0.1:")
    op = doc["paths"]["/api/tools/check_accessions"]["post"]
    assert op["operationId"] == "check_accessions" and op["requestBody"]["content"]["application/json"]["schema"]["required"] == ["accessions"]


def test_a_key_goes_to_the_system_keychain_when_there_is_one(client, monkeypatch):
    import sys
    import types
    store = {}

    class Backend:                                         # what `keyring.get_keyring()` returns
        pass

    kr = types.ModuleType("keyring")
    kr.get_keyring = lambda: Backend()
    kr.set_password = lambda svc, slot, key: store.__setitem__((svc, slot), key)
    kr.get_password = lambda svc, slot: store.get((svc, slot))

    def delete(svc, slot):
        store.pop((svc, slot))
    kr.delete_password = delete
    monkeypatch.setitem(sys.modules, "keyring", kr)
    fake = FakeModel()
    try:
        r = _model(client, fake, key="sk-in-the-keychain-000000099")
        assert r["key_source"] == "the system keychain" and r["key_hint"] == "…0099"
        assert list(store.values()) == ["sk-in-the-keychain-000000099"]
        from geminga_ui.settings import ui_home
        kept = json.load(open(os.path.join(ui_home(), "console", "keys.json")))
        assert "sk-in-the-keychain" not in json.dumps(kept)          # one copy, in the keychain
        client.post("/api/console/model/test")
        assert fake.headers[-1]["Authorization"] == "Bearer sk-in-the-keychain-000000099"
        r = _model(client, fake, key="")                              # forget it
        assert not store and r["key_source"] == ""
        monkeypatch.setenv("GEMINGA_UI_KEYRING", "0")                 # turned off: the file again
        r = _model(client, fake, key="sk-in-the-file-0000000000077")
        assert r["key_source"] == "kept by the interface" and not store
    finally:
        fake.close()


def test_check_model_exercises_list_stream_tool_call_and_result(client, server):
    import io as _io
    from geminga_ui.console import check_model
    call = {"name": "keep_datasets", "arguments": {"datasets": [{"accession": "GSE131928", "organism": "human"}]}}
    for proto in ("openai", "anthropic"):
        fake = FakeModel(proto, [{"text": "ready"}, {"text": "", "tools": [call]}, {"text": "done"}])
        try:
            _model(client, fake)
            out = _io.StringIO()
            assert check_model(server.session.settings, out) == 0, out.getvalue()
            assert out.getvalue().count("ok ") == 4 and "keep_datasets(GSE131928)" in out.getvalue()
        finally:
            fake.close()
    fake = FakeModel("openai", [{"text": "ready"}, {"text": "I cannot use tools."}])
    try:
        _model(client, fake)
        out = _io.StringIO()
        assert check_model(server.session.settings, out) == 1 and "no tool call came back" in out.getvalue()
    finally:
        fake.close()
