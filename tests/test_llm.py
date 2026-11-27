"""The tools for language models: confined, small, and never raising."""
import io
import json
import os

import pytest

import geminga as g
from geminga.llm import TOOLS, ToolBox, _check, serve_mcp

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402


@pytest.fixture()
def lab(tmp_path):
    root = tmp_path / "lab"
    (root / "GSE131928" / "sub").mkdir(parents=True)
    pq.write_table(pa.table({"x": [float(i) for i in range(500)], "gene": ["Gfap"] * 500,
                             **{f"c{i}": list(range(500)) for i in range(80)}}),
                   str(root / "GSE131928" / "tx.parquet"))
    (root / "GSE131928" / "sub" / "calls.vcf").write_text(
        "##fileformat=VCFv4.2\n##reference=GRCh38\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + "".join(f"chr1\t{i}\t.\tA\tT\t.\t.\t.\n" for i in range(1, 200)))
    (root / "README.md").write_text("Glioma pilot.\nSecond line.\n")
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "keys.csv").write_text("token\nabc\n")
    os.symlink(str(secret), str(root / "way_out"))
    box = ToolBox([str(root)], allow_write=True, catalog=str(tmp_path / "c.jsonl"),
                  journal=str(tmp_path / "j.jsonl"))
    return root, secret, box


def test_every_shape_an_api_takes_describes_the_same_tools(lab):
    _root, _secret, box = lab
    o, a, m, j = (box.tools(f) for f in ("openai", "anthropic", "mcp", "json"))
    names = [t["function"]["name"] for t in o]
    assert names == [t["name"] for t in a] == [t["name"] for t in m] == box.names()
    assert all(t["type"] == "function" and t["function"]["parameters"]["type"] == "object" for t in o)
    assert a[0]["input_schema"] == o[0]["function"]["parameters"] == m[0]["inputSchema"]
    # a model is told nothing of a tool it may not call
    ro = ToolBox([str(_root)])
    assert not {"write_note", "catalog_annotate", "catalog_scan", "look_up_accessions"} & set(ro.names())
    assert "look_up_accessions" in ToolBox([str(_root)], allow_network=True).names()
    assert "cannot check accessions" in ro.system_prompt() and str(_root) in ro.system_prompt()
    assert "write_note" not in ro.system_prompt() and "write_note" in box.system_prompt()
    assert ro.call("write_note", {"dataset": "x", "text": "y"})["error"].endswith("read-only")
    for t in TOOLS:                                     # every schema is closed and typed
        assert t.parameters["additionalProperties"] is False and len(t.description) > 60


def test_a_model_cannot_leave_the_allowed_folders(lab):
    root, secret, box = lab
    for path in (str(secret / "keys.csv"), "../secret/keys.csv", "way_out/keys.csv",
                 str(root / "way_out" / "keys.csv"), "/etc/passwd", "~/.ssh/id_rsa"):
        for tool in ("describe_file", "peek"):
            r = box.call(tool, {"path": path})
            assert "outside the allowed folders" in r["error"], (tool, path, r)
            assert "abc" not in json.dumps(r)
    r = box.call("list_datasets", {"folder": str(secret)})
    assert "outside" in r["error"]
    r = box.call("list_datasets", {})                   # the link out is never followed
    assert all("secret" not in d["path"] and "way_out" not in d["path"] for d in r["datasets"])
    assert "URLs" in box.call("describe_file", {"path": "https://example.org/x.h5ad"})["error"]


def test_answers_are_small_and_say_what_was_left_out(lab):
    root, _secret, box = lab
    r = box.call("list_datasets", {"limit": 1})
    assert r["shown"] == 1 and r["not_shown"] == 1 and "narrow" in r["hint"]
    assert r["datasets"][0]["holds"]
    d = box.call("describe_file", {"path": "GSE131928/tx.parquet", "columns": 5})
    cols = d["fields"]["columns"]
    assert len(cols) == 6 and cols["…"] == "77 more" and d["shape"]["rows"] == 500
    assert d["accessions"] == ["GSE131928"] and d["holds"].startswith("500 rows")
    p = box.call("peek", {"path": "GSE131928/tx.parquet", "n": 50})
    assert len(p["rows"]) == 50 and len(p["columns"]) * 50 <= 600 and p["all_columns"] == 82
    assert "columns" in p["hint"] and p["total_rows"] == 500
    p = box.call("peek", {"path": "GSE131928/tx.parquet", "n": "3", "columns": ["gene", "c79"]})
    assert p["rows"] == [{"gene": "Gfap", "c79": i} for i in range(3)]      # "3" as text is taken
    v = box.call("peek", {"path": "GSE131928/sub/calls.vcf", "n": 2})
    assert v["header_comments"][0] == "##fileformat=VCFv4.2" and len(v["lines"]) == 3
    assert box.call("peek", {"path": "README.md"})["lines"][0] == "Glioma pilot."
    small = ToolBox([str(root)], max_chars=300)
    text = small.call_json("peek", {"path": "GSE131928/tx.parquet", "n": 50})
    assert len(text) < 420 and "cut: the answer was" in text


def test_a_failure_is_an_answer_with_advice(lab):
    _root, _secret, box = lab
    r = box.call("describe_file", {"path": "GSE131928/tx.parq"})
    assert "does not exist" in r["error"] and "tx.parquet" in r["hint"]
    assert box.call("describe_file", {"pth": "x"})["error"] == "missing argument 'path'"
    r = box.call("describe_file", {"path": "README.md", "colums": 3})
    assert "unknown argument 'colums'" in r["error"] and "columns" in r["error"]
    assert "at most 50" in box.call("peek", {"path": "README.md", "n": 500})["error"]
    assert "not JSON" in box.call("peek", "{path: x")["error"]
    assert "no such tool" in box.call("rm_rf", {})["error"]
    r = box.call("catalog_annotate", {"dataset": "GSE131928/tx.parquet", "facets": {"colour": "red"}})
    assert "unknown facet" in r["error"] and "organism" in r["hint"]
    r = box.call("write_note", {"dataset": "GSE131928/tx.parquet", "text": "x", "about_record": "nope"})
    assert "no journal record" in r["error"]
    assert _check({"properties": {"n": {"type": "integer"}}}, {"n": True}) == "n must be an integer"


def test_a_model_can_catalog_note_and_find_its_way_back(lab):
    root, _secret, box = lab
    r = box.call("catalog_scan", {"folder": str(root), "project": "pilot"})
    assert r["added"] == 2 and r["kinds"] == {"parquet": 1, "vcf": 1}
    r = box.call("catalog_annotate", {"dataset": "tx", "facets": {"tissue": "cortex"}, "tags": ["qc"]})
    assert r["entry"]["facets"]["tissue"] == "cortex" and r["entry"]["projects"] == ["pilot"]
    r = box.call("catalog_search", {"facets": {"tissue": "cort"}, "project": "pilot"})
    assert r["n"] == 1 and r["datasets"][0]["key"] == "tx" and r["datasets"][0]["accessions"] == ["GSE131928"]
    assert "nothing matches" in box.call("catalog_search", {"query": "zebrafish"})["hint"]
    n = box.call("write_note", {"dataset": "tx", "text": "rows 0-40 look clean", "window": [0, 40],
                                "project": "pilot"})
    assert n["written"] and n["project"] == "pilot"
    box.call("write_note", {"dataset": "GSE131928/tx.parquet", "text": "about that note",
                            "about_record": n["id"]})
    t = box.call("dataset_trail", {"dataset": "tx"})
    assert t["records"] == 2 and t["projects"] == ["pilot"]
    assert t["places"][0]["where"] == "rows 0–40" and len(t["places"][0]["notes"]) == 2
    j = box.call("journal_search", {"project": "pilot", "op": "note", "limit": 1})
    assert j["n"] == 2 and len(j["records"]) == 1 and "older records" in j["hint"]
    assert box.call("dataset_trail", {"dataset": "calls"})["records"] == 0
    d = box.call("describe_file", {"path": "tx"})          # a catalog key works as a path
    assert d["catalog"]["facets"]["tissue"] == "cortex"
    assert box.call("datasets_in_text", {"text": "see GSE131928 (human glioblastoma)"})["n"] == 1


def test_the_glue_for_both_apis_and_the_whole_loop(lab):
    _root, _secret, box = lab
    m = box.answer_openai({"id": "call_1", "function": {"name": "peek", "arguments": '{"path": "README.md"}'}})
    assert m["role"] == "tool" and m["tool_call_id"] == "call_1" and "Glioma pilot." in m["content"]
    b = box.answer_anthropic({"type": "tool_use", "id": "tu_1", "name": "peek", "input": {"path": "nope"}})
    assert b["type"] == "tool_result" and b["tool_use_id"] == "tu_1" and b["is_error"]
    # a played-back model: asks for a tool, then answers
    turns = iter([
        {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "list_datasets", "arguments": "{}"}}]}}]},
        {"choices": [{"message": {"role": "assistant", "content": "Two datasets."}}]}])
    seen = []
    msgs = box.run(lambda messages, tools: (seen.append((len(messages), len(tools))), next(turns))[1],
                   [{"role": "user", "content": "what is here?"}])
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert "tx.parquet" in msgs[2]["content"] and msgs[-1]["content"] == "Two datasets."
    assert seen == [(1, len(box.names())), (3, len(box.names()))]
    turns = iter([{"content": [{"type": "tool_use", "id": "t", "name": "peek", "input": {"path": "README.md"}}]},
                  {"content": [{"type": "text", "text": "done"}]}])
    msgs = box.run(lambda messages, tools: next(turns), [{"role": "user", "content": "?"}], api="anthropic")
    assert msgs[2]["content"][0]["type"] == "tool_result" and msgs[-1]["content"][0]["text"] == "done"


def test_mcp_over_stdio(lab):
    _root, _secret, box = lab
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
             {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "peek", "arguments": {"path": "README.md"}}},
             {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "peek", "arguments": {"path": "/etc/passwd"}}},
             {"jsonrpc": "2.0", "id": 5, "method": "nope"}]
    out = io.StringIO()
    serve_mcp(box, io.StringIO("\n".join(json.dumps(x) for x in lines) + "\nnot json\n"), out)
    r = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [x.get("id") for x in r] == [1, 2, 3, 4, 5, None]              # the notification got no reply
    assert r[0]["result"]["protocolVersion"] == "2025-06-18" and "instructions" in r[0]["result"]
    assert [t["name"] for t in r[1]["result"]["tools"]] == box.names()
    assert r[1]["result"]["tools"][0]["annotations"]["readOnlyHint"] is True
    assert r[2]["result"]["isError"] is False and "Glioma pilot." in r[2]["result"]["content"][0]["text"]
    assert r[3]["result"]["isError"] is True and r[4]["error"]["code"] == -32601 and r[5]["error"]["code"] == -32700


def test_the_module_level_box_follows_the_environment(tmp_path, monkeypatch):
    (tmp_path / "a.csv").write_text("x,y\n1,2\n")
    monkeypatch.setenv("GEMINGA_ROOTS", str(tmp_path))
    monkeypatch.setattr(g.llm, "_DEFAULT", None)
    assert g.llm.call("peek", {"path": "a.csv"})["columns"] == ["x", "y"]
    assert g.llm.tools("anthropic")[0]["name"] == "list_datasets" and str(tmp_path) in g.llm.system_prompt()
    monkeypatch.setattr(g.llm, "_DEFAULT", None)


def test_every_snippet_in_llms_txt_runs(tmp_path, monkeypatch):
    """llms.txt is what a model learns the API from. A snippet that does not run teaches a
    model to write code that does not run, so every Python block in it is executed here."""
    import re
    h5py = pytest.importorskip("h5py")
    import numpy as np
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(here, "llms.txt"), encoding="utf-8").read()
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(blocks) >= 6
    monkeypatch.chdir(tmp_path)
    pq.write_table(pa.table({"a": list(range(5000)), "b": [1.5] * 5000}), "table.parquet")
    with h5py.File("cells.h5ad", "w") as f:
        X = f.create_group("X")
        X.attrs["encoding-type"] = "csr_matrix"
        X.attrs["shape"] = np.array([20, 5])
        X["data"], X["indices"] = np.ones(20, np.float32), np.zeros(20, np.int32)
        X["indptr"] = np.arange(21, dtype=np.int64)
        for name, n in (("obs", 20), ("var", 5)):
            grp = f.create_group(name)
            grp.attrs["_index"] = "_index"
            grp.create_dataset("_index", data=np.array([f"{name}{i}".encode() for i in range(n)]))
        t = f["obs"].create_group("tissue")
        t["categories"], t["codes"] = np.array([b"cortex"]), np.zeros(20, np.int8)
        f["obs"].attrs["column-order"] = np.array(["tissue"], dtype=object)
    prev = g.use_project("")
    try:
        for i, code in enumerate(blocks):
            try:
                exec(compile(code, f"llms.txt block {i + 1}", "exec"), {"__name__": "__llms__"})
            except Exception as e:                       # say which block, in the failure
                raise AssertionError(f"llms.txt block {i + 1} failed: {type(e).__name__}: {e}\n{code}")
    finally:
        g.use_project(prev)
    for name in re.findall(r"`python -m (geminga\.\w+)", text):   # every module it names exists
        __import__(name)
    for doc in re.findall(r"\]\((docs/[\w.]+)\)", text):
        assert os.path.exists(os.path.join(here, doc)), doc
