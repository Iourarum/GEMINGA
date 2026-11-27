"""Arrow Flight for agents: the token is required, every tool is an action, a basket comes back as
an Arrow table with list columns, a table of datasets can be put into a basket, and topics and
conversations are tables too."""
from __future__ import annotations

import pytest

pa = pytest.importorskip("pyarrow")
fl = pytest.importorskip("pyarrow.flight")

from conftest import TOKEN  # noqa: E402


@pytest.fixture(scope="module")
def flight(server):
    from geminga_ui.flight import serve_flight
    svc = serve_flight(server.session, "127.0.0.1", 0, token=TOKEN)
    yield svc
    svc.shutdown()


@pytest.fixture()
def agent(flight):
    from geminga_ui.flight import connect
    a = connect(flight.location_uri, TOKEN)
    yield a
    a.close()


def test_without_the_token_nothing_is_answered(flight):
    from geminga_ui.flight import connect
    for tok in ("", "wrong-token"):
        a = connect(flight.location_uri, tok)
        with pytest.raises(fl.FlightUnauthenticatedError):
            a.actions()
        a.close()


def test_tools_are_actions(agent):
    names = [n for n, _ in agent.actions()]
    assert {"find_datasets", "keep_datasets", "pick_up_datasets", "check_accessions", "health", "harvest"} <= set(names)
    h = agent.call("health")
    assert h["ok"] and h["geminga_ui"]
    r = agent.call("pick_up_datasets", text="Assistant: Smart-seq2 of human glioblastoma, GSE131928, 24,000 cells.")
    assert r["kept"] == ["GSE131928"] and r["conversation"] == "agents"
    with pytest.raises(pa.ArrowInvalid, match="needs text"):
        agent.call("pick_up_datasets")
    with pytest.raises(pa.ArrowInvalid, match="no tool"):
        agent.call("no_such_tool")


def test_a_basket_is_a_table_and_a_table_goes_into_a_basket(agent, client):
    s, c = client.post("/api/console/conversations", {"title": "Flight"})
    cid = c["id"]
    put = pa.table({"accession": ["GSE194329", "PRJNA994130", "E-MTAB-8410"],
                    "title": ["Ravi 2022", "Ren 2023", "Mouse kidney atlas"],
                    "organism": [["Homo sapiens"], ["human"], ["mouse"]],
                    "assay": ["Visium", "Visium", "10x Chromium scRNA-seq"],
                    "n_cells": pa.array([None, None, 41000], pa.int64())})
    r = agent.put_leads(put, cid)
    assert r == {"kept": ["GSE194329", "PRJNA994130", "E-MTAB-8410"], "conversation": cid}
    t = agent.table(f"leads/{cid}")
    assert t.num_rows == 3 and t.column("id").to_pylist() == ["GSE194329", "PRJNA994130", "E-MTAB-8410"]
    assert t.schema.field("organism").type == pa.list_(pa.string())
    assert t.column("organism").to_pylist() == [["Homo sapiens"], ["Homo sapiens"], ["Mus musculus"]]
    assert t.column("n_cells").to_pylist() == [None, None, 41000]
    assert t.column("sources").to_pylist() == [["flight"]] * 3
    # the page sees the same basket
    s, conv = client.get(f"/api/console/conversations/{cid}")
    assert [d["id"] for d in conv["basket"]] == ["GSE194329", "PRJNA994130", "E-MTAB-8410"]
    # topics, conversations, tools and open datasets are tables too
    top = agent.table(f"topics/{cid}")
    assert top.num_rows >= 1 and sum(top.column("share").to_pylist()) == pytest.approx(1.0)
    convs = agent.table("conversations")
    assert cid in convs.column("id").to_pylist()
    tools = agent.table("tools")
    assert "keep_datasets" in tools.column("name").to_pylist()
    assert agent.table("datasets").schema.names[:3] == ["id", "name", "kind"]
    names = agent.tables()
    assert {"conversations", "datasets", "tools", f"leads/{cid}"} <= set(names)
    with pytest.raises(fl.FlightServerError, match="no table"):
        agent.table("nothing/here")
    with pytest.raises(fl.FlightServerError, match="needs an accession"):
        agent.put_leads(pa.table({"title": ["no accession"]}), cid)
