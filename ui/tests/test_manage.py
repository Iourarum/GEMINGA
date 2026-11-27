"""Many datasets at once: slices, making room, bulk actions, the remembered list, projects,
trails and catalog setup through the API."""
import os
import time

import pytest

MB = 1 << 20


@pytest.fixture()
def many(tmp_path):
    """A session of its own with a small ceiling and 24 small tables to open."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from geminga_ui.session import Session
    from geminga_ui.settings import Settings
    data = tmp_path / "data"
    data.mkdir()
    paths = []
    for i in range(24):
        p = str(data / f"t{i:02d}.parquet")
        pq.write_table(pa.table({"a": list(range(2000)), "b": [float(i)] * 2000}), p)
        paths.append(p)

    def make(**kw):
        s = Settings()
        s.ram, s.roots, s.index_on_start = "512MB", [str(data)], False
        s.min_slice = "32MB"
        for k in ("library", "selections", "catalog"):
            setattr(s, k, str(tmp_path / f"{k}.jsonl"))
        for k, v in kw.items():
            setattr(s, k, v)
        sess = Session(s, journal=str(tmp_path / "journal.jsonl"), start_samplers=False)
        sess.state_path = lambda: str(tmp_path / "workspace.json")
        return sess

    made = []

    def factory(**kw):
        made.append(make(**kw))
        return made[-1]
    yield factory, paths
    for s in made:
        s.shutdown()
    from geminga.journal import use_journal, use_project
    use_journal(...)
    use_project(...)


def _reserved(s):
    return sum(d.cell.reserved("ram") for d in s.datasets.values())


def test_twenty_four_open_in_a_ceiling_that_held_two(many):
    factory, paths = many
    s = factory()
    cap = 512 * MB
    # one at a time, as a person clicks: the first takes half, later ones make their own room
    for p in paths[:6]:
        ds, job = s.open(p)
        s.wait(job)
        assert job.state == "done", job.error
        assert _reserved(s) <= cap
    assert len(s.residents()) == 6                 # trimming kept them all in; nothing was parked
    assert s.datasets["d1"].cell.caps["ram"] < 256 * MB      # the first gave back what it never used
    # then eighteen more in one step
    out = s.open_many(paths[6:])
    assert len(out["opened"]) == 18 and not out["failed"] and len(s.datasets) == 24
    assert _reserved(s) <= cap
    for job in list(s.jobs.jobs.values()):
        s.wait(job)
    assert all(d.state in ("open", "suspended") for d in s.datasets.values())
    # every one of them answers a read, whatever was resident before it
    for did, ds in s.datasets.items():
        r = ds.rows_window(0, 50)
        assert r["window"][:2] == [0, 50], did
        assert _reserved(s) <= cap
    assert s.workspace_summary()["open"] == 24


def test_the_longest_idle_steps_aside_and_keeps_its_place(many):
    factory, paths = many
    s = factory(auto_trim=False)                   # parking alone, so who is parked is exact
    a, ja = s.open(paths[0], ram="200MB")
    b, jb = s.open(paths[1], ram="200MB")
    s.wait(ja), s.wait(jb)
    a.rows_window(100, 300)                        # a's place
    place = list(a.view.window)
    b.touched, a.touched = time.time(), time.time() - 600
    c, jc = s.open(paths[2], ram="200MB")          # no room: a is the one used longest ago
    s.wait(jc)
    assert jc.state == "done" and a.state == "suspended" and a.cell.reserved("ram") == 0
    assert a.auto_parked and b.state == "open" and list(a.report()["window"]) == place
    b.pinned = True
    c.touched = time.time() - 900
    assert list(a.view.window) == place            # touching a brings it back where it was…
    assert a.state == "open" and not a.auto_parked
    assert c.state == "suspended" and b.state == "open"     # …and c, not the pinned b, made room
    # with everything resident pinned there is nobody to park: the plain refusal, c stays parked
    a.pinned = True
    with pytest.raises(MemoryError):
        _ = c.view
    assert c.state == "suspended" and a.state == "open" and b.state == "open"


def test_room_is_made_by_the_one_used_longest_ago_not_the_first_or_the_largest(many):
    factory, paths = many
    s = factory(auto_trim=False)
    a, b, c = (s.open(p, ram="150MB")[0] for p in paths[:3])
    for job in list(s.jobs.jobs.values()):
        s.wait(job)
    now = time.time()
    a.touched, b.touched, c.touched = now - 10, now - 900, now - 20     # b is the stale one
    d, jd = s.open(paths[3], ram="150MB")
    s.wait(jd)
    assert b.state == "suspended" and b.auto_parked
    assert a.state == "open" and c.state == "open" and d.state == "open"


def test_a_trimmed_dataset_grows_back_for_a_large_read(many, tmp_path):
    """Trimming sizes a slice from past use. The first big read afterwards must not be refused
    when the workspace can give the room back."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    factory, paths = many
    big = str(tmp_path / "data" / "big.parquet")
    pq.write_table(pa.table({f"c{i}": np.random.rand(1_500_000) for i in range(6)}), big)   # ~72 MB decoded
    s = factory()
    a, ja = s.open(big, ram="200MB")
    s.wait(ja)
    a.rows_window(0, 100)                          # it has only ever held a little
    a.touched -= 600
    s.trim(32 * MB)
    assert a.cell.caps["ram"] < 200 * MB and a.trimmed_from == 200 * MB
    s.resize(a.id, "32MB", quiet=True)             # (smaller still, as a deeper trim would leave it)
    r = a.rows_window(0, 1_500_000)                # far more than 32 MB
    assert r["window"][:2] == [0, 1_500_000] and a.cell.caps["ram"] > 72 * MB
    assert _reserved(s) <= 512 * MB
    # a slice set by hand is not grown behind the person's back: the plain refusal
    from geminga.view import CostError
    s.resize(a.id, "32MB")
    assert a.trimmed_from == 0
    with pytest.raises(CostError):
        a.rows_window(0, 1_500_000)


def test_without_auto_park_a_full_workspace_refuses(many):
    factory, paths = many
    s = factory(auto_park=False, slice_policy="half")
    a, ja = s.open(paths[0], ram="300MB")
    b, jb = s.open(paths[1], ram="200MB")
    with pytest.raises(MemoryError):
        s.open(paths[2], ram="100MB")
    assert a.cell.reserved("ram") == 300 * MB and len(s.datasets) == 2


def test_bulk_actions_and_rebalance(many):
    factory, paths = many
    s = factory()
    ids = s.open_many(paths[:8])["opened"]
    for job in list(s.jobs.jobs.values()):
        s.wait(job)
    s.datasets[ids[0]].rows_window(0, 2000)        # one of them has really held something
    out = s.bulk("park", ids[:3])
    assert out["done"] == ids[:3] and all(s.datasets[i].cell.reserved("ram") == 0 for i in ids[:3])
    out = s.bulk("project", ids[3:6], project="atlas")
    assert [s.datasets[i].project for i in ids[3:6]] == ["atlas"] * 3
    assert sorted(s.catalog.projects()["atlas"]["datasets"]) == ["t03", "t04", "t05"]
    out = s.bulk("resize", [ids[3], "nope"], ram="48MB")
    assert out["done"] == [ids[3]] and out["failed"][0]["id"] == "nope"
    assert s.datasets[ids[3]].cell.caps["ram"] == 48 * MB
    res = s.rebalance("equal")
    sizes = {d.cell.caps["ram"] for d in s.residents()}
    assert len(sizes) == 1 and _reserved(s) <= 512 * MB and res["changed"]
    s.rebalance("fit", ids=[ids[0], ids[1]])
    peak = s.datasets[ids[0]].cell.budget.stats()["ram"]["peak"]
    assert s.datasets[ids[0]].cell.caps["ram"] >= max(32 * MB, peak)      # never under what it used
    assert s.datasets[ids[1]].cell.reserved("ram") == 0                   # parked stays parked…
    assert s.datasets[ids[1]].cell.caps["ram"] == 32 * MB                 # …with its new size
    out = s.bulk("close", ids[5:])
    assert len(s.datasets) == 5 and out["done"] == ids[5:]


def test_the_list_comes_back_parked_after_a_restart(many):
    factory, paths = many
    s = factory()
    s.set_project("atlas")
    ids = s.open_many(paths[:5])["opened"]
    for job in list(s.jobs.jobs.values()):
        s.wait(job)
    s.datasets[ids[2]].rows_window(400, 900)
    s.datasets[ids[2]].pinned = True
    os.remove(paths[4])                            # one of them will be gone next time
    s.shutdown()

    s2 = factory()
    st = s2.saved_state()
    assert st["restorable"] == 4 and [r["exists"] for r in st["datasets"]].count(False) == 1
    out = s2.restore_state()
    assert len(out["opened"]) == 4 and _reserved(s2) == 0        # all parked: nothing is held
    back = {d.name: d for d in s2.datasets.values()}
    d = back["t02.parquet"]
    assert d.pinned and d.project == "atlas" and d.state == "suspended"
    assert list(d.view.window)[:2] == [400, 900]                 # touched: there where it was
    assert s2.saved_state()["restorable"] == 0


# ---- through the API (the shared server) ---------------------------------------------------------

def test_projects_trail_and_notes_through_the_api(client, data_dir):
    from conftest import open_ds
    s, r = client.post("/api/projects", {"name": "api-proj", "description": "for the test", "activate": True})
    assert s == 200 and r["active"] == "api-proj"
    did = open_ds(client, os.path.join(data_dir, "qc.parquet"))
    client.post(f"/api/datasets/{did}/resume", {})
    # (an earlier test may have opened it under no project: a dataset keeps the one it was opened for)
    s, r = client.post(f"/api/datasets/{did}/meta", {"project": "api-proj", "pinned": True})
    assert s == 200 and r["project"] == "api-proj" and r["pinned"]
    client.post(f"/api/datasets/{did}/meta", {"pinned": False})
    s, r = client.get(f"/api/datasets/{did}/rows?lo=0&hi=40")
    assert s == 200
    s, n1 = client.post("/api/journal/note", {"dataset": did, "text": "rows look clean", "here": True})
    assert s == 200 and n1["ref"] and n1["project"] == "api-proj"       # beside the read just made
    s, n2 = client.post("/api/journal/note", {"dataset": did, "text": "at a locus", "where": {"locus": "chr7:1-9"}})
    assert s == 200 and n2["where"] == {"locus": "chr7:1-9"} and not n2["ref"]
    s, t = client.get(f"/api/journal/trail?dataset={did}&project=api-proj")
    assert s == 200 and t["open_as"] == did and "api-proj" in t["projects"]
    here = [p for p in t["places"] if p["window"] and p["window"][:2] == [0, 40]]
    assert here and [n["text"] for n in here[0]["notes"]] == ["rows look clean"]
    assert here[0]["go"]["window"][:2] == [0, 40] and here[0]["go"]["tab"] == "rows"
    assert any(p["where"] == {"locus": "chr7:1-9"} and p["n"] == 0 for p in t["places"])
    assert t["last_place"]["project"] == "api-proj"
    s, raw, _ = client.get(f"/api/journal/trail?dataset={did}&format=md", raw=True)
    assert s == 200 and b"rows look clean" in raw
    s, r = client.get("/api/journal?project=api-proj&op=note")
    assert s == 200 and r["n"] == 2
    s, r = client.get("/api/projects")
    p = [x for x in r["projects"] if x["name"] == "api-proj"][0]
    assert p["description"] == "for the test" and did in p["open"] and p["notes"] == 2
    s, r = client.post("/api/journal/note", {"ref": "000000000000", "text": "x"})
    assert s == 404
    s, r = client.post("/api/projects", {"name": "a/b"})
    assert s == 400
    client.post("/api/projects/active", {"name": ""})


def test_catalog_scan_sheet_and_forget_through_the_api(client, data_dir):
    s, r = client.post("/api/catalog/scan", {"root": data_dir, "project": "scanned"})
    assert s == 200
    j = client.wait(r["job"])
    assert j["state"] == "done" and j["result"]["found"] >= 3 and not j["result"]["errors"]
    s, r = client.get("/api/catalog?project=scanned")
    keys = {e["key"]: e for e in r["entries"]}
    assert "qc" in keys and keys["qc"]["summary"] and keys["qc"]["metadata"]["extracted"]["container"] == "parquet"
    assert not any(k.startswith("d") and k[1:].isdigit() for k in keys)      # never the session's ids
    s, raw, _ = client.get("/api/catalog/sheet?project=scanned", raw=True)
    lines = raw.decode().splitlines()
    assert lines[0].startswith("key,target,kind,summary") and len(lines) == len(keys) + 1
    s, rep = client.post("/api/catalog/sheet", {"text": f"target,tissue,donor\n{keys['qc']['target']},liver,D9\n"})
    assert s == 200 and rep["updated"] == ["qc"]
    s, e = client.get("/api/catalog/qc")
    assert e["facets"]["tissue"] == "liver" and e["facets"]["donor"] == "D9"
    s, e = client.post("/api/catalog/qc/link", {"project": "scanned", "remove": True})
    assert "scanned" not in e["projects"]
    s, _ = client.post("/api/catalog/qc/forget", {})
    assert s == 200 and client.get("/api/catalog/qc")[0] == 404
    s, r = client.post("/api/catalog/compact", {})
    assert s == 200 and r["events_after"] <= r["events_before"] and r["after"] <= r["before"]
    assert client.get("/api/catalog?project=scanned")[1]["n"] == len(keys) - 1     # reads the same
    s, _ = client.post("/api/catalog/scan", {"root": "/etc"})
    assert s == 403


def test_agents_can_ask_where_a_dataset_was_used_and_write_a_note(client, data_dir):
    from conftest import open_ds
    did = open_ds(client, os.path.join(data_dir, "qc.parquet"))
    client.post(f"/api/datasets/{did}/resume", {})
    client.get(f"/api/datasets/{did}/rows?lo=100&hi=140")
    s, r = client.post("/api/tools/write_note", {"dataset": did, "text": "from an agent", "window": [100, 140],
                                                 "project": "agent-proj"})
    assert s == 200 and r["written"] and r["project"] == "agent-proj"
    s, r = client.post("/api/tools/dataset_trail", {"dataset": os.path.join(data_dir, "qc.parquet")})
    t = r
    assert s == 200 and t["records"] >= 2 and "agent-proj" in t["projects"]
    assert any("from an agent" in " ".join(p["notes"]) or n["text"] == "from an agent"
               for p in t["places"] for n in t["notes"])
    assert t["last_place"]["window"][:2] == [100, 140]
    s, r = client.post("/api/tools/catalog", {"dataset": did})
    e = r["entries"][0]
    assert r["n"] == 1 and e["format"] == "parquet" and e["shape"]["rows"] > 0 and e["columns"]
    s, r = client.post("/api/tools/write_note", {"dataset": did})
    assert s == 400


def test_reads_made_without_a_project_can_be_filed_afterwards(client, data_dir):
    from conftest import open_ds
    client.post("/api/projects/active", {"name": ""})
    did = open_ds(client, os.path.join(data_dir, "tissue.tif"))
    client.post(f"/api/datasets/{did}/resume", {})
    client.post("/api/journal/note", {"dataset": did, "text": "written with no project set"})
    s, t0 = client.get(f"/api/journal/trail?dataset={did}")
    loose = sum(1 for v in t0["visits"] if not v["project"])
    assert s == 200 and loose >= 1 and "late-proj" not in t0["projects"]
    s, r = client.post("/api/journal/assign", {"dataset": did, "project": "late-proj"})
    assert s == 200 and r["assigned"]
    s, t = client.get(f"/api/journal/trail?dataset={did}")
    assert "late-proj" in t["projects"] and t["n"] == t0["n"]          # the assignment is not an access
    assert not any(v["project"] == "" for v in t["visits"])
    assert client.post("/api/journal/assign", {"dataset": did})[0] == 400
    assert client.post("/api/journal/assign", {"dataset": "/nowhere/x.gef", "project": "p"})[0] == 404
