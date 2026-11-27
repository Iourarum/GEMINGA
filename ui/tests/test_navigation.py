"""Getting around: the search, the index of the roots, bookmarks, alignment, held levels,
hotspots, coverage at detail, rows found by value, and going back to where you were."""
from __future__ import annotations

import os

from conftest import open_ds


def _wait_index(client):
    s, j = client.post("/api/index/scan", {})
    if s == 409:                              # the first-run walk is still going: wait for it
        import time
        for _ in range(200):
            s, idx = client.get("/api/index")
            if idx["index"]["state"] == "ready":
                return idx
            time.sleep(0.05)
        raise TimeoutError("index")
    assert s == 200, j
    assert client.wait(j["job"])["state"] == "done"
    s, idx = client.get("/api/index")
    assert s == 200
    return idx


def test_the_index_finds_every_family_under_the_roots(client, data_dir):
    idx = _wait_index(client)
    by_name = {e["name"]: e for e in idx["entries"]}
    assert by_name["chip.gef"]["family"] == "map"
    assert by_name["qc.parquet"]["family"] == "rows"
    assert by_name["sc.h5ad"]["family"] == "rows"
    assert by_name["tissue.tif"]["family"] == "image"
    assert by_name["brain.nii.gz"]["family"] == "volume"
    assert by_name["reads.fastq"]["family"] == "sequence"
    # identified, not opened: listed as other, never offered to open
    assert by_name["wanted.csv"]["family"] is None and not by_name["wanted.csv"]["openable"]
    assert idx["index"]["files"] >= 7 and idx["index"]["state"] == "ready"
    # the walk is remembered for the next run
    assert os.path.exists(os.path.join(os.environ["GEMINGA_UI_HOME"], "index.json"))


def test_find_puts_what_is_open_first(client, chip):
    s, r = client.get("/api/find?q=chip")
    assert s == 200
    assert r["results"][0]["type"] == "dataset" and r["results"][0]["id"] == chip
    assert r["results"][0]["href"] == f"#/d/{chip}"


def test_find_matches_letters_in_order(client, chip):
    s, r = client.get("/api/find?q=chp")
    assert any(x["type"] == "dataset" and x["id"] == chip for x in r["results"])


def test_find_offers_the_genes_of_open_maps(client, chip):
    client.post(f"/api/datasets/{chip}/resume", {})   # (an earlier test may have had it parked)
    s, r = client.get("/api/find?q=GeneB")
    genes = [x for x in r["results"] if x["type"] == "gene"]
    assert genes and genes[0]["title"] == "GeneB" and genes[0]["dataset"] == chip
    assert genes[0]["href"].endswith("map?genes=GeneB")


def test_find_files_from_the_index(client, data_dir):
    _wait_index(client)
    s, r = client.get("/api/find?q=brain")
    # a file from the index, or the open dataset when another test left it open
    hits = [x for x in r["results"] if x["type"] in ("file", "dataset")]
    assert hits and hits[0]["family"] == "volume"


def test_an_empty_query_lists_what_is_open(client, chip):
    s, r = client.get("/api/find?q=")
    assert any(x["type"] == "dataset" for x in r["results"])


def test_bookmarks_round_trip(client, chip):
    place = {"tab": "map", "window": [10, 60, 20, 90], "genes": ["GeneA"], "rung": 10}
    s, b = client.post("/api/bookmarks", {"dataset": chip, "name": "left edge", "place": place})
    assert s == 200, b
    assert b["family"] == "map" and b["place"]["window"] == [10.0, 60.0, 20.0, 90.0]
    assert b["open_as"] == chip and "x 10–60" in b["text"]
    s, r = client.get(f"/api/bookmarks?dataset={chip}")
    assert any(x["id"] == b["id"] for x in r["bookmarks"])
    s, e = client.call("PATCH", f"/api/bookmarks/{b['id']}", {"name": "the left edge"})
    assert s == 200 and e["name"] == "the left edge"
    s, f = client.get("/api/find?q=left%20edge")
    assert f["results"][0]["type"] == "bookmark" and f["results"][0]["open_as"] == chip
    s, _ = client.delete(f"/api/bookmarks/{b['id']}")
    assert s == 200
    s, r = client.get(f"/api/bookmarks?dataset={chip}")
    assert not any(x["id"] == b["id"] for x in r["bookmarks"])


def test_a_bad_place_is_refused(client, chip):
    s, r = client.post("/api/bookmarks", {"dataset": chip, "place": {"window": [1, 2, 3]}})
    assert s == 400


def test_align_carries_a_window_by_fraction_and_by_coordinates(client, chip, data_dir):
    img = open_ds(client, os.path.join(data_dir, "tissue.tif"))   # 300 rows x 400 columns
    rows = open_ds(client, os.path.join(data_dir, "qc.parquet"))
    for d in (chip, img, rows):
        client.post(f"/api/datasets/{d}/resume", {})
    s, r = client.post("/api/workspace/align", {"from": chip, "window": [0, 200, 0, 400], "mode": "frac"})
    assert s == 200, r
    t = {x["id"]: x for x in r["targets"]}
    # the chip's left half is the image's left half: x is the image's second axis
    w = t[img]["window"]
    assert w[:2] == [0.0, 300.0] and w[2] == 0.0 and abs(w[3] - 200.0) <= 1
    assert "skipped" in t[rows] and "axis" in t[rows]["skipped"]
    s, r = client.post("/api/workspace/align", {"from": chip, "window": [50, 100, 20, 80], "mode": "absolute"})
    w = {x["id"]: x for x in r["targets"]}[img]["window"]
    assert w[:4] == [20.0, 80.0, 50.0, 100.0]
    client.delete(f"/api/datasets/{img}")
    client.delete(f"/api/datasets/{rows}")


def test_a_level_can_be_held(client, chip):
    s, e = client.get(f"/api/datasets/{chip}/map/estimate?vis=0,400,0,400&rung=100")
    assert s == 200 and e["rung"] == 100
    meta, _ = client.frame(f"/api/datasets/{chip}/map/frame?vis=0,400,0,400&rung=100&force=1")
    assert meta["rung"] == 100 and meta["held"] is True
    meta, _ = client.frame(f"/api/datasets/{chip}/map/frame?vis=0,400,0,400&rung=50&force=1")
    assert meta["rung"] == 50
    s, r = client.get(f"/api/datasets/{chip}/map/estimate?vis=0,400,0,400&rung=7")
    assert s == 400 and "levels" in r["error"]
    meta, _ = client.frame(f"/api/datasets/{chip}/map/frame?vis=0,400,0,400&force=1")
    assert meta["held"] is False


def test_hotspots_find_where_a_gene_is(client, chip):
    s, r = client.get(f"/api/datasets/{chip}/map/hotspots?genes=GeneA&k=5")
    assert s == 200, r
    assert r["spots"] and r["genes"] == ["GeneA"]
    # GeneA was written into the left half of the chip only
    assert all(sp["x"] < 205 for sp in r["spots"])
    vals = [sp["smoothed"] for sp in r["spots"]]
    assert vals == sorted(vals, reverse=True)
    s, r = client.get(f"/api/datasets/{chip}/map/hotspots?genes=NoSuchGene")
    assert s == 404


def test_coverage_counts_close_looks_only(client, chip):
    before, a0 = client.frame(f"/api/datasets/{chip}/coverage?shape=64&finer_than=1")
    client.frame(f"/api/datasets/{chip}/map/frame?vis=0,40,0,40&rung=1&force=1")
    whole, _ = client.frame(f"/api/datasets/{chip}/coverage?shape=64")
    close, a1 = client.frame(f"/api/datasets/{chip}/coverage?shape=64&finer_than=1")
    assert close["pieces"] == before["pieces"] + 1 and close["pieces"] <= whole["pieces"]
    # the corner just looked at closely gained a look; the far corner did not
    d = (a1["coverage"] - a0["coverage"]).reshape(64, 64)
    assert d[2, 2] == 1 and d[60, 60] == 0
    # a coarse look does not count as a close one
    client.frame(f"/api/datasets/{chip}/map/frame?vis=0,400,0,400&rung=100&force=1")
    again, _ = client.frame(f"/api/datasets/{chip}/coverage?shape=64&finer_than=1")
    assert again["pieces"] == close["pieces"]


def test_rows_found_by_text_and_by_range_in_parquet(client, data_dir):
    rows = open_ds(client, os.path.join(data_dir, "qc.parquet"))
    s, f = client.get(f"/api/datasets/{rows}/rows/fields")
    assert s == 200 and {"cell", "total"} <= {x["name"] for x in f["fields"]}
    s, j = client.post(f"/api/datasets/{rows}/rows/find", {"column": "cell", "text": "c4999"})
    res = client.wait(j["job"])
    assert res["state"] == "done", res
    s, full = client.get(f"/api/jobs/{j['job']['id']}")
    m = full["result"]["matches"]
    assert [x["row"] for x in m] == [4999] and m[0]["value"] == "c4999"
    s, j = client.post(f"/api/datasets/{rows}/rows/find", {"column": "pct_mito", "lo": 19.9, "limit": 5})
    client.wait(j["job"])
    s, full = client.get(f"/api/jobs/{j['job']['id']}")
    r = full["result"]
    assert r["n_matches"] >= 1 and all(x["value"] >= 19.9 for x in r["matches"])
    assert r["scanned"] == 5000
    client.delete(f"/api/datasets/{rows}")


def test_rows_seek_reads_only_the_footers(client, data_dir):
    rows = open_ds(client, os.path.join(data_dir, "qc.parquet"))
    s, r = client.get(f"/api/datasets/{rows}/rows/seek?column=total")
    assert s == 200, r
    assert len(r["groups"]) == 10 and r["groups"][0]["lo"] == 0 and r["groups"][-1]["hi"] == 5000
    assert r["numeric"] and r["with_stats"] == 10
    s, r = client.get(f"/api/datasets/{rows}/rows/seek?column=total&lo=100000")
    assert r["may_hold"] == 0
    s, r = client.get(f"/api/datasets/{rows}/rows/seek?column=nope")
    assert s == 404
    client.delete(f"/api/datasets/{rows}")


def test_cells_found_by_name_in_an_h5ad(client, data_dir):
    sc = open_ds(client, os.path.join(data_dir, "sc.h5ad"))
    s, f = client.get(f"/api/datasets/{sc}/rows/fields")
    assert f["table"] == "h5ad" and f["fields"][0]["label"] == "cell name"
    s, j = client.post(f"/api/datasets/{sc}/rows/find", {"text": "cell59"})
    client.wait(j["job"])
    s, full = client.get(f"/api/jobs/{j['job']['id']}")
    r = full["result"]
    assert {x["row"] for x in r["matches"]} == {59} | set(range(590, 600))
    client.delete(f"/api/datasets/{sc}")


def test_back_to_where_you_were(client, chip):
    client.frame(f"/api/datasets/{chip}/map/frame?vis=100,140,100,140&rung=1&force=1")
    s, r = client.post("/api/journal/replay", {"dataset": chip})
    assert s == 200, r
    assert r["dataset"]["id"] == chip
    p = r["place"]
    assert p["tab"] == "map" and len(p["window"]) == 4 and p["rung"] == 1
    assert p["window"][0] <= 100 and p["window"][1] >= 140


def test_a_second_walk_reuses_unchanged_folders(tmp_path):
    import shutil
    import time
    from geminga_ui.navigation import FileIndex
    root = tmp_path / "data"                                    # the index file lives outside it
    (root / "a").mkdir(parents=True)
    (root / "a" / "x.parquet").write_bytes(b"PAR1")
    (root / "b").mkdir()
    (root / "b" / "y.fastq").write_text("@r\nACGT\n+\nIIII\n")
    where = str(tmp_path / "index.json")
    idx = FileIndex(where)
    first = idx.scan([str(root)])
    assert first["reused"] == 0 and {e["name"] for e in idx.entries} == {"x.parquet", "y.fastq"}
    again = FileIndex(where)                                    # from the saved index
    second = again.scan([str(root)])
    assert second["reused"] == second["folders"] == 3           # the root, a and b: none listed
    assert {e["name"] for e in again.entries} == {"x.parquet", "y.fastq"}
    # a new file changes its folder's time: that folder alone is listed again
    time.sleep(0.01)
    (root / "b" / "z.h5ad").write_bytes(b"\x89HDF")
    third = again.scan([str(root)])
    assert third["reused"] == 2
    assert {e["name"] for e in again.entries} == {"x.parquet", "y.fastq", "z.h5ad"}
    # a folder removed is gone from the index
    shutil.rmtree(root / "a")
    fourth = again.scan([str(root)])
    assert {e["name"] for e in again.entries} == {"y.fastq", "z.h5ad"}
    assert fourth["folders"] == 2
