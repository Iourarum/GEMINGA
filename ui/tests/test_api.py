"""The HTTP API, end to end against a live server, on datasets made in conftest."""
from __future__ import annotations

import os
import urllib.request

import numpy as np

from conftest import TOKEN, open_ds


# ---------------------------------------------------------------- who may talk to it
def test_refuses_without_the_token(client):
    s, body = client.get("/api/hello", auth=False)
    assert s == 401


def test_the_link_trades_the_token_for_a_cookie(client):
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    try:
        opener.open(client.base + f"/?token={TOKEN}")
        raise AssertionError("expected a redirect")
    except urllib.error.HTTPError as e:
        assert e.code == 303
        cookie = e.headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        assert e.headers["Location"] == "/"
    # the cookie alone signs in
    s, h = client.get("/api/hello", auth=False, headers={"Cookie": f"geminga_ui={TOKEN}"})
    assert s == 200 and h["ui"]


def test_a_wrong_token_in_the_link_is_refused(client):
    s, body, _ = client.call("GET", "/?token=nope", auth=False, raw=True)
    assert s == 403


def test_answers_only_to_its_own_host(client):
    s, body = client.get("/api/hello", headers={"Host": "evil.example:80"})
    assert s == 421


def test_a_cross_site_write_is_refused(client):
    # a browser request carrying the cookie but not the header, from another origin
    s, body = client.call("POST", "/api/journal/note", {"text": "x"}, auth=False,
                          headers={"Cookie": f"geminga_ui={TOKEN}", "X-Geminga-UI": "",
                                   "Origin": "http://evil.example"})
    assert s == 403


def test_files_outside_the_roots_are_refused(client):
    s, body = client.get("/api/files?path=/etc")
    assert s == 403 and "outside" in body["error"]


def test_index_is_served_with_a_content_security_policy(client):
    s, body, h = client.call("GET", "/", raw=True)
    assert s == 200 and b"js/main.js" in body
    assert "script-src 'self'" in h["Content-Security-Policy"]


# ---------------------------------------------------------------- system
def test_hello_and_budget(client):
    s, h = client.get("/api/hello")
    assert s == 200 and h["geminga"] and h["default_slice"] > 0
    s, b = client.get("/api/budget")
    assert b["tiers"]["ram"]["capacity"] == 1 << 30


def test_every_route_documents_itself(client):
    s, r = client.get("/api/routes")
    assert len(r["routes"]) > 80
    undocumented = [x["path"] for x in r["routes"] if not x["doc"] and x["path"] != "/api/routes"]
    assert not undocumented, undocumented


def test_the_library_shaders_are_served(client):
    s, w = client.get("/api/gpu/wgsl")
    assert "fn vs" in w["points"] and "fn main" in w["bitpack_decode"] and w["block"] == 128


def test_listing_guesses_kinds(client, data_dir):
    s, listing = client.get(f"/api/files?path={data_dir}")
    kinds = {e["name"]: e["kind"] for e in listing["entries"]}
    assert kinds["chip.gef"] == "gef" and kinds["sc.h5ad"] == "h5ad" and kinds["reads.fastq"] == "fastx"
    assert kinds["brain.nii.gz"] == "volume" and kinds["tissue.tif"] == "image"


def test_profile(client, data_dir):
    s, p = client.get(f"/api/files/profile?path={os.path.join(data_dir, 'sc.h5ad')}")
    assert s == 200 and p["format"]


# ---------------------------------------------------------------- the map
def test_map_frame_then_served_from_memory(client, chip):
    s, d = client.get(f"/api/datasets/{chip}")
    full = d["full_window"]
    assert d["bins"] == [1, 10, 50, 100] and d["has_image"]
    vis = ",".join(str(v) for v in full)
    meta, arr = client.frame(f"/api/datasets/{chip}/map/frame?vis={vis}")
    assert meta["reloaded"] and meta["cells"] and arr["x"].size == meta["points"] > 0
    # one value per location: the page draws totals, not the last gene drawn
    keys = arr["x"].astype(np.int64) * 100000 + arr["y"]
    assert np.unique(keys).size == keys.size
    meta2, arr2 = client.frame(f"/api/datasets/{chip}/map/frame?vis={vis}&seq={meta['seq']}")
    assert meta2["reloaded"] is False and not arr2
    # a page that holds nothing (seq unknown) is sent the frame again
    meta3, arr3 = client.frame(f"/api/datasets/{chip}/map/frame?vis={vis}")
    assert arr3["x"].size == arr["x"].size


def test_bitpacked_frame_is_identical(client, chip):
    vis = "0,400,0,400"
    m1, raw = client.frame(f"/api/datasets/{chip}/map/frame?vis={vis}&force=1&codec=raw")
    m2, packed = client.frame(f"/api/datasets/{chip}/map/frame?vis={vis}&force=1&codec=bitpack")
    for k in ("x", "y", "v"):
        assert np.array_equal(raw[k], packed[k])


def test_zooming_in_picks_a_finer_bin(client, chip):
    m1, _ = client.frame(f"/api/datasets/{chip}/map/frame?vis=0,400,0,400&force=1")
    m2, _ = client.frame(f"/api/datasets/{chip}/map/frame?vis=180,220,180,220")
    assert m2["rung"] < m1["rung"]


def test_estimate_prices_without_reading(client, chip):
    s, e = client.get(f"/api/datasets/{chip}/map/estimate?vis=10,60,10,60")
    assert s == 200 and e["rung"] in (1, 10, 50, 100)
    assert e["price"]["peak_bytes"] > 0 and "fits" in e["price"]


def test_value_under_the_pointer(client, chip):
    meta, arr = client.frame(f"/api/datasets/{chip}/map/frame?vis=0,400,0,400&force=1")
    x, y = float(arr["x"][0]), float(arr["y"][0])
    s, a = client.get(f"/api/datasets/{chip}/map/at?x={x + 0.2}&y={y + 0.2}")
    assert a["hit"] and a["value"] == float(arr["v"][0])


def test_gene_filter_changes_the_map(client, chip):
    s, g = client.get(f"/api/datasets/{chip}/map/genes?q=gene")
    assert {x["gene"] for x in g["genes"]} == {"GeneA", "GeneB", "GeneC"}
    s, r = client.put(f"/api/datasets/{chip}/map/genes", {"genes": ["GeneA"]})
    assert r["genes"] == ["GeneA"]
    meta, arr = client.frame(f"/api/datasets/{chip}/map/frame?vis=0,400,0,400")
    assert arr["x"].max() < 200 + meta["rung"]            # GeneA lives in the left half
    s, r = client.put(f"/api/datasets/{chip}/map/genes", {"genes": ["NoSuchGene"]})
    assert s == 404
    client.put(f"/api/datasets/{chip}/map/genes", {"genes": []})


def test_profile_and_raster_and_morphology(client, chip):
    s, p = client.get(f"/api/datasets/{chip}/map/profile?window=0,200,0,200&k=3")
    assert [g["gene"] for g in p["genes"]][:1] and p["rung"] in (1, 10, 50, 100)
    meta, arr = client.frame(f"/api/datasets/{chip}/map/raster?shape=64")
    assert arr["image"].ndim == 2 and arr["image"].sum() > 0
    meta, arr = client.frame(f"/api/datasets/{chip}/map/morphology?window=0,400,0,400&shape=128")
    assert arr["image"].dtype == np.uint8 and arr["image"].shape == (128, 128)


def test_pin_a_region_and_describe_it(client, chip):
    s, rec = client.post(f"/api/datasets/{chip}/selections", {"bounds": [0, 150, 0, 150], "name": "left", "intent": "interesting"})
    assert s == 200 and rec["kind"] == "rect" and rec["source"] == "library"
    s, poly = client.post(f"/api/datasets/{chip}/selections", {"points": [[10, 10], [90, 20], [50, 90]], "name": "tri"})
    assert poly["kind"] == "polygon"
    s, mine = client.get(f"/api/datasets/{chip}/selections")
    assert {r["id"] for r in mine["records"]} >= {rec["id"], poly["id"]}
    s, r = client.post(f"/api/library/{rec['id']}/describe")
    j = client.wait(r["job"])
    assert j["state"] == "done", j
    s, got = client.get(f"/api/library/{rec['id']}")
    assert got["status"] == "described" and got["summary"]
    s, got = client.post(f"/api/library/{rec['id']}/status", {"status": "confirmed"})
    assert got["status"] == "confirmed" and got["history"][-1]["status"] == "confirmed"


def test_flag_a_locus_and_export(client):
    s, rec = client.post("/api/library/flag", {"kind": "locus", "locus": "chr17:7668402-7687550", "name": "TP53 locus"})
    assert s == 200 and rec["kind"] == "locus"
    s, q = client.get("/api/library?kind=locus")
    assert any(r["id"] == rec["id"] for r in q["records"])
    s, body, h = client.call("GET", "/api/library/export?format=bed", raw=True)
    assert s == 200 and b"chr17" in body


# ---------------------------------------------------------------- other families
def test_rows_of_a_parquet_table(client, data_dir):
    did = open_ds(client, os.path.join(data_dir, "qc.parquet"))
    try:
        s, c = client.get(f"/api/datasets/{did}/cost?window=0,1000")
        assert c["units"] == 1000 and c["fits_whole"]
        s, r = client.get(f"/api/datasets/{did}/rows?lo=0&hi=1000&limit=10")
        assert r["n_rows"] == 1000 and len(r["rows"]) == 10
        cols = {c["name"]: c for c in r["columns"]}
        assert cols["total"]["numeric"] and cols["cluster"]["top"]
        s, r = client.get(f"/api/datasets/{did}/rows?lo=0&hi=1000&zoom=2")
        assert r["n_rows"] == 250
    finally:
        client.delete(f"/api/datasets/{did}")      # pictures and looks need the room


def test_a_window_too_big_for_the_slice_is_a_409(client, data_dir):
    did = open_ds(client, os.path.join(data_dir, "sc.h5ad"), ram="64MB")
    s, r = client.post(f"/api/datasets/{did}/resize", {"ram": "16KB"})
    assert s == 200
    s, r = client.get(f"/api/datasets/{did}/rows?lo=0&hi=600")
    assert s == 409 and r["kind"] in ("cost", "memory")
    client.post(f"/api/datasets/{did}/resize", {"ram": "64MB"})
    s, r = client.get(f"/api/datasets/{did}/rows?lo=0&hi=600")
    assert s == 200 and r["table"] == "matrix" and r["n_cols"] == 80
    client.delete(f"/api/datasets/{did}")


def test_prep_runs_as_a_job(client, data_dir):
    did = open_ds(client, os.path.join(data_dir, "sc.h5ad"), ram="128MB")
    try:
        s, r = client.post(f"/api/datasets/{did}/prep", {"min_genes": 1, "min_cells": 1, "n_top": 20, "n_comps": 5})
        j = client.wait(r["job"], timeout=120)
        assert j["state"] == "done", j
        assert j["result"]["kept"] > 0 and len(j["result"]["hvg"]) == 20
    finally:
        client.delete(f"/api/datasets/{did}")      # pictures and looks need the room


def test_image_tile(client, data_dir):
    did = open_ds(client, os.path.join(data_dir, "tissue.tif"))
    try:
        meta, arr = client.frame(f"/api/datasets/{did}/image?window=0,300,0,400&max=100")
        assert arr["image"].dtype == np.uint8 and max(arr["image"].shape) <= 100 and meta["stride"] >= 4
    finally:
        client.delete(f"/api/datasets/{did}")      # pictures and looks need the room


def test_volume_slice(client, data_dir):
    did = open_ds(client, os.path.join(data_dir, "brain.nii.gz"))
    try:
        s, d = client.get(f"/api/datasets/{did}")
        z, y, x = d["shape"][:3]
        meta, arr = client.frame(f"/api/datasets/{did}/volume?axis=0&index={z // 2}")
        assert arr["slice"].shape == (y, x) and meta["n"] == z
        meta, arr = client.frame(f"/api/datasets/{did}/volume?axis=2&index={x // 2}")
        assert arr["slice"].shape == (z, y)
        assert max(float(arr["slice"].max()), 0) > 0
    finally:
        client.delete(f"/api/datasets/{did}")      # pictures and looks need the room


def test_sequence_window_and_search(client, data_dir):
    did = open_ds(client, os.path.join(data_dir, "reads.fastq"))
    try:
        s, r = client.get(f"/api/datasets/{did}/rows?lo=0&hi=100&limit=5")
        assert r["n_rows"] == 100 and r["rows"][0]["id"] == "r0"
        s, r = client.post(f"/api/datasets/{did}/search", {"patterns": "AGATCGGAAGAGC", "within_window": False})
        assert s == 200 and r["hits"]["records_matched"] >= 400
    finally:
        client.delete(f"/api/datasets/{did}")      # pictures and looks need the room

# ---------------------------------------------------------------- the journal
def test_the_journal_has_the_frames(client, chip):
    client.frame(f"/api/datasets/{chip}/map/frame?vis=0,400,0,400&force=1")
    s, r = client.get(f"/api/journal?dataset={chip}&via=geminga-ui")
    assert r["n"] > 0 and all(e["via"] == "geminga-ui" for e in r["entries"])
    meta, arr = client.frame(f"/api/journal/coverage?dataset={chip}&shape=32")
    assert arr["coverage"].max() > 0
    s, t = client.get("/api/journal/datasets")
    assert any(d["open_as"] == chip for d in t["datasets"])


def test_replay_reopens_a_piece(client, chip):
    s, r = client.get(f"/api/journal?dataset={chip}&op=load&limit=1")
    e = r["entries"][0]
    s, out = client.post("/api/journal/replay", {"line": e["line"]})
    assert s == 200 and out["dataset"]["id"] == chip and out["window"] == e["window"]


def test_grep_and_schema(client):
    s, g = client.get("/api/journal/grep?pattern=geminga-ui")
    assert g["n"] > 0
    s, sc = client.get("/api/journal/schema")
    assert "window" in sc["fields"]


# ---------------------------------------------------------------- the ceiling
def test_changing_the_ceiling_keeps_datasets_open(client, chip):
    s, out = client.put("/api/budget/ceiling", {"ram": "2GB", "save": False})
    assert s == 200 and not out["parked"]
    s, b = client.get("/api/budget")
    assert b["tiers"]["ram"]["capacity"] == 2 << 30
    s, d = client.get(f"/api/datasets/{chip}")
    assert d["state"] == "open"
    client.put("/api/budget/ceiling", {"ram": "1GB", "save": False})


def test_park_and_resume(client, data_dir):
    did = open_ds(client, os.path.join(data_dir, "qc.parquet"), ram="64MB", reuse=False)
    s, r = client.post(f"/api/datasets/{did}/park", {"release": True})
    assert r["state"] == "suspended" and r["ram_reserved"] == 0
    s, r = client.post(f"/api/datasets/{did}/resume")
    assert r["state"] == "open" and r["ram_reserved"] == 64 << 20
    client.delete(f"/api/datasets/{did}")


def test_a_slice_bigger_than_the_ceiling_is_refused(client, data_dir):
    s, r = client.post("/api/datasets", {"target": os.path.join(data_dir, "qc.parquet"), "ram": "64GB", "reuse": False})
    assert s == 409


# ---------------------------------------------------------------- inventory, catalog, gpu
def test_inventory_reads_a_sheet(client, data_dir):
    s, r = client.post("/api/inventory/describe", {"path": os.path.join(data_dir, "wanted.csv")})
    j = client.wait(r["job"])
    assert j["state"] == "done", j
    assert j["result"]["n"] == 2
    s, r = client.post("/api/inventory/resolve", {"search_dirs": [data_dir], "offline": True})
    assert client.wait(r["job"])["state"] == "done"
    s, c = client.get("/api/inventory/coverage")
    assert s == 200 and c["pieces"]


def test_catalog_records_a_file(client, data_dir):
    s, r = client.post("/api/catalog", {"target": os.path.join(data_dir, "qc.parquet"), "key": "qc"})
    assert client.wait(r["job"])["state"] == "done"
    s, e = client.post("/api/catalog/qc/annotate", {"facets": {"tissue": "brain"}, "note": "test"})
    assert e["facets"]["tissue"] == "brain"


def test_gpu_sample_frame_round_trips(client):
    meta, arr = client.frame("/api/gpu/sample-frame?n=5000")
    assert np.array_equal(arr["packed"], arr["plain"])


def test_settings_validate(client):
    s, r = client.put("/api/settings", {"policy": "wobbly"})
    assert s == 400
    s, r = client.put("/api/settings", {"point_cap": 80000})
    assert s == 200 and r["settings"]["point_cap"] == 80000


# ---------------------------------------------------------------- regressions found by the paper's benchmarks
def test_the_ghost_never_promises_a_frame_the_slice_refuses(client, data_dir):
    """The estimate must count what a frame really holds at its peak (rows, the planned read block,
    the per-location sum's scratch): whenever it says "fits", the frame is granted."""
    did = open_ds(client, os.path.join(data_dir, "chip.gef"), ram="3MB", reuse=False)
    views = ["0,400,0,400", "0,200,0,200", "100,180,100,180", "0,60,0,60", "300,400,0,100"]
    promised = 0
    for vis in views:
        s, e = client.get(f"/api/datasets/{did}/map/estimate?vis={vis}")
        s2, body, _ = client.call("GET", f"/api/datasets/{did}/map/frame?vis={vis}&force=1", raw=True)
        if e["price"]["fits"]:
            promised += 1
            assert s2 == 200, (vis, e["price"], body[:300])
    assert promised, "no view fitted a 3 MB slice; the test proves nothing"
    client.delete(f"/api/datasets/{did}")


def test_small_responses_are_not_held_back(client):
    """Headers and body are separate writes; without TCP_NODELAY a delayed ACK adds ~40 ms."""
    import time
    times = []
    for _ in range(12):
        t0 = time.perf_counter()
        client.get("/api/budget")
        times.append(time.perf_counter() - t0)
    assert sorted(times)[len(times) // 2] < 0.03, times


# ---------------------------------------------------------------- tables made navigable
def test_a_csv_is_written_as_parquet_and_opened(client, data_dir, tmp_path):
    import pyarrow.parquet as pq
    root = os.path.join(data_dir, "convert")
    os.makedirs(root, exist_ok=True)
    src = os.path.join(root, "cells.csv")
    with open(src, "w") as fh:
        fh.write("cell,total,score,label\n")
        for i in range(30000):
            # the score is a whole number for the first rows, then not; the label is empty early on
            score = str(i % 7) if i < 20000 else f"{i % 7}.5"
            fh.write(f"c{i},{i * 3},{score},{'' if i < 15000 else 'x' + str(i % 3)}\n")
    s, p = client.get(f"/api/files/convert?path={src}")
    assert s == 200, p
    assert p["out"] == os.path.join(root, "cells.parquet") and not p["exists"] and p["delimiter"] == ","
    # small blocks: the first decides the types, a later one disagrees and is widened
    s, r = client.post("/api/files/convert", {"path": src, "open": True, "block": 65536})
    assert s == 200, r
    j = client.wait(r["job"], timeout=120)
    assert j["state"] == "done", j
    s, full = client.get(f"/api/jobs/{r['job']['id']}")
    res = full["result"]
    assert res["widened"].get("score") == "float64", res
    assert res["rows"] == 30000 and res["columns"] == ["cell", "total", "score", "label"]
    assert res["row_groups"] >= 1 and not os.path.exists(res["out"] + ".partial")
    t = pq.read_table(res["out"])
    assert t.column("total").to_pylist()[:3] == [0, 3, 6]
    assert t.column("score").to_pylist()[20000] == 20000 % 7 + 0.5      # widened, not lost
    did = res["dataset"]["id"]
    try:
        if res["dataset"].get("state") != "open":
            import time
            for _ in range(200):
                s, lst = client.get("/api/datasets")
                if {d["id"]: d for d in lst["datasets"]}[did]["state"] == "open":
                    break
                time.sleep(0.05)
        s, rows = client.get(f"/api/datasets/{did}/rows?lo=0&hi=10")
        assert s == 200 and rows["n_rows"] == 10
        # the index knows the new file without a walk
        s, idx = client.get("/api/index")
        assert any(e["path"] == res["out"] for e in idx["entries"])
        # converting again refuses to overwrite, unless asked
        s, e = client.post("/api/files/convert", {"path": src})
        assert s == 409
    finally:
        client.delete(f"/api/datasets/{did}")


def test_an_arrow_ipc_file_is_written_as_parquet(client, data_dir):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = os.path.join(data_dir, "convert")
    os.makedirs(root, exist_ok=True)
    src = os.path.join(root, "qc.arrow")
    t = pa.table({"a": list(range(5000)), "b": [float(i) / 3 for i in range(5000)]})
    with pa.ipc.new_file(src, t.schema) as w:
        for b in t.to_batches(max_chunksize=700):
            w.write_batch(b)
    s, r = client.post("/api/files/convert", {"path": src, "overwrite": True})
    assert s == 200, r
    j = client.wait(r["job"], timeout=60)
    assert j["state"] == "done", j
    out = pq.read_table(os.path.join(root, "qc.parquet"))
    assert out.num_rows == 5000 and out.column("b").to_pylist()[3] == 1.0
    s, e = client.post("/api/files/convert", {"path": os.path.join(data_dir, "brain.nii.gz")})
    assert s == 400
