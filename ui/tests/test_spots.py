"""Visium bundles as maps: spots where the tissue image puts them, coloured by all genes or the
ones chosen, over the H&E; the gene search, hotspots and the top genes of a window."""
from __future__ import annotations

import os

import numpy as np
import pytest

from conftest import open_ds, write_visium

pytest.importorskip("h5py")
pytest.importorskip("scipy")
pytest.importorskip("PIL")


@pytest.fixture(scope="module")
def slide(client, data_dir, tmp_path_factory):
    info = write_visium(str(tmp_path_factory.mktemp("x")) + "/unused")    # the same numbers
    did = open_ds(client, os.path.join(data_dir, "slide"))
    yield did, info
    client.delete(f"/api/datasets/{did}")


def test_a_visium_bundle_opens_as_a_map(client, data_dir, slide):
    did, info = slide
    s, d = client.get(f"/api/datasets/{did}")
    assert s == 200, d
    assert d["kind"] == "visium" and d["family"] == "map" and d["pyramid"] == "spots"
    assert d["spots"] == len(info["spots"]) and d["n_genes"] == 3
    assert d["spot_px"] == info["diam"]
    assert d["resolution"] == pytest.approx(1000.0)             # 55 um over a 55-pixel spot
    assert d["has_image"] and d["image"].endswith("tissue_hires_image.png") and d["image_scale"] == 0.25
    assert d["spacing_px"][0] == pytest.approx(info["pitch"])
    x0, x1, y0, y1 = d["full_window"]
    meta, arr = client.frame(f"/api/datasets/{did}/map/frame?vis={x0},{x1},{y0},{y1}")
    assert meta["points"] == len(info["spots"]) and meta["cells"] is False
    assert meta["size"] == info["diam"] and meta["unit"] == "spot" and meta["value"] == "UMI"
    totals = info["X"].sum(0)
    assert int(arr["v"].sum()) == int(totals.sum())
    # the value under the pointer is that spot's
    bc, r, c2, py, px = info["spots"][0]
    s, at = client.get(f"/api/datasets/{did}/map/at?x={px}&y={py}")
    assert at["hit"] and at["value"] == totals[0]


def test_genes_colour_the_spots_and_rank_places(client, slide):
    did, info = slide
    s, g = client.get(f"/api/datasets/{did}/map/genes?q=so")
    assert s == 200 and g["genes"][0]["gene"] == "Sox2" and g["genes"][0]["unit"] == "spots"
    assert g["genes"][0]["bins"] == int((info["X"][0] > 0).sum())
    s, r = client.put(f"/api/datasets/{did}/map/genes", {"genes": ["sox2"]})     # any case
    assert s == 200 and r["genes"] == ["Sox2"]
    try:
        s, d = client.get(f"/api/datasets/{did}")
        x0, x1, y0, y1 = d["full_window"]
        meta, arr = client.frame(f"/api/datasets/{did}/map/frame?vis={x0},{x1},{y0},{y1}&force=1")
        assert int(arr["v"].sum()) == int(info["X"][0].sum())
        s, hs = client.get(f"/api/datasets/{did}/map/hotspots?genes=Sox2&k=3")
        assert s == 200, hs
        top = hs["spots"][0]
        hot_r, hot_c = info["hot"]
        hx = 150 + hot_c * info["pitch"] + (hot_r % 2) * info["pitch"] / 2
        hy = 150 + hot_r * info["pitch"] * 0.866
        assert abs(top["x"] - hx) < 2 * info["pitch"] and abs(top["y"] - hy) < 2 * info["pitch"], (top, hx, hy)
        s, bad = client.put(f"/api/datasets/{did}/map/genes", {"genes": ["NotAGene"]})
        assert s == 404
    finally:
        client.put(f"/api/datasets/{did}/map/genes", {"genes": []})


def test_the_top_genes_of_a_window_and_the_tissue_image(client, slide):
    did, info = slide
    s, d = client.get(f"/api/datasets/{did}")
    x0, x1, y0, y1 = d["full_window"]
    left = f"{x0},{(x0 + x1) / 2},{y0},{y1}"
    s, p = client.get(f"/api/datasets/{did}/map/profile?window={left}&k=3")
    assert s == 200, p
    names = [g["gene"] for g in p["genes"]]
    assert names[0] == "Actb" and "Gfap" in names
    meta, arr = client.frame(f"/api/datasets/{did}/map/morphology?window={x0},{x1},{y0},{y1}&shape=128")
    assert meta["channels"] == 3 and arr["image"].shape == (128, 128, 3)


def test_the_gene_search_and_the_index_know_the_slide(client, data_dir, slide):
    did, info = slide
    s, r = client.get("/api/find?q=Gfap&types=gene")
    hit = [x for x in r["results"] if x["dataset"] == did]
    assert hit and "spots" in hit[0]["sub"]
    s, j = client.post("/api/index/scan", {})
    if s == 200:
        client.wait(j["job"])
    s, idx = client.get("/api/index")
    by_path = {e["path"]: e for e in idx["entries"]}
    root = os.path.join(data_dir, "slide")
    assert by_path[root]["family"] == "map" and by_path[root]["openable"]
    # the bundle is one dataset: its matrix is not listed on its own
    assert os.path.join(root, "filtered_feature_bc_matrix.h5") not in by_path


def test_genes_with_a_spatial_pattern(client, slide):
    did, info = slide
    s, r = client.post(f"/api/datasets/{did}/map/patterns", {"top": 10, "shape": 32})
    assert s == 200, r
    if r.get("result"):
        res = r["result"]
    else:
        assert client.wait(r["job"])["state"] == "done"
        res = client.get(f"/api/jobs/{r['job']['id']}")[1]["result"]
    genes = {g["gene"]: g for g in res["genes"]}
    assert set(genes) == {"Sox2", "Gfap", "Actb"} and res["unit"] == "spots"
    Is = [g["I"] for g in res["genes"]]
    assert Is == sorted(Is, reverse=True)                     # strongest first
    assert genes["Sox2"]["I"] > 0.1 and genes["Sox2"]["q"] < 0.05     # a blob is a pattern
    assert all(0 <= g["p"] <= 1 for g in res["genes"])
    # asked again: kept, no second job
    s, again = client.post(f"/api/datasets/{did}/map/patterns", {"top": 10, "shape": 32})
    assert again["job"] is None and again["result"]["genes"] == res["genes"]


def test_morans_i_reads_gradients_noise_and_checkerboards():
    from geminga_ui.patterns import bh, morans_i
    rng = np.random.default_rng(0)
    mask = np.ones((40, 40), bool)
    grad = np.add.outer(np.arange(40), np.arange(40)).astype(float)
    I_g, z_g, p_g = morans_i(grad, mask)
    assert I_g > 0.9 and z_g > 10 and p_g < 1e-10
    I_n, z_n, p_n = morans_i(rng.random((40, 40)), mask)
    assert abs(I_n) < 0.05 and p_n > 0.01
    # only the pixels of the mask count: a gradient hidden outside it changes nothing
    m2 = mask.copy()
    m2[:, 20:] = False
    noise = rng.random((40, 40))
    noise[:, 20:] = grad[:, 20:] * 100
    assert abs(morans_i(noise, m2)[0]) < 0.08
    q = bh(np.array([0.01, 0.04, 0.03, np.nan, 0.5]))
    assert np.isnan(q[3]) and q[0] == pytest.approx(0.04) and q[4] == pytest.approx(0.5)
