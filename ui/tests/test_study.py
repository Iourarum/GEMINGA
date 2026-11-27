"""Registration between timepoints, scans drawn through a transform, lesion measurements, lesions
followed across timepoints, and the cohort's table — on a head repositioned at every timepoint,
with lesions planted where the truth is known (tests/phantoms.py)."""
from __future__ import annotations

import csv
import io
import math
import os
import urllib.parse

import numpy as np
import pytest

from conftest import open_ds
import phantoms as ph

nib = pytest.importorskip("nibabel")


def _q(p):
    return urllib.parse.quote(p, safe="")


def _close(client, *ids):
    for i in ids:
        client.delete(f"/api/datasets/{i}")


def _scan(data_dir, ses, seq):
    name = "mask" if seq == "MASK" else seq
    return os.path.join(data_dir, "moved", "sub-03", f"ses-{ses}", "anat", f"sub-03_ses-{ses}_{name}.nii.gz")


def _tre(T_est, T_true, r=45.0):
    """Mean distance between where the two matrices put points around the head."""
    pts = np.array([[x, y, z, 1.0] for x in (-r, 0, r) for y in (-r, 0, r) for z in (-r, 0, r)]).T
    return float(np.linalg.norm((np.asarray(T_est) @ pts - T_true @ pts)[:3], axis=0).mean())


def _done(client, job, timeout=180):
    j = client.wait(job, timeout=timeout)
    if j["state"] != "done":
        s, full = client.get(f"/api/jobs/{job['id']}")
        raise AssertionError(f"{j['state']}: {j.get('error')}\n{(full.get('log') or [{}])[-1].get('text')}")
    s, full = client.get(f"/api/jobs/{job['id']}")
    return full["result"]


def _register(client, fixed, moving, **kw):
    s, r = client.post("/api/register", {"fixed": fixed, "moving": moving, **kw})
    assert s == 200, r
    return _done(client, r["job"])


def test_registration_finds_how_the_head_moved(client, data_dir):
    f1 = open_ds(client, _scan(data_dir, 1, "FLAIR"))
    f2 = open_ds(client, _scan(data_dir, 2, "FLAIR"))
    t2 = open_ds(client, _scan(data_dir, 2, "T1w"))
    truth = ph.rigid(*ph.MOVES["2"])
    try:
        rec = _register(client, f1, f2)
        assert rec["kind"] == "rigid" and rec["metric"] == "nmi"
        assert _tre(rec["matrix"], truth) < 1.0, rec           # 2 mm voxels: well under one
        angle = math.degrees(math.acos((np.trace(truth[:3, :3]) - 1) / 2))
        assert abs(rec["rotation_deg"] - angle) < 0.5
        assert rec["after"]["nmi"] > rec["before"]["nmi"] and rec["after"]["ncc"] > 0.9
        assert rec["displacement_mm"]["mean"] > 3 and not rec["warnings"]
        # across sequences, by mutual information
        cross = _register(client, f1, t2)
        assert _tre(cross["matrix"], truth) < 1.5, cross
        # kept with the pair, found either way round
        s, lst = client.get(f"/api/registrations?dataset={f2}")
        assert any(x["id"] == rec["id"] for x in lst["registrations"])
        s, ln = client.get(f"/api/registrations/link?a={f2}&b={f1}")
        assert ln["how"] == "registered"
        assert np.allclose(np.array(ln["matrix"]) @ np.array(rec["matrix"]), np.eye(4), atol=1e-6)
        # FLAIR at 2 and T1w at 2 were both registered to FLAIR at 1: linked through it
        s, ln = client.get(f"/api/registrations/link?a={f2}&b={t2}")
        assert ln["how"] == "registered to a common scan" and len(ln["registrations"]) == 2
        assert _tre(ln["matrix"], np.eye(4)) < 1.5               # the same session: nearly nothing
        # an ITK transform file: LPS, fixed to moving
        s, txt = client.get(f"/api/registrations/{rec['id']}/itk")
        assert s == 200
        line = next(x for x in txt.decode().splitlines() if x.startswith("Parameters:"))
        p = np.array([float(x) for x in line.split(":")[1].split()])
        L = np.eye(4)
        L[:3, :3], L[:3, 3] = p[:9].reshape(3, 3), p[9:]
        D = np.diag([-1.0, -1.0, 1.0, 1.0])
        assert np.allclose(D @ L @ D, np.array(rec["matrix"]), atol=1e-6)
        # the obvious mistakes
        s, e = client.post("/api/register", {"fixed": f1, "moving": f1})
        assert s == 400
        s, e = client.post("/api/register", {"fixed": f1, "moving": f2, "kind": "elastic"})
        assert s == 400
        s, _ = client.delete(f"/api/registrations/{cross['id']}")
        assert s == 200
        s, _ = client.get(f"/api/registrations/{cross['id']}")
        assert s == 404
    finally:
        _close(client, f1, f2, t2)


def test_a_scan_and_a_mask_drawn_through_a_transform(client, data_dir):
    f1 = open_ds(client, _scan(data_dir, 1, "FLAIR"))
    f2 = open_ds(client, _scan(data_dir, 2, "FLAIR"))
    m1 = open_ds(client, _scan(data_dir, 1, "MASK"))
    truth = ph.rigid(*ph.MOVES["2"])
    try:
        meta, own = client.frame(f"/api/datasets/{f2}/volume?axis=0&index=30&max=1000")
        base = own["slice"]
        stride = meta["stride"]
        # timepoint 1 on timepoint 2's slice: through the move (2's mm -> 1's mm), and without
        inv = np.linalg.inv(truth)
        T = ",".join(f"{x:.8f}" for x in inv.reshape(-1))
        mm, moved = client.frame(f"/api/datasets/{f2}/volume/resample?from={f1}&axis=0&index=30&stride={stride}&transform={T}")
        mp, plain = client.frame(f"/api/datasets/{f2}/volume/resample?from={f1}&axis=0&index=30&stride={stride}")
        assert mm["transformed"] and not mp["transformed"]

        def corr(a, b):
            ok = np.isfinite(a) & np.isfinite(b)
            return float(np.corrcoef(a[ok], b[ok])[0, 1])
        assert corr(moved["slice"], base) > 0.9 > corr(plain["slice"], base) + 0.1
        # the mask of timepoint 1 over timepoint 2's scan, through the move, lands on its lesions
        s2 = _scan(data_dir, 2, "MASK")
        truth2 = np.asarray(nib.load(s2).dataobj).transpose(2, 1, 0)
        z = int(np.argmax((truth2 > 0).sum(axis=(1, 2))))
        mo, ov = client.frame(f"/api/datasets/{f2}/volume/overlay?from={m1}&axis=0&index={z}&stride=1&transform={T}")
        assert mo["transformed"] and not mo["same_grid"]
        got = ov["overlay"] > 0
        want = truth2[z] > 0
        inter = (got & want).sum()
        assert inter > 0.5 * min(got.sum(), want.sum()), (got.sum(), want.sum(), inter)
    finally:
        _close(client, f1, f2, m1)


def test_lesions_measured(client, data_dir):
    m = open_ds(client, _scan(data_dir, 1, "MASK"))
    fl = open_ds(client, _scan(data_dir, 1, "FLAIR"))
    t1 = open_ds(client, _scan(data_dir, 1, "T1w"))
    try:
        s, r = client.get(f"/api/datasets/{m}/volume/lesions?scans={fl},{t1}")
        assert s == 200, r
        assert r["n"] == 3 and r["measured"] == 3 and set(r["sequences"]) == {"FLAIR", "T1w"}
        big = r["lesions"][0]
        (_, c, semi) = ph.LESIONS["1"][0]
        assert abs(big["mm3"] - 4 / 3 * math.pi * np.prod(semi)) < 0.15 * 4 / 3 * math.pi * np.prod(semi)
        assert np.linalg.norm(np.array(big["world"]) - np.array(c)) < 1.5
        assert big["axes_mm"] == sorted(big["axes_mm"], reverse=True)
        assert abs(big["axes_mm"][0] - 2 * semi[0]) < 2.5 and big["elongation"] >= 1
        assert 0.5 < big["sphericity"] <= 1 and big["surface_mm2"] > 0
        # brighter than its surroundings on FLAIR, darker on T1w: the planted contrast
        fr = ph.TISSUE["lesion"][0] / ph.TISSUE["wm"][0]
        tr = ph.TISSUE["lesion"][1] / ph.TISSUE["wm"][1]
        assert abs(big["intensity"]["FLAIR"]["ratio"] - fr) < 0.25
        assert abs(big["intensity"]["T1w"]["ratio"] - tr) < 0.1
        assert big["intensity"]["FLAIR"]["z"] > 5 and big["intensity"]["T1w"]["z"] < -5
        # the nearest other lesion, centroid to centroid
        P = np.array([x["world"] for x in r["lesions"]])
        D = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(len(P)) * 1e9
        assert np.allclose([x["nearest_mm"] for x in r["lesions"]], D.min(1), atol=0.01)
        assert r["lesions"][-1]["small"] is True
        # the same as a table
        s, text = client.get(f"/api/datasets/{m}/volume/lesions?scans={fl},{t1}&format=csv")
        rows = list(csv.DictReader(io.StringIO(text.decode())))
        assert len(rows) == 3 and float(rows[0]["mm3"]) == big["mm3"]
        assert {"FLAIR_ratio", "T1w_ratio", "axis1_mm", "sphericity"} <= set(rows[0])
    finally:
        _close(client, m, fl, t1)


def test_timepoints_aligned_and_lesions_followed(client, data_dir):
    root = os.path.join(data_dir, "moved")
    # before alignment: the scanner's millimetres; the head moved, so the matching is wrong
    s, r = client.post("/api/study/lesions", {"root": root, "subject": "03", "aligned": False})
    assert s == 200, r
    raw = _done(client, r["job"])
    assert raw["pairs"][0]["counts"].get("new", 0) >= 2            # lesions seen as gone and new
    s, al = client.get(f"/api/study/alignment?root={_q(root)}&subject=03")
    assert al["sessions"][0]["how"] == "reference" and len(al["sessions"]) == 3
    s, r = client.post("/api/study/align", {"root": root, "subject": "03", "redo": True})
    assert s == 200, r
    _done(client, r["job"])
    s, al = client.get(f"/api/study/alignment?root={_q(root)}&subject=03")
    assert al["reference"]["session"] == "1" and al["reference"]["sequence"] == "FLAIR"
    for row in al["sessions"][1:]:
        assert row["how"] == "registered" and row["sequence"] == "FLAIR"
        assert _tre(row["matrix"], ph.rigid(*ph.MOVES[row["session"]])) < 1.0
    # aligned: the planted changes, exactly
    s, r = client.post("/api/study/lesions", {"root": root, "subject": "03"})
    res = _done(client, r["job"])
    c12, c23 = res["pairs"][0]["counts"], res["pairs"][1]["counts"]
    assert (c12.get("new"), c12.get("gone"), c12.get("enlarging"), c12.get("stable")) == (1, 1, 1, 1), c12
    assert (c23.get("new"), c23.get("gone", 0), c23.get("enlarging"), c23.get("shrinking"), c23.get("stable")) \
        == (1, 0, 1, 1, 1), c23
    assert [x["lesions"] for x in res["load"]] == [3, 3, 4]
    assert len(res["tracks"]) == 5
    gone = [t for t in res["tracks"] if any(s_["status"] == "gone" for s_ in t["steps"].values())]
    assert len(gone) == 1 and gone[0]["first"] == "1"
    born = sorted(t["first"] for t in res["tracks"] if t["steps"][t["first"]]["status"] == "new")
    assert born == ["2", "3"]
    # tables for statistics
    for table, n in (("lesions", 10), ("tracks", 11), ("load", 3)):
        s, text = client.get(f"/api/study/lesions/{res['id']}/csv?table={table}")
        assert s == 200
        rows = list(csv.DictReader(io.StringIO(text.decode())))
        assert len(rows) == n, (table, len(rows))
        assert rows[0]["subject"] == "03"
    s, text = client.get(f"/api/study/lesions/{res['id']}/csv?table=tracks")
    rows = list(csv.DictReader(io.StringIO(text.decode())))
    assert {"axis1_mm", "FLAIR_ratio", "T1w_ratio"} <= set(rows[0]) and float(rows[0]["FLAIR_ratio"]) > 1.5
    s, text = client.get(f"/api/study/lesions/{res['id']}/csv?table=lesions")
    rows = list(csv.DictReader(io.StringIO(text.decode())))
    assert {"track", "status", "trend", "FLAIR_ratio", "T1w_ratio"} <= set(rows[0])
    assert {r_["status"] for r_ in rows} >= {"first", "new", "persisting"}
    s, e = client.get("/api/study/lesions/nope/csv")
    assert s == 404


def test_the_cohort_beside_what_is_known_of_it(client, data_dir):
    root = os.path.join(data_dir, "moved")
    s, r = client.post("/api/index/scan", {})
    if s == 200 and r.get("job"):
        client.wait(r["job"], timeout=120)
    s, ct = client.get(f"/api/cohort?root={_q(root)}")
    assert s == 200, ct
    assert ct["table"]["column"] == "participant_id" and ct["table"]["matched"] == 1
    sub = ct["subjects"][0]
    assert sub["id"] == "03" and sub["info"]["group"] == "RRMS" and sub["info"]["age"] == 34
    assert [t["session"] for t in sub["timepoints"]] == ["1", "2", "3"]
    assert sub["timepoints"][2]["info"]["treatment"] == "interferon"
    assert any(x["path"].endswith("sub-03_rnaseq.csv") for x in sub["elsewhere"])
    s, r = client.post("/api/cohort/measure", {"root": root})
    mc = _done(client, r["job"])
    assert mc["errors"] == 0, mc
    s, ct = client.get(f"/api/cohort?root={_q(root)}")
    tps = ct["subjects"][0]["timepoints"]
    assert [t["lesions"] for t in tps] == [3, 3, 4] and ct["counted"] == 3
    assert "changes" in tps[1] and "changes" in tps[2]
    s, text = client.get(f"/api/cohort/csv?root={_q(root)}")
    rows = list(csv.DictReader(io.StringIO(text.decode())))
    assert len(rows) == 3 and rows[0]["group"] == "RRMS" and rows[2]["session_treatment"] == "interferon"
    assert rows[1]["lesions"] == "3"
    # another table, named by a column the subjects match through their number
    other = os.path.join(data_dir, "omics", "clinical.csv")
    with open(other, "w") as fh:
        fh.write("patient,edss\n3,2.5\n7,4.0\n")
    s, ct = client.get(f"/api/cohort?root={_q(root)}&table={_q(other)}")
    assert ct["table"]["column"] == "patient" and ct["subjects"][0]["info"] == {"edss": 2.5}


def test_subjects_matched_to_a_table():
    from geminga_ui.study import match_subjects
    rows = [{"id": "sub-01", "x": 1}, {"id": "P2", "x": 2}, {"id": "10", "x": 3}]
    col, m = match_subjects(["01", "P02", "10", "11"], ["id", "x"], rows)
    assert col == "id" and {k: v["x"] for k, v in m.items()} == {"01": 1, "P02": 2, "10": 3}
    # two subjects with the same number: neither is matched by number alone
    col, m = match_subjects(["A1", "B1"], ["id"], [{"id": "1"}])
    assert m == {}


def test_a_head_turned_far_is_still_found(client, data_dir):
    """A pattern search from a straight start reaches about 30 degrees; turned starts at the
    coarsest level take it further."""
    d = os.path.join(data_dir, "turned")
    os.makedirs(d, exist_ok=True)
    A = ph.affine_2mm()
    truth = ph.rigid((0, 0, 45), (6, -4, 0))
    for name, mv in (("straight", None), ("turned", truth)):
        img, _ = ph.head((64, 76, 56), A, "FLAIR", move=mv, seed=3)
        ph.save(os.path.join(d, f"{name}_FLAIR.nii.gz"), img, A, np.float32)
    a = open_ds(client, os.path.join(d, "straight_FLAIR.nii.gz"))
    b = open_ds(client, os.path.join(d, "turned_FLAIR.nii.gz"))
    try:
        rec = _register(client, a, b)
        assert _tre(rec["matrix"], truth) < 1.0, rec
        assert abs(rec["rotation_deg"] - 45) < 1.0          # 2 mm voxels: well under a voxel at the edge
    finally:
        _close(client, a, b)


def test_an_anatomical_segmentation_is_not_a_lesion_mask(client, data_dir):
    """FreeSurfer's aseg, SynthSeg, a BIDS dseg: label volumes of the brain's structures. Named
    with "seg" (and sorting before the lesion mask), they must not be taken for it."""
    import shutil
    src = os.path.join(data_dir, "moved", "sub-03", "ses-1", "anat")
    root = os.path.join(data_dir, "withseg")
    dst = os.path.join(root, "sub-03", "ses-1", "anat")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        shutil.copy(os.path.join(src, f), dst)
    m = nib.load(os.path.join(src, "sub-03_ses-1_mask.nii.gz"))
    seg = (np.asarray(m.dataobj) * 0 + 2).astype(np.uint8)              # all "white matter"
    nib.save(nib.Nifti1Image(seg, m.affine), os.path.join(dst, "sub-03_ses-1_desc-aseg_dseg.nii.gz"))
    s, st = client.get(f"/api/study?path={_q(root)}")
    vols = {v["sequence"]: v["name"] for v in st["subjects"][0]["sessions"][0]["volumes"]}
    assert vols["MASK"] == "sub-03_ses-1_mask.nii.gz" and vols["SEG"].endswith("aseg_dseg.nii.gz")
    s, r = client.post("/api/study/lesions", {"root": root, "subject": "03"})
    res = _done(client, r["job"])
    assert res["sessions"][0]["measure"]["n"] == 3                       # the lesions, not the aseg
    assert set(res["sessions"][0]["measure"]["sequences"]) == {"FLAIR", "T1w"}
    did = open_ds(client, os.path.join(dst, "sub-03_ses-1_desc-aseg_dseg.nii.gz"))
    try:
        s, d = client.get(f"/api/datasets/{did}")
        assert d["segmentation"] is True and d["mask"] is False and d["sequence"] == "SEG"
    finally:
        _close(client, did)
