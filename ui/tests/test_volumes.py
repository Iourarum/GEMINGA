"""Volumes in scanner space: millimetres for every voxel, the lesions of a mask, a mask over its
scan on the same grid and on another, studies of one subject's scans, and what changed in a mask
between two timepoints."""
from __future__ import annotations

import os
import sys
import urllib.parse

import numpy as np
import pytest

from conftest import open_ds

nib = pytest.importorskip("nibabel")


def _arr(path):
    """A NIfTI as the core presents it: the file's axes reversed, (Z, Y, X)."""
    return np.asarray(nib.load(path).dataobj).transpose(2, 1, 0)


def _q(p):
    return urllib.parse.quote(p, safe="")


def _close(client, *ids):
    for i in ids:
        client.delete(f"/api/datasets/{i}")


def test_a_voxel_is_placed_in_millimetres_by_the_affine(client, data_dir):
    p = os.path.join(data_dir, "brain_mask_flipped.nii.gz")
    did = open_ds(client, p)
    try:
        s, d = client.get(f"/api/datasets/{did}")
        assert s == 200, d
        M, Minv = np.array(d["index_to_world"]), np.array(d["world_to_index"])
        A = nib.load(p).affine
        z, y, x = d["shape"][:3]
        for a in [(0, 0, 0), (3, 5, 7), (z - 1, y - 1, x - 1)]:
            assert np.allclose(M @ [*a, 1], A @ [a[2], a[1], a[0], 1], atol=1e-4)    # float32 headers
        assert np.allclose(Minv @ M, np.eye(4), atol=1e-6)
        assert d["frame"] in ("aligned", "scanner") and d["mask"] is True
        assert d["axcodes"] and d["axcodes"][2] == "L"          # x runs the other way: R -> L
        lo, hi = zip(*d["world_bounds"])
        assert all(a < b for a, b in zip(lo, hi))
    finally:
        _close(client, did)


def test_the_lesions_of_a_mask(client, data_dir):
    from scipy import ndimage as ndi
    p = os.path.join(data_dir, "brain_mask.nii.gz")
    did = open_ds(client, p)
    try:
        s, r = client.get(f"/api/datasets/{did}/volume/components")
        assert s == 200, r
        a = _arr(p)
        lab, n = ndi.label(a > 0, structure=np.ones((3, 3, 3)))
        sizes = sorted(np.bincount(lab.ravel())[1:].tolist(), reverse=True)
        assert r["n"] == n == 3 and r["connectivity"] == 26 and r["stride"] == 1
        assert [c["voxels"] for c in r["components"]] == sizes
        vox = float(np.prod(nib.load(p).header.get_zooms()[:3]))
        assert r["components"][0]["mm3"] == pytest.approx(sizes[0] * vox)
        assert r["mm3"] == pytest.approx(sum(sizes) * vox)
        s, d = client.get(f"/api/datasets/{did}")
        M = np.array(d["index_to_world"])
        for c in r["components"]:
            assert a[tuple(c["at"])] > 0                      # a voxel inside, not just the centroid
            assert np.allclose(c["world"], (M @ [*c["at"], 1])[:3], atol=0.01)
            b = c["bbox"]
            assert all(b[2 * i] <= c["at"][i] < b[2 * i + 1] for i in range(3))
        assert r["values"] == [1, 2]
        s, r2 = client.get(f"/api/datasets/{did}/volume/components?label=2")
        assert r2["n"] == 1
        s, r3 = client.get(f"/api/datasets/{did}/volume/components?min_voxels={sizes[0]}")
        assert len(r3["components"]) == 1 and r3["n_large"] == 1 and r3["n"] == 3
        # the read went through the journal like any other
        s, j = client.get(f"/api/journal?dataset={did}&limit=50")
        assert any(e["op"] == "chunks" for e in j["entries"])
    finally:
        _close(client, did)


def test_components_without_scipy_are_the_same(monkeypatch):
    from scipy import ndimage as ndi
    from geminga_ui import volumes as vx
    rng = np.random.default_rng(0)
    fg = rng.random((18, 22, 20)) > 0.82
    lab1, n1 = ndi.label(fg, structure=np.ones((3, 3, 3)))
    objs1 = ndi.find_objects(lab1)
    monkeypatch.setitem(sys.modules, "scipy", None)          # as if only the neuro extra were in
    lab2, n2, method = vx._label(fg)
    assert method == "numpy" and n2 == n1
    pairs = np.unique(lab1.astype(np.int64) * (n1 + 1) + lab2)
    assert len(pairs) == n1 + 1                               # the same partition, one to one
    objs2 = vx._objects(lab2, n2)
    # the same boxes, matched through the partition
    match = {int(p // (n1 + 1)): int(p % (n1 + 1)) for p in pairs if p // (n1 + 1)}
    for k1, k2 in match.items():
        assert objs1[k1 - 1] == objs2[k2 - 1]


def test_a_mask_drawn_over_its_scan(client, data_dir):
    base = open_ds(client, os.path.join(data_dir, "brain.nii.gz"))
    same = open_ds(client, os.path.join(data_dir, "brain_mask.nii.gz"))
    other = open_ds(client, os.path.join(data_dir, "brain_mask_flipped.nii.gz"))
    try:
        mask = _arr(os.path.join(data_dir, "brain_mask.nii.gz"))
        for axis in (0, 1, 2):
            m1, a1 = client.frame(f"/api/datasets/{base}/volume/overlay?from={same}&axis={axis}&index=7&stride=1")
            m2, a2 = client.frame(f"/api/datasets/{base}/volume/overlay?from={other}&axis={axis}&index=7&stride=1")
            assert m1["same_grid"] and not m2["same_grid"]
            want = np.take(mask, 7, axis=axis)
            assert np.array_equal(a1["overlay"], want)
            # another grid, sampled through both affines, lands on the same voxels
            assert np.array_equal(a2["overlay"], want)
        # at the base slice's own stride
        m, a = client.frame(f"/api/datasets/{base}/volume/overlay?from={same}&axis=0&index=20&stride=2")
        assert a["overlay"].shape == tuple(-(-n // 2) for n in mask.shape[1:])
        assert m["values"] == [1, 2]
        s, e = client.get(f"/api/datasets/{base}/volume/overlay?from={same}&axis=0&index=999")
        assert s == 400
    finally:
        _close(client, base, same, other)


def test_a_request_racing_a_close_is_told_the_dataset_closed(server, client, data_dir):
    """A slice asked for while its dataset closes: 404, never a server error — whether the
    request finds the dataset just before the close or just after."""
    import threading
    from geminga_ui.web import HTTPError
    base = open_ds(client, os.path.join(data_dir, "brain.nii.gz"))
    mask = open_ds(client, os.path.join(data_dir, "brain_mask.nii.gz"))
    session = server.session
    found = session.get(mask)                      # a request that found it a moment before
    statuses = []

    def ask():
        for _ in range(40):
            s, _ = client.get(f"/api/datasets/{base}/volume/overlay?from={mask}&axis=0&index=7&stride=1")
            statuses.append(s)

    t = threading.Thread(target=ask)
    t.start()
    client.delete(f"/api/datasets/{mask}")
    t.join()
    assert set(statuses) <= {200, 404}, statuses
    with pytest.raises(HTTPError) as e:
        found.view
    assert e.value.status == 404 and "was closed" in str(e.value)
    s, _ = client.get(f"/api/datasets/{base}/volume/overlay?from={mask}&axis=0&index=7&stride=1")
    assert s == 404
    _close(client, base)


def test_a_study_groups_scans_by_subject_timepoint_and_sequence(client, data_dir):
    root = os.path.join(data_dir, "study")
    s, r = client.get(f"/api/study?path={_q(root)}")
    assert s == 200, r
    assert [x["id"] for x in r["subjects"]] == ["01", "02"]
    one = r["subjects"][0]
    assert [t["id"] for t in one["sessions"]] == ["1", "2"]
    assert [v["sequence"] for v in one["sessions"][0]["volumes"]] == ["FLAIR", "T1w", "MASK"]
    assert r["report"]["longitudinal"] == 1 and r["report"]["with_mask"] == 2
    # from one of its scans: the study's own folder, four levels up, with the other subject
    f = os.path.join(root, "sub-01", "ses-2", "anat", "sub-01_ses-2_FLAIR.nii.gz")
    s, r = client.get(f"/api/study?path={_q(f)}")
    assert s == 200, r
    assert (r["root"], r["subject"], r["session"], r["sequence"]) == (root, "01", "2", "FLAIR")
    # nothing outside the roots
    s, e = client.get(f"/api/study?path={_q('/')}")
    assert s == 403


def test_opening_a_study_and_what_changed_between_timepoints(client, data_dir):
    root = os.path.join(data_dir, "study")
    s, r = client.post("/api/study/open", {"root": root, "subject": "01"})
    assert s == 200 and not r["skipped"], r
    ids = {(x["session"], x["sequence"]): x["id"] for x in r["datasets"]}
    assert len(ids) == 6
    for x in r["datasets"]:
        if x["job"]:
            assert client.wait(x["job"])["state"] == "done"
    extra = None
    try:
        # a slice sized from the header, not half the workspace
        s, listing = client.get("/api/datasets")
        caps = {d["id"]: d["ram_cap"] for d in listing["datasets"]}
        assert all(caps[i] == 32 << 20 for i in ids.values())
        a, b = ids[("1", "MASK")], ids[("2", "MASK")]
        s, ch = client.get(f"/api/study/changes?a={a}&b={b}")
        assert s == 200, ch
        assert ch["counts"] == {"new": 1, "persisting": 2, "enlarging": 1, "stable": 1}
        assert ch["a"]["lesions"] == 2 and ch["b"]["lesions"] == 3 and ch["same_grid"]
        grew = [t for t in ch["tracks"] if t["status"] == "persisting" and t["change_mm3"] > 0]
        assert len(grew) == 1 and grew[0]["change_pct"] > 50 and grew[0]["trend"] == "enlarging"
        # a stricter rule for "enlarging" makes the same growth stable
        s, strict = client.get(f"/api/study/changes?a={a}&b={b}&grow_pct=500")
        assert strict["counts"].get("enlarging", 0) == 0 and strict["counts"]["stable"] == 2
        new = next(t for t in ch["tracks"] if t["status"] == "new")
        sub = os.path.join(root, "sub-01")
        m1 = _arr(os.path.join(sub, "ses-1", "anat", "sub-01_ses-1_mask.nii.gz"))
        m2 = _arr(os.path.join(sub, "ses-2", "anat", "sub-01_ses-2_mask.nii.gz"))
        assert m2[tuple(new["at"])] > 0 and m1[tuple(new["at"])] == 0
        assert ch["tracks"][0]["status"] == "new"              # new ones first
        # masks on two grids are matched through their affines, both ways
        extra = open_ds(client, os.path.join(data_dir, "brain_mask.nii.gz"))
        s, e = client.get(f"/api/study/changes?a={a}&b={extra}")
        assert s == 200 and e["same_grid"] is False, e
        s, e = client.get(f"/api/study/changes?a={a}&b={b}&transform=1,2,3")
        assert s == 400 and "16 numbers" in e["error"]
        # opening it again reuses what is open
        s, r2 = client.post("/api/study/open", {"root": root, "subject": "01"})
        assert {x["id"] for x in r2["datasets"]} == set(ids.values())
    finally:
        _close(client, *ids.values(), *([extra] if extra else []))


def test_studies_are_found_from_the_index(client, data_dir):
    s, r = client.post("/api/index/scan", {})
    if s == 200 and r.get("job"):
        client.wait(r["job"], timeout=120)
    from geminga_ui import volumes as vx
    vx._CANDIDATES["out"] = None
    s, r = client.get("/api/study/candidates")
    assert s == 200, r
    roots = [x["root"] for x in r["studies"]]
    # listed once, at its own folder: not at each subject's, nor at the data folder above
    ours = [x for x in r["studies"] if os.path.basename(x["root"]) in ("moved", "study")]
    assert [x["root"] for x in ours] == [os.path.join(data_dir, "moved"), os.path.join(data_dir, "study")], roots
    assert data_dir not in roots and not any(os.path.basename(x).startswith("sub-") for x in roots)
    assert [x["subjects"] for x in ours] == [1, 2]
    assert ours[0]["longitudinal"] == 1


def test_space_without_a_named_frame(tmp_path):
    from geminga.neuro import NiftiVolume
    from geminga_ui import volumes as vx
    hdr = nib.Nifti1Header()
    hdr.set_data_shape((4, 5, 6))
    hdr.set_zooms((2.0, 2.0, 2.0))
    img = nib.Nifti1Image(np.zeros((4, 5, 6), np.uint8), None, hdr)    # no affine: codes stay 0
    p = str(tmp_path / "plain.nii")
    nib.save(img, p)
    vol = NiftiVolume(p)
    assert vx.frame_of(vol) == "voxel grid"
    assert vx.same_grid(vol, vol)
