"""The study tools on a brain of real size: a 1 mm pseudo-subject built on the ICBM 2009a template
(examples/pseudo_subject.py), repositioned between its two timepoints, with planted lesion
changes. Skipped unless GEMINGA_UI_ICBM names a folder holding the template's T1, GM and WM
files (see the example's docstring for where to get them)."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pytest

ICBM = os.environ.get("GEMINGA_UI_ICBM")
pytestmark = pytest.mark.skipif(not ICBM, reason="set GEMINGA_UI_ICBM to the ICBM 2009a template folder")


def _done(client, job, timeout=600):
    j = client.wait(job, timeout=timeout)
    assert j["state"] == "done", j
    s, full = client.get(f"/api/jobs/{job['id']}")
    return full["result"]


def test_a_real_sized_subject_aligned_and_followed(client, data_dir):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir, "examples"))
    import pseudo_subject
    root = os.path.join(data_dir, "icbm")
    truth = pseudo_subject.build(ICBM, root)
    t0 = time.perf_counter()
    s, r = client.post("/api/study/align", {"root": root, "subject": "01", "redo": True})
    al = _done(client, r["job"])
    t_align = time.perf_counter() - t0
    M = np.array(al["sessions"][1]["matrix"])
    T = np.array(truth["move"])
    pts = np.array([[x, y, z, 1.0] for x in (-50, 0, 50) for y in (-70, -18, 40) for z in (-30, 10, 50)]).T
    assert np.linalg.norm((M @ pts - T @ pts)[:3], axis=0).max() < 0.5          # 1 mm voxels
    t0 = time.perf_counter()
    s, r = client.post("/api/study/lesions", {"root": root, "subject": "01"})
    res = _done(client, r["job"])
    t_lesions = time.perf_counter() - t0
    c = res["pairs"][0]["counts"]
    assert {k: c.get(k, 0) for k in truth["counts"]} == truth["counts"], c
    assert [x["lesions"] for x in res["load"]] == [12, 13]
    print(f"\naligned in {t_align:.1f} s, measured and followed in {t_lesions:.1f} s")
