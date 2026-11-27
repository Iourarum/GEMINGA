"""Pieces that need no server: frames, the navigator's inheritance, kinds, settings, the JS."""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pytest

from geminga_ui.frames import decode_frame, frame

import geminga_ui

STATIC = os.path.join(os.path.dirname(geminga_ui.__file__), "static")     # the installed page


@pytest.mark.parametrize("dtype", ["<i4", "<u4", "<f4", "<f8", "|u1", "<i2", "<u2"])
def test_frame_round_trip_raw(dtype):
    a = (np.arange(1000) % 251).astype(dtype)
    meta, out = decode_frame(frame([("a", a)], {"k": 1}).body)
    assert meta == {"k": 1} and np.array_equal(out["a"], a) and out["a"].dtype == np.dtype(dtype)


def test_frame_bitpack_round_trip_and_alignment():
    rng = np.random.default_rng(0)
    a = np.concatenate([np.sort(rng.integers(-5000, 90000, 3000)), rng.poisson(4, 3000)]).astype(np.int32)
    r = frame([("p", a, "bitpack"), ("q", a.astype(np.float32)), ("r", a, "raw")], {})
    meta, out = decode_frame(r.body)
    assert np.array_equal(out["p"], a) and np.array_equal(out["r"], a)
    assert int(r.headers["X-Geminga-Frame-Bytes"]) < 3 * a.nbytes
    import json
    import struct
    hl = struct.unpack("<I", r.body[4:8])[0]
    assert (8 + hl) % 8 == 0
    for d in json.loads(r.body[8:8 + hl])["arrays"]:
        assert d["offset"] % 8 == 0


def test_int64_coordinates_are_narrowed():
    a = np.arange(10, dtype=np.int64)
    meta, out = decode_frame(frame([("a", a)]).body)
    assert out["a"].dtype == np.int32


def test_navigator_is_the_explorer():
    """The page navigates with the core explorer's rules, not a copy of them."""
    from geminga.explorer import Explorer
    from geminga_ui.mapnav import INHERITED, MapNavigator
    for name in INHERITED:
        assert name not in MapNavigator.__dict__, f"{name} is overridden"
        assert getattr(MapNavigator, name) is getattr(Explorer, name)


def test_kind_guesses(tmp_path):
    from geminga_ui.fsaccess import kind_of
    assert kind_of("x/run1.gem.gz", False) == "gem"
    assert kind_of("x/a.ome.tif", False) == "image"
    assert kind_of("x/a.fq.gz", False) == "fastx"
    (tmp_path / "m").mkdir()
    for n in ("matrix.mtx.gz", "barcodes.tsv.gz", "features.tsv.gz"):
        (tmp_path / "m" / n).write_text("")
    assert kind_of(str(tmp_path / "m"), True) == "mtx"


def test_roots_refuse_symlinks_out(tmp_path):
    from geminga_ui.fsaccess import Roots
    from geminga_ui.web import HTTPError
    inside = tmp_path / "in"
    inside.mkdir()
    (inside / "escape").symlink_to("/etc")
    r = Roots([str(inside)])
    with pytest.raises(HTTPError) as e:
        r.resolve(str(inside / "escape" / "hostname"))
    assert e.value.status == 403


def test_settings_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINGA_UI_HOME", str(tmp_path))
    from geminga_ui.settings import Settings
    s = Settings.load()
    assert s.update({"point_cap": 123456, "nonsense": 1}) == ["point_cap"]
    s.save()
    assert Settings.load().point_cap == 123456


def test_js_imports_name_real_exports():
    """Every `import { a } from "./x.js"` in the page names something x.js exports."""
    exports = {}
    files = glob.glob(os.path.join(STATIC, "js", "**", "*.js"), recursive=True)
    for f in files:
        src = open(f, encoding="utf-8").read()
        names = set(re.findall(r"export\s+(?:async\s+)?(?:function|const|let|class)\s+(\w+)", src))
        for grp in re.findall(r"export\s*\{([^}]*)\}", src):
            names |= {p.split(" as ")[-1].strip() for p in grp.split(",") if p.strip()}
        exports[os.path.normpath(f)] = names
    problems = []
    for f in files:
        src = open(f, encoding="utf-8").read()
        for names, mod in re.findall(r"import\s*\{([^}]*)\}\s*from\s*\"([^\"]+)\"", src):
            target = os.path.normpath(os.path.join(os.path.dirname(f), mod))
            for n in names.split(","):
                n = n.strip().split(" as ")[0].strip()
                if n and n not in exports.get(target, set()):
                    problems.append(f"{os.path.basename(f)}: {mod} has no {n}")
        for mod in re.findall(r"import\(\"([^\"]+)\"\)", src):
            if os.path.normpath(os.path.join(os.path.dirname(f), mod)) not in exports:
                problems.append(f"{os.path.basename(f)}: no module {mod}")
    assert not problems, problems


def test_no_inline_script_or_style_in_the_page():
    """The page's CSP allows only its own files: no inline <script> or <style> blocks."""
    html = open(os.path.join(STATIC, "index.html"), encoding="utf-8").read()
    assert "<style" not in html
    assert re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html) is None


def test_the_incremental_trail_fold_matches_the_journal(tmp_path):
    """The search box folds the journal a few lines at a time; it must agree with the core's
    own fold from the start — after growth, with a line half written, and after a rewrite."""
    import dataclasses
    import importlib
    import json as _json
    from geminga_ui.navigation import TrailFold
    jmod = importlib.import_module("geminga.journal")
    path = tmp_path / "journal.jsonl"

    def rec(t, key, op="load", window=None, level=None, genes=None, session="s1", units=10, nbytes=100):
        return _json.dumps({"t": t, "op": op, "dataset": {"path": f"/data/{key}.gef", "key": key, "kind": "gef"},
                            "window": window, "level": level or {}, "genes": genes, "units": units,
                            "bytes": nbytes, "session": session}) + "\n"

    def same(fold, j):
        a = {k: dataclasses.asdict(v) for k, v in fold.fold(j).items()}
        b = {k: dataclasses.asdict(v) for k, v in j.datasets().items()}
        assert a == b

    with open(path, "w") as fh:
        fh.write(rec(1, "a", op="open", genes=["G1", "G2"]))
        fh.write(rec(2, "a", window=[0, 10, 0, 10], level={"bin": 50}))
        fh.write(rec(3, "b", window=[0, 100], level={"zoom": 0, "stride": 1}))
    j = jmod.Journal(str(path))
    fold = TrailFold()
    same(fold, j)
    with open(path, "a") as fh:                   # it grows, in another session
        fh.write(rec(4, "a", window=[5, 20, -3, 8], level={"bin": 1}, genes=["G2"], session="s2"))
        fh.write(rec(5, "c", window=[1, 2, 3, 4]))
    same(fold, j)
    with open(path, "a") as fh:                   # a line half written: left for later
        fh.write(rec(6, "b", window=[50, 300])[:-12])
    a = fold.fold(j)
    assert a["b"].n == 1
    with open(path, "a") as fh:
        fh.write(rec(6, "b", window=[50, 300])[-12:])
    same(fold, j)
    with open(path, "w") as fh:                   # replaced by something shorter
        fh.write(rec(7, "z", window=[0, 1, 0, 1]))
    same(fold, j)
    assert set(fold.fold(j)) == {"z"}
