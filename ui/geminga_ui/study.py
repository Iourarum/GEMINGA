"""A subject over time, and a cohort of subjects.

For one subject: how the timepoints line up (the transforms kept between their scans, found by
`register`), the lesions of each timepoint measured, and the lesions followed from one timepoint
to the next as tracks — new, lasting (enlarging, shrinking, stable), merged, split, gone — with
the lesion load at each timepoint.

For a cohort (a folder of subjects): every subject's timepoints and sequences, the lesion count
and volume of each timepoint's mask with what changed since the timepoint before, beside what is
known of the subject — BIDS `participants.tsv` and `sessions.tsv`, or any table with a subject
column — and the files elsewhere under the folders that name the subject. One row per subject
and timepoint is the table a mixed model wants; it is what the CSV gives.

Each timepoint's scans are taken to share their session's millimetres (they were acquired
together, or co-registered before): only the timepoints are registered to each other.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
from types import SimpleNamespace
from typing import Optional, Sequence

import numpy as np

from .lesions import measure, lesion_rows, to_csv, RING_MM
from .settings import ui_home
from .volumes import _cohort, _seq_key, _small_tree, lesion_changes, components
from .web import HTTPError

__all__ = ["alignment", "align", "study_lesions", "cohort_table", "measure_cohort", "cohort_csv",
           "result", "result_csv"]


def _is_mask(seq: str) -> bool:
    return str(seq).startswith("MASK")


def _key(path: str) -> Optional[str]:
    from geminga.selections import dataset_key
    return dataset_key(path).get("key")


def _subject(session, root: str, subject: str):
    root = session.roots.resolve(root)
    if _small_tree(root) is None:
        raise HTTPError(400, f"{root} holds too many files to group here")
    c = _cohort(root)
    try:
        return c, c[subject]
    except KeyError:
        raise HTTPError(404, f"no subject {subject!r} under {root}")


def _sessions(s) -> list:
    from geminga.neuro import _natural
    return sorted(s.sessions, key=_natural)


def _scans_of(s, ses) -> list:
    """(sequence, path) of a session's scans — not masks, not segmentations — in the study's
    order."""
    seqs = s.sessions.get(ses, {})
    return [(q, seqs[q]) for q in sorted(seqs, key=_seq_key) if not _is_mask(q) and not q.startswith("SEG")]


def _mask_of(s, ses) -> Optional[str]:
    seqs = s.sessions.get(ses, {})
    for q in sorted(seqs, key=_seq_key):
        if _is_mask(q):
            return seqs[q]
    return None


def anchors(s) -> dict:
    """Which scans register the timepoints: the baseline (the first timepoint with a scan) and,
    for each later one, a scan of a sequence the baseline has too — FLAIR first, then T1w, T2w…
    — or, when they share none, the first scan of each (mutual information copes)."""
    order = _sessions(s)
    base = next((t for t in order if _scans_of(s, t)), None)
    if base is None:
        return {"reference": None, "pairs": {}}
    ref = _scans_of(s, base)
    ref_seqs = {q: p for q, p in ref}
    pairs = {}
    for t in order:
        if t == base:
            continue
        mine = _scans_of(s, t)
        if not mine:
            continue
        common = [q for q, _ in mine if q in ref_seqs]
        if common:
            q = sorted(common, key=_seq_key)[0]
            pairs[t] = {"fixed": ref_seqs[q], "moving": dict(mine)[q], "sequence": q, "cross": False}
        else:
            pairs[t] = {"fixed": ref[0][1], "moving": mine[0][1], "sequence": f"{ref[0][0]} to {mine[0][0]}",
                        "cross": True}
    return {"reference": {"session": str(base), "sequence": ref[0][0], "path": ref[0][1]}, "pairs": pairs}


def _summary(rec: dict) -> dict:
    return {k: rec.get(k) for k in ("id", "kind", "metric", "before", "after", "rotation_deg",
                                     "displacement_mm", "created", "warnings", "seconds")}


def alignment(session, root: str, subject: str) -> dict:
    """How the subject's timepoints line up: for each, the matrix taking the baseline's
    millimetres to its own, from a registration kept between their anchor scans, or none (the
    affines alone relate them)."""
    c, s = _subject(session, root, subject)
    return _alignment(session, c, s)


def _alignment(session, c, s) -> dict:
    an = anchors(s)
    out = {"root": c.root, "subject": s.id, "reference": an["reference"], "sessions": []}
    if an["reference"] is None:
        return out
    out["sessions"].append({"session": an["reference"]["session"], "how": "reference",
                            "matrix": np.eye(4).tolist(), "registration": None})
    book = session.registrations
    for t, pr in an["pairs"].items():
        fk, mk = _key(pr["fixed"]), _key(pr["moving"])
        rec = book.find(fk, mk)
        row = {"session": str(t), "sequence": pr["sequence"], "cross": pr["cross"],
               "fixed": pr["fixed"], "moving": pr["moving"], "how": "affines", "matrix": None,
               "registration": None}
        if rec is not None:
            row.update(how="registered", matrix=rec["matrix"], registration=_summary(rec))
        else:
            hit = book.link(fk, mk)
            if hit is not None:
                row.update(how=hit[1], matrix=np.round(hit[0], 8).tolist(),
                           registration={"id": ",".join(hit[2])})
        out["sessions"].append(row)
    return out


def _open(session, path: str, opened: Optional[list] = None):
    """A volume to read `path` through: the dataset open already, or — read here and dropped
    after — one on the workspace's own budget (`_Scratch`), noted in `opened` so the caller
    closes it. Nothing is reserved for it beyond what each read leases."""
    ds = session.find_open(path)
    if ds is not None:
        with ds.lock:
            _ = ds.view
        return ds
    sc = _Scratch(session, path)
    if opened is not None:
        opened.append(sc)
    return sc


def _close_opened(session, opened: list) -> None:
    for sc in opened:
        try:
            sc.close()
        except Exception:
            pass
    opened.clear()


def align(session, root: str, subject: str, kind: str = "rigid", metric: str = "nmi",
          redo: bool = False, job=None) -> dict:
    """Register each later timepoint's anchor scan to the baseline's (those without a transform
    kept, or all with `redo`), and say how the timepoints now line up."""
    from .register import register
    c, s = _subject(session, root, subject)
    an = anchors(s)
    if an["reference"] is None:
        raise HTTPError(400, f"subject {subject} has no scans to align")
    todo = []
    for t, pr in an["pairs"].items():
        if redo or session.registrations.find(_key(pr["fixed"]), _key(pr["moving"])) is None:
            todo.append((t, pr))
    done, opened = [], []
    try:
        for i, (t, pr) in enumerate(todo):
            if job is not None:
                job.step(i / max(len(todo), 1), f"timepoint {t} to {an['reference']['session']} "
                                                f"({pr['sequence']})")
            f, m = _open(session, pr["fixed"], opened), _open(session, pr["moving"], opened)
            rec = register(session, f, m, kind=kind,
                           metric=metric if not pr["cross"] or metric == "nmi" else "nmi")
            done.append({"session": str(t), "registration": _summary(rec)})
            if m in opened:                          # one at a time: the baseline stays
                m.close()
                opened.remove(m)
    finally:
        _close_opened(session, opened)
    out = alignment(session, root, subject)
    out["registered"] = done
    return out


# ---------------------------------------------------------------------------------------------
# Lesions over time
# ---------------------------------------------------------------------------------------------

_RESULTS: dict = {}
_RLOCK = threading.Lock()


def _keep(res: dict) -> dict:
    with _RLOCK:
        _RESULTS[res["id"]] = res
        while len(_RESULTS) > 12:
            _RESULTS.pop(next(iter(_RESULTS)))
    return res


def result(rid: str) -> dict:
    with _RLOCK:
        r = _RESULTS.get(rid)
    if r is None:
        raise HTTPError(404, f"no result {rid}: it was not kept, or the server restarted; "
                             f"measure again")
    return r


def _matrix(m) -> np.ndarray:
    from .volumes import as_transform
    T = as_transform(m)
    return np.eye(4) if T is None else T


def study_lesions(session, root: Optional[str] = None, subject: Optional[str] = None,
                  masks: Optional[Sequence[dict]] = None, scans: Optional[Sequence[dict]] = None,
                  transforms: Optional[dict] = None, aligned: bool = True,
                  grow_pct: float = 50.0, grow_mm3: float = 10.0, ring_mm: float = RING_MM,
                  job=None) -> dict:
    """Every timepoint's lesions measured, and followed from one timepoint to the next.

    Name a subject of a study (`root`, `subject`): its masks and scans are found, opened when
    they are not, and — with `aligned` — the timepoints related by the transforms kept. Or give
    `masks` ([{session, id}]), `scans` ([{session, id, sequence}]) and `transforms` ({session:
    16 numbers, the first timepoint's millimetres to that one's}) of volumes open already."""
    opened: list = []
    try:
        return _study_lesions(session, root, subject, masks, scans, transforms, aligned,
                              grow_pct, grow_mm3, ring_mm, job, opened)
    finally:
        _close_opened(session, opened)          # what this opened; what was open stays open


def _study_lesions(session, root, subject, masks, scans, transforms, aligned, grow_pct, grow_mm3,
                   ring_mm, job, opened) -> dict:
    t0 = time.perf_counter()
    per: dict = {}                      # session -> {"mask": ds, "scans": [(seq, ds)]}
    how: dict = {}
    T: dict = {}
    title = None
    if root and subject:
        c, s = _subject(session, root, subject)
        title = {"root": c.root, "subject": s.id}
        for ses in _sessions(s):
            mp = _mask_of(s, ses)
            if mp is None:
                continue
            if job is not None:
                job.step(None, f"opening timepoint {ses}")
            per[str(ses)] = {"mask": _open(session, mp, opened),
                             "scans": [(q, _open(session, p, opened)) for q, p in _scans_of(s, ses)]}
        if aligned:
            al = alignment(session, root, subject)
            for row in al["sessions"]:
                if row["matrix"] is not None:
                    T[row["session"]] = np.asarray(row["matrix"], float)
                how[row["session"]] = row["how"]
    else:
        for m in masks or []:
            try:
                per[str(m["session"])] = {"mask": session.get(str(m["id"])), "scans": []}
            except KeyError:
                raise HTTPError(404, f"no open dataset {m.get('id')}")
        for sc in scans or []:
            ses = str(sc.get("session"))
            if ses in per:
                try:
                    per[ses]["scans"].append((str(sc.get("sequence") or "scan"), session.get(str(sc["id"]))))
                except KeyError:
                    raise HTTPError(404, f"no open dataset {sc.get('id')}")
        for ses, m in (transforms or {}).items():
            T[str(ses)] = _matrix(m)
            how[str(ses)] = "given"
    if not per:
        raise HTTPError(400, "no timepoint with a mask: there are no lesions to measure")
    order = list(per)
    if root and subject:
        pass                                 # already in the subject's own order
    sessions_out = []
    for i, ses in enumerate(order):
        if job is not None:
            job.step(0.05 + 0.6 * i / len(order), f"measuring the lesions of timepoint {ses}")
        res = measure(per[ses]["mask"], per[ses]["scans"], ring_mm=ring_mm)
        sessions_out.append({"session": ses, "mask": per[ses]["mask"].id, "name": per[ses]["mask"].name,
                             "how": how.get(ses, "affines"), "measure": res})
    pairs = []
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        if job is not None:
            job.step(0.65 + 0.3 * i / len(order), f"following the lesions from {a} to {b}")
        Ta, Tb = T.get(a, np.eye(4)), T.get(b, np.eye(4))
        Tab = Tb @ np.linalg.inv(Ta)
        ch = lesion_changes(per[a]["mask"], per[b]["mask"],
                            transform=None if np.allclose(Tab, np.eye(4), atol=1e-9) else Tab,
                            grow_pct=grow_pct, grow_mm3=grow_mm3)
        pairs.append({**ch, "from": a, "to": b})
    tracks, load = _tracks(sessions_out, pairs)
    res = {"id": "s" + uuid.uuid4().hex[:10], **(title or {}),
           "sessions": sessions_out, "pairs": pairs, "tracks": tracks, "load": load,
           "transforms": {k: np.round(v, 8).tolist() for k, v in T.items()}, "how": how,
           "grow_pct": float(grow_pct), "grow_mm3": float(grow_mm3), "ring_mm": float(ring_mm),
           "seconds": round(time.perf_counter() - t0, 3)}
    return _keep(res)


def _tracks(sessions_out: list, pairs: list) -> tuple:
    """Lesions followed across every timepoint: a track starts at a lesion of the first
    timepoint or at a new one, continues through the largest lesion it overlaps at the next,
    ends when its lesion is gone or merges into a larger track's; a lesion split off starts a
    track of its own."""
    vol = {s["session"]: {r["id"]: r for r in s["measure"]["lesions"]} for s in sessions_out}
    order = [s["session"] for s in sessions_out]
    tracks: dict = {}
    of: dict = {}
    nid = [0]

    def new(ses, lid, status, origin=None):
        nid[0] += 1
        tid = f"T{nid[0]}"
        r = vol.get(ses, {}).get(lid)
        tracks[tid] = {"track": tid, "first": ses, "last": ses, "origin": origin,
                       "steps": {ses: {"status": status, "trend": None, "ids": [lid],
                                       "mm3": r["mm3"] if r else None,
                                       "world": r["world"] if r else None}}}
        of[(ses, lid)] = tid
        return tid
    if order:
        for lid in sorted(vol[order[0]]):
            new(order[0], lid, "first")
    for p in pairs:
        a, b = p["from"], p["to"]
        for t in p["tracks"]:
            A, B = list(t["ids_a"]), list(t["ids_b"])
            if not A:
                for lid in B:
                    new(b, lid, "new")
                continue
            parents = []
            for lid in A:
                tid = of.get((a, lid))
                if tid is None:                      # a lesion past the measured ones
                    tid = new(a, lid, "first")
                if tid not in parents:
                    parents.append(tid)
            main = parents[0]                        # ids are ranks: the first is the largest
            if not B:
                for tid in parents:
                    tracks[tid]["steps"][b] = {"status": "gone", "trend": None, "ids": [], "mm3": 0.0,
                                               "world": None}
                continue
            head, rest = B[0], B[1:]
            r = vol.get(b, {}).get(head)
            tracks[main]["steps"][b] = {"status": t["status"], "trend": t["trend"], "ids": [head],
                                        "mm3": r["mm3"] if r else None, "world": r["world"] if r else None,
                                        "group_mm3": t["mm3_b"], "change_pct": t["change_pct"]}
            tracks[main]["last"] = b
            of[(b, head)] = main
            for tid in parents[1:]:
                tracks[tid]["steps"][b] = {"status": "merged into", "into": main, "trend": None,
                                           "ids": [], "mm3": 0.0, "world": None}
            for lid in rest:
                new(b, lid, "split off", origin=main)
    load = []
    by = {s["session"]: s for s in sessions_out}
    for i, ses in enumerate(order):
        m = by[ses]["measure"]
        row = {"session": ses, "lesions": m["n"], "mm3": m["mm3"], "n_3mm": m["n_3mm"]}
        if i > 0:
            c = pairs[i - 1]["counts"]
            row.update({k: int(c.get(k, 0)) for k in ("new", "gone", "enlarging", "shrinking",
                                                      "stable", "merged", "split")})
            row["change_mm3"] = round(m["mm3"] - by[order[i - 1]]["measure"]["mm3"], 3)
        load.append(row)
    return list(tracks.values()), load


def result_csv(rid: str, table: str = "lesions") -> tuple:
    """(filename, CSV text) of a kept result: `lesions` (one row per lesion and timepoint, with
    its track), `tracks` (one row per track and timepoint) or `load` (one per timepoint)."""
    res = result(rid)
    who = {"subject": res.get("subject")} if res.get("subject") else {}
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{res.get('subject') or 'study'}")
    if table == "lesions":
        track_at = {}
        for tr in res["tracks"]:
            for ses, st in tr["steps"].items():
                for lid in st.get("ids") or []:
                    track_at[(ses, lid)] = (tr["track"], st["status"], st.get("trend"))
        rows = []
        for s in res["sessions"]:
            for row in lesion_rows(s["measure"], {**who, "session": s["session"]}):
                t = track_at.get((s["session"], row["lesion"]))
                row["track"], row["status"], row["trend"] = t if t else (None, None, None)
                rows.append(row)
        return f"{stem}_lesions.csv", to_csv(rows, [*who, "session", "lesion", "track", "status", "trend"])
    if table == "tracks":
        # each step with its lesion's long axis and contrasts: how a lesion's FLAIR and T1w
        # brightness evolve along its track (a T1w ratio that stays low, timepoint after timepoint)
        les = {(s["session"], r["id"]): r for s in res["sessions"] for r in s["measure"]["lesions"]}
        seqs = []
        for s in res["sessions"]:
            for q in s["measure"].get("sequences") or []:
                if q not in seqs:
                    seqs.append(q)
        rows = []
        for tr in res["tracks"]:
            for ses in [s["session"] for s in res["sessions"]]:
                st = tr["steps"].get(ses)
                if st is None:
                    continue
                w = st.get("world") or [None, None, None]
                ids = st.get("ids") or []
                rec = les.get((ses, ids[0])) if ids else None
                row = {**who, "track": tr["track"], "session": ses, "status": st["status"],
                       "trend": st.get("trend"), "mm3": st.get("mm3"),
                       "lesions": " ".join(str(x) for x in ids),
                       "x_mm": w[0], "y_mm": w[1], "z_mm": w[2], "origin": tr.get("origin"),
                       "axis1_mm": rec["axes_mm"][0] if rec else None}
                for q in seqs:
                    st_q = ((rec or {}).get("intensity") or {}).get(q) or {}
                    row[f"{q}_ratio"] = st_q.get("ratio")
                rows.append(row)
        return f"{stem}_tracks.csv", to_csv(rows)
    if table == "load":
        return f"{stem}_load.csv", to_csv([{**who, **r} for r in res["load"]])
    raise HTTPError(400, "table is lesions, tracks or load")


# ---------------------------------------------------------------------------------------------
# A cohort
# ---------------------------------------------------------------------------------------------

class _Scratch:
    """A volume read for a cohort's numbers without opening it as a dataset: its own view, on
    the workspace's budget (what no dataset's slice holds)."""

    def __init__(self, session, path: str):
        from geminga.neuro import open_volume, VolumeView
        self.id = "scratch:" + path
        self.name = os.path.basename(path)
        self.target = path
        self.family = "volume"
        self.lock = threading.RLock()
        self._vol = open_volume(path)
        self.view = VolumeView(self._vol, budget=session.ws.budget)
        self.cell = SimpleNamespace(budget=session.ws.budget)

    def close(self):
        try:
            self.view.release()
            self._vol.close()
        except Exception:
            pass


class LesionCache:
    """What each mask holds (lesions, mm³) and what changed between two, kept in
    `lesion-cache.json` under the interface's home by each file's path, size and time, so a
    cohort's table fills in at once the next time and a rewritten mask is counted again."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(ui_home(), "lesion-cache.json")
        self._lock = threading.Lock()
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            self.masks = dict(d.get("masks") or {})
            self.pairs = dict(d.get("pairs") or {})
        except (OSError, ValueError):
            self.masks, self.pairs = {}, {}

    @staticmethod
    def key(path: str) -> Optional[str]:
        try:
            st = os.stat(path)
        except OSError:
            return None
        return hashlib.blake2b(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode(),
                               digest_size=8).hexdigest()

    def save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"version": 1, "masks": self.masks, "pairs": self.pairs}, fh)
            os.replace(tmp, self.path)


_CACHE: dict = {"c": None}


def lesion_cache() -> LesionCache:
    if _CACHE["c"] is None or _CACHE["c"].path != os.path.join(ui_home(), "lesion-cache.json"):
        _CACHE["c"] = LesionCache()
    return _CACHE["c"]


def _between(al: dict, ta, tb) -> Optional[np.ndarray]:
    """Timepoint a's millimetres to timepoint b's, through the transforms kept (None: the same
    millimetres)."""
    Ta = np.asarray(al.get(str(ta), {}).get("matrix") or np.eye(4), float)
    Tb = np.asarray(al.get(str(tb), {}).get("matrix") or np.eye(4), float)
    T = Tb @ np.linalg.inv(Ta)
    return None if np.allclose(T, np.eye(4), atol=1e-9) else T


def _pair_key(ka: str, kb: str, T: Optional[np.ndarray]) -> str:
    t = "" if T is None else ",".join(f"{x:.5f}" for x in np.asarray(T).reshape(-1))
    return hashlib.blake2b(f"{ka}|{kb}|{t}".encode(), digest_size=8).hexdigest()


def measure_cohort(session, root: str, subjects: Optional[Sequence[str]] = None, job=None) -> dict:
    """Count the lesions of every timepoint's mask in the cohort, and what changed between
    consecutive timepoints (through the transforms kept, else the affines), reading each mask
    once on the workspace's budget; answers already in the cache are not worked out again."""
    root = session.roots.resolve(root)
    if _small_tree(root) is None:
        raise HTTPError(400, f"{root} holds too many files to group here")
    c = _cohort(root)
    cache = lesion_cache()
    subs = [s for s in c if not subjects or s.id in set(subjects)]
    work = []
    for s in subs:
        order = _sessions(s)
        masks = [(t, _mask_of(s, t)) for t in order]
        masks = [(t, p) for t, p in masks if p]
        work.append((s, masks))
    total = sum(len(m) for _, m in work) or 1
    n_done = done = errors = 0
    failed: list = []
    t0 = time.perf_counter()
    for s, masks in work:
        al = None
        for i, (t, p) in enumerate(masks):
            k = LesionCache.key(p)
            if k and k not in cache.masks:
                if job is not None:
                    job.step(n_done / total, f"{s.id}, timepoint {t}")
                sc = None
                try:
                    sc = _Scratch(session, p)
                    r = components(sc, limit=1)
                    cache.masks[k] = {"path": p, "lesions": r["n"], "mm3": r["mm3"],
                                      "stride": r["stride"], "approximate": r["approximate"],
                                      "seconds": r["seconds"]}
                    done += 1
                except Exception as e:
                    failed.append({"path": p, "error": f"{type(e).__name__}: {e}"})
                    errors += 1
                finally:
                    if sc is not None:
                        sc.close()
            n_done += 1
            if i == 0:
                continue
            ta, pa = masks[i - 1]
            ka, kb = LesionCache.key(pa), k
            if al is None:
                al = {r["session"]: r for r in _alignment(session, c, s)["sessions"]}
            Tab = _between(al, ta, t)
            pk = _pair_key(ka, kb, Tab)
            if pk in cache.pairs or not ka or not kb:
                continue
            a = b = None
            try:
                a, b = _Scratch(session, pa), _Scratch(session, p)
                ch = lesion_changes(a, b, transform=Tab)
                cache.pairs[pk] = {"a": pa, "b": p, "ka": ka, "kb": kb, "counts": ch["counts"],
                                   "registered": Tab is not None}
            except Exception as e:
                failed.append({"path": p, "after": pa, "error": f"{type(e).__name__}: {e}"})
                errors += 1
            finally:
                for x in (a, b):
                    if x is not None:
                        x.close()
        cache.save()
        if job is not None:
            job.check()
    return {"root": c.root, "subjects": len(subs), "masks": total if work else 0, "counted": done,
            "errors": errors, "failed": failed[:50], "seconds": round(time.perf_counter() - t0, 3)}


# ---- what is known of each subject --------------------------------------------------------

def _norm_id(x) -> str:
    s = str(x).strip().lower()
    return re.sub(r"^sub[-_]?", "", s)


def _digits(x) -> Optional[str]:
    d = re.sub(r"\D", "", str(x))
    return str(int(d)) if d else None


def read_table(path: str, max_rows: int = 100_000) -> tuple:
    """(columns, rows) of a small table: CSV or TSV (gzipped or not), Parquet, or the first sheet
    of an Excel workbook."""
    low = path.lower()
    if low.endswith((".parquet", ".pq")):
        try:
            import pyarrow.parquet as pq
        except Exception:
            raise HTTPError(501, "reading Parquet needs pyarrow")
        t = pq.read_table(path)
        rows = t.slice(0, max_rows).to_pylist()
        return list(t.column_names), rows
    if low.endswith((".xlsx", ".xlsm")):
        try:
            import openpyxl
        except Exception:
            raise HTTPError(501, "reading Excel needs openpyxl")
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.worksheets[0]
        it = ws.iter_rows(values_only=True)
        head = [str(h) if h is not None else f"column {i + 1}" for i, h in enumerate(next(it, []) or [])]
        rows = []
        for r in it:
            if len(rows) >= max_rows:
                break
            rows.append({h: v for h, v in zip(head, r)})
        wb.close()
        return head, rows
    opener = gzip.open if low.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", errors="replace", newline="") as fh:
        text = fh.read(64 << 20)
    delim = "\t" if (".tsv" in low or ".tab" in low or text.count("\t") > text.count(",")) else ","
    rd = csv.DictReader(io.StringIO(text), delimiter=delim)
    rows = []
    for r in rd:
        if len(rows) >= max_rows:
            break
        rows.append({k: (None if v in ("", "n/a", "NA", "NaN") else _num(v)) for k, v in r.items() if k is not None})
    return list(rd.fieldnames or []), rows


def _num(v):
    if isinstance(v, str):
        try:
            f = float(v)
            return int(f) if f.is_integer() and re.fullmatch(r"-?\d+", v.strip()) else f
        except ValueError:
            return v
    return v


_SUBJECT_COLS = ("participant_id", "subject_id", "subject", "sub", "participant", "patient_id",
                 "patient", "id", "case")


def match_subjects(ids: Sequence[str], columns: Sequence[str], rows: Sequence[dict],
                   column: Optional[str] = None) -> tuple:
    """(column, {subject id: row}): which column names the subjects (the one given, else the
    one that names most of them; ties go to names like participant_id) and the row of each."""
    def mapping(col):
        exact = {}
        digits: dict = {}
        for r in rows:
            v = r.get(col)
            if v is None:
                continue
            exact.setdefault(_norm_id(v), r)
            d = _digits(v)
            if d is not None:
                digits.setdefault(d, []).append(r)
        out = {}
        sub_digits: dict = {}
        for s in ids:
            d = _digits(s)
            sub_digits.setdefault(d, []).append(s)
        for s in ids:
            r = exact.get(_norm_id(s))
            if r is None:
                d = _digits(s)
                if d is not None and len(digits.get(d, [])) == 1 and len(sub_digits.get(d, [])) == 1:
                    r = digits[d][0]
            if r is not None:
                out[s] = r
        return out
    if column:
        if column not in columns:
            raise HTTPError(400, f"the table has no column {column!r}")
        return column, mapping(column)
    best = (None, {}, None)
    for col in columns:
        m = mapping(col)
        pri = (len(m), -(_SUBJECT_COLS.index(col.lower()) if col.lower() in _SUBJECT_COLS else 99))
        if m and (best[2] is None or pri > best[2]):
            best = (col, m, pri)
    return best[0], best[1]


def _sessions_tsv(root: str, sub: str) -> dict:
    """BIDS `sub-<id>/sub-<id>_sessions.tsv`: {session id: row}."""
    p = os.path.join(root, f"sub-{sub}", f"sub-{sub}_sessions.tsv")
    if not os.path.exists(p):
        return {}
    try:
        _, rows = read_table(p)
    except Exception:
        return {}
    out = {}
    for r in rows:
        sid = r.get("session_id")
        if sid is not None:
            out[re.sub(r"^ses[-_]?", "", str(sid))] = r
    return out


def _elsewhere(session, root: str, ids: Sequence[str], limit: int = 6) -> dict:
    """Files under the folders, outside the study's own, whose path names a subject: its id as
    a word when it has letters (P01, patient3), the BIDS forms (sub-01) when it is a number."""
    snap = session.file_index.snapshot()
    pats = {}
    for s in ids:
        forms = {f"sub-{s}".lower(), f"sub{s}".lower(), f"sub_{s}".lower()}
        if re.search(r"[A-Za-z]", s) and len(s) >= 2:
            forms.add(s.lower())
        pats[s] = forms
    index: dict = {}
    for s, forms in pats.items():
        for f in forms:
            index.setdefault(f, []).append(s)
    out: dict = {s: [] for s in ids}
    pre = os.path.abspath(root) + os.sep
    for f in snap:
        p = str(f.get("path") or "")
        if not p or p.startswith(pre):
            continue
        toks = set(re.split(r"[\\/._ ]+", p.lower()))
        hit = set()
        for t in toks:
            for s in index.get(t, ()):
                hit.add(s)
        for s in hit:
            if len(out[s]) < limit:
                out[s].append({"path": p, "kind": f.get("kind"), "bytes": f.get("size")})
    return out


def cohort_table(session, root: str, table: Optional[str] = None, column: Optional[str] = None) -> dict:
    """Every subject of a study folder: timepoints, sequences and masks, the lesion numbers of
    each timepoint from the cache (see `measure_cohort`), the columns of a table about the
    subjects (BIDS `participants.tsv` when there is one, or `table`), BIDS `sessions.tsv`
    columns per timepoint, and the files elsewhere that name each subject."""
    root = session.roots.resolve(root)
    if _small_tree(root) is None:
        raise HTTPError(400, f"{root} holds too many files to group here")
    c = _cohort(root)
    from geminga.neuro import _natural
    subs = sorted(c, key=lambda s: _natural(s.id))
    ids = [s.id for s in subs]
    src = None
    if table:
        src = session.roots.resolve(table)
    elif os.path.exists(os.path.join(c.root, "participants.tsv")):
        src = os.path.join(c.root, "participants.tsv")
    joined = {"path": src, "columns": [], "column": None, "matched": 0}
    by_sub: dict = {}
    if src:
        cols, rows = read_table(src)
        col, by_sub = match_subjects(ids, cols, rows, column)
        joined.update(columns=[x for x in cols if x != col], column=col, matched=len(by_sub),
                      rows=len(rows))
    cache = lesion_cache()
    elsewhere = _elsewhere(session, c.root, ids)
    out = []
    for s in subs:
        tps = []
        prev = None
        prev_t = None
        sess_tsv = _sessions_tsv(c.root, s.id)
        al = {r["session"]: r for r in _alignment(session, c, s)["sessions"]}
        for t in _sessions(s):
            mp = _mask_of(s, t)
            row = {"session": str(t), "sequences": [q for q, _ in _scans_of(s, t)], "mask": mp}
            if mp:
                hit = cache.masks.get(LesionCache.key(mp) or "")
                if hit and "error" not in hit:
                    row.update(lesions=hit["lesions"], mm3=hit["mm3"], approximate=hit.get("approximate"))
                elif hit:
                    row["error"] = hit["error"]
                if prev:
                    pr = cache.pairs.get(_pair_key(LesionCache.key(prev), LesionCache.key(mp),
                                                   _between(al, prev_t, t)))
                    if pr and "counts" in pr:
                        row["changes"] = pr["counts"]
                        row["registered"] = pr.get("registered")
                prev, prev_t = mp, t
            if str(t) in sess_tsv:
                row["info"] = {k: v for k, v in sess_tsv[str(t)].items() if k != "session_id"}
            tps.append(row)
        info = by_sub.get(s.id)
        out.append({"id": s.id, "timepoints": tps, "n": sum(len(x) for x in s.sessions.values()),
                    "info": {k: v for k, v in (info or {}).items() if k != joined["column"]} if info else None,
                    "elsewhere": elsewhere.get(s.id, [])})
    counted = sum(1 for s in out for t in s["timepoints"] if t.get("lesions") is not None)
    masks = sum(1 for s in out for t in s["timepoints"] if t.get("mask"))
    return {"root": c.root, "report": c.report(), "subjects": out, "table": joined,
            "counted": counted, "masks": masks, "unassigned": c.unassigned[:50],
            "index": session.file_index.summary()}


def cohort_csv(session, root: str, table: Optional[str] = None, column: Optional[str] = None) -> tuple:
    """(filename, CSV): one row per subject and timepoint — sequences, lesions, mm³, what
    changed since the timepoint before — with the subject's and the session's own columns."""
    ct = cohort_table(session, root, table, column)
    rows = []
    for s in ct["subjects"]:
        for t in s["timepoints"]:
            ch = t.get("changes") or {}
            row = {"subject": s["id"], "session": t["session"], "sequences": " ".join(t["sequences"]),
                   "mask": os.path.basename(t["mask"]) if t.get("mask") else None,
                   "lesions": t.get("lesions"), "mm3": t.get("mm3"),
                   "new": ch.get("new") if t.get("changes") is not None else None,
                   "gone": ch.get("gone") if t.get("changes") is not None else None,
                   "enlarging": ch.get("enlarging") if t.get("changes") is not None else None,
                   "shrinking": ch.get("shrinking") if t.get("changes") is not None else None,
                   "registered": t.get("registered")}
            for k, v in (t.get("info") or {}).items():
                row[f"session_{k}"] = v
            for k, v in (s.get("info") or {}).items():
                row[k] = v
            rows.append(row)
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.basename(ct["root"]) or "cohort")
    return f"{name}_cohort.csv", to_csv(rows, ["subject", "session"])
