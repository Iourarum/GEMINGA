"""A longitudinal study from a script: the calls the Studies screen makes, from Python (or PRISM).

    geminga-ui --token my-token --no-browser &
    python examples/lesions.py http://127.0.0.1:8765 my-token /data/MSLesSeg/train P01

Groups the folder into subjects, timepoints and sequences; aligns the subject's later
timepoints to the first (rigid registration, kept with the scans); measures every timepoint's
lesions and follows them from one timepoint to the next; prints the lesion load over time and
writes three CSV tables beside you (lesions, tracks, load); and prints a link that opens the
study at the largest new lesion, every scan at the same place in the head.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request

import numpy as np


def call(base, token, method, path, body=None, raw=False):
    req = urllib.request.Request(base + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {token}", "X-Geminga-UI": "1",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    return data if raw else json.loads(data or b"null")


def run(base, token, path, body):
    """Start a job, wait for it, give back its result."""
    job = call(base, token, "POST", path, body)["job"]
    while True:
        j = call(base, token, "GET", f"/api/jobs/{job['id']}")
        if j["state"] not in ("queued", "running"):
            break
        time.sleep(0.2)
    if j["state"] != "done":
        sys.exit(f"{path}: {j['state']}: {j.get('error')}")
    return j["result"]


def main(base, token, root, subject):
    q = urllib.parse.quote
    study = call(base, token, "GET", f"/api/study?path={q(root)}")
    print(f"{len(study['subjects'])} subjects under {study['root']}: {study['report']}")

    al = run(base, token, "/api/study/align", {"root": root, "subject": subject})
    for row in al["sessions"]:
        r = row.get("registration") or {}
        print(f"timepoint {row['session']}: {row['how']}"
              + (f", had moved {r['rotation_deg']:.1f} deg and {r['displacement_mm']['mean']:.1f} mm"
                 if r.get("rotation_deg") is not None else ""))

    res = run(base, token, "/api/study/lesions", {"root": root, "subject": subject})
    for x in res["load"]:
        since = (f"; {x['new']} new, {x['gone']} gone, {x['enlarging']} enlarging, {x['shrinking']} shrinking"
                 if "new" in x else "")
        print(f"timepoint {x['session']}: {x['lesions']} lesions, {x['mm3']:.0f} mm3{since}")
    for table in ("lesions", "tracks", "load"):
        name = f"{subject}_{table}.csv"
        with open(name, "wb") as fh:
            fh.write(call(base, token, "GET", f"/api/study/lesions/{res['id']}/csv?table={table}", raw=True))
        print(f"wrote {name}")

    # the largest new lesion, placed in the first timepoint's millimetres (where the study's
    # shared point lives): through the inverse of that timepoint's transform
    best = None
    for tr in res["tracks"]:
        st = tr["steps"][tr["first"]]
        if st["status"] == "new" and st["world"] and (best is None or st["mm3"] > best[1]["mm3"]):
            best = (tr["first"], st)
    link = f"{base}/#/study?root={q(root)}&subject={q(subject)}"
    if best:
        ses, st = best
        T = np.asarray(res["transforms"].get(ses, np.eye(4)), float)
        at = (np.linalg.inv(T) @ np.array([*st["world"], 1.0]))[:3]
        print(f"largest new lesion: {st['mm3']:.0f} mm3 at timepoint {ses}")
        link += "&at=" + ",".join(f"{v:.1f}" for v in at)
    print(f"open the study at\n  {link}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
