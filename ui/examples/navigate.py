"""Getting around from a script: the calls the page makes, from Python (or PRISM).

    geminga-ui --token my-token --no-browser &
    python examples/navigate.py http://127.0.0.1:8765 my-token chip

Finds a map by name (the same search as Ctrl K), opens it if it is not open, asks where its reads
are densest, bookmarks the densest place, and prints a link that opens the page right there.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request


def call(base, token, method, path, body=None):
    req = urllib.request.Request(base + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {token}", "X-Geminga-UI": "1",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read() or b"null")


def main(base, token, name):
    found = call(base, token, "GET", f"/api/find?q={urllib.request.quote(name)}&types=dataset,file,trail")
    maps = [r for r in found["results"] if r.get("family") == "map"]
    if not maps:
        sys.exit(f"no map matches {name!r}")
    hit = maps[0]
    print(f"found {hit['title']} ({hit['type']}): {hit.get('sub', '')}")
    if hit["type"] == "dataset":
        did = hit["id"]
    else:                                         # open it with the default slice
        r = call(base, token, "POST", "/api/datasets", {"target": hit["path"]})
        did = r["dataset"]["id"]
        if r.get("job"):
            while call(base, token, "GET", f"/api/jobs/{r['job']['id']}")["state"] in ("queued", "running"):
                time.sleep(0.2)
    spots = call(base, token, "GET", f"/api/datasets/{did}/map/hotspots?k=5")["spots"]
    if not spots:
        sys.exit("no reads to rank")
    top = spots[0]
    print(f"densest at x {top['x']:.0f}, y {top['y']:.0f} (about {top['smoothed']:.0f} MID per bin)")
    b = call(base, token, "POST", "/api/bookmarks",
             {"dataset": did, "name": "densest place", "place": {"tab": "map", "window": top["window"]}})
    w = ",".join(f"{v:.0f}" for v in top["window"])
    print(f"bookmarked as {b['name']!r}; the page opens there at\n  {base}/#/d/{did}/map?window={w}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
