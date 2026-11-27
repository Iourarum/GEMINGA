"""The Console: conversations with a model, their baskets of datasets, and the model's settings."""
from __future__ import annotations

import os

from ..web import HTTPError, Response
from ._util import body


def register(r):
    r.get("/api/console")(overview)
    r.put("/api/console/model")(set_model)
    r.post("/api/console/model/test")(test_model)
    r.get("/api/console/conversations")(conversations)
    r.post("/api/console/conversations")(create)
    r.get("/api/console/conversations/{cid}")(get)
    r.patch("/api/console/conversations/{cid}")(rename)
    r.delete("/api/console/conversations/{cid}")(delete)
    r.post("/api/console/conversations/{cid}/messages")(send)
    r.post("/api/console/conversations/{cid}/stop")(stop)
    r.post("/api/console/conversations/{cid}/harvest")(harvest)
    r.post("/api/console/conversations/{cid}/basket/remove")(remove)
    r.post("/api/console/conversations/{cid}/check")(check)
    r.get("/api/console/conversations/{cid}/topics")(topics)
    r.get("/api/console/conversations/{cid}/sheet.csv")(sheet)
    r.post("/api/console/conversations/{cid}/inventory")(to_inventory)


def _con(req):
    from ..console import console_of
    return console_of(req.session)


def overview(req):
    """The model the Console talks to (never its key), the conversations, and the doors agents use."""
    from .. import tools as T
    s = req.session
    fl = getattr(s, "flight", None)
    return {"model": _con(req).describe_config(), "conversations": _con(req).list(),
            "tools": [{"name": t.name, "title": t.title, "read_only": t.read_only} for t in T.TOOLS],
            "doors": {"http": {"tools": "/api/tools", "openapi": "/api/openapi.json"},
                      "flight": {"running": fl is not None, "location": getattr(fl, "location_uri", "") if fl else ""},
                      "mcp": {"command": "geminga-ui --mcp"}}}


def set_model(req):
    """Choose the model: a preset or an address, the model's name, and optionally a key to keep."""
    return _con(req).configure(body(req))


def test_model(req):
    """Ask the endpoint which models it offers — the quickest proof that the address and key work."""
    return _con(req).test()


def conversations(req):
    """Every conversation, newest first."""
    return {"conversations": _con(req).list()}


def create(req):
    """Start a conversation."""
    b = body(req)
    return _con(req).create(str(b.get("title") or "")).to_dict()


def get(req):
    """One conversation: its messages, its basket, its topics (when worked out)."""
    return _con(req).get(req.params["cid"]).to_dict()


def rename(req):
    """Retitle a conversation."""
    return _con(req).rename(req.params["cid"], body(req).get("title")).summary()


def delete(req):
    """Forget a conversation and its basket."""
    _con(req).delete(req.params["cid"])
    return None


def send(req):
    """Say something; the answer streams on the event bus (topic console) as a background job."""
    b = body(req)
    job = _con(req).send(req.params["cid"], str(b.get("text") or ""))
    return {"job": job.summary()}


def stop(req):
    """Stop the answer being written."""
    return {"stopped": _con(req).stop(req.params["cid"])}


def harvest(req):
    """Read a chat into the basket: JSON {text} or {path} (an export under your folders), or the
    file itself as the body with ?name=. An export of several conversations answers `choose`
    first; send `chats` (indices, or "all") to read them."""
    ctype = (req.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    con = _con(req)
    cid = req.params["cid"]
    if ctype == "application/json" or (not ctype and req.body[:1] in (b"{",)):
        b = body(req)
        chats = b.get("chats")
        if chats == "all":
            chats = list(range(100000))
        if b.get("path"):
            return con.harvest(cid, path=str(b["path"]), name=str(b.get("name") or ""), chats=chats)
        text = b.get("text")
        if not str(text or "").strip():
            raise HTTPError(400, "paste a chat (text), or send a file")
        return con.harvest(cid, str(text), name=str(b.get("name") or ""), chats=chats)
    if not req.body:
        raise HTTPError(400, "the file is empty")
    q = req.arg("chats")
    chats = None
    if q == "all":
        chats = list(range(100000))
    elif q:
        try:
            chats = [int(x) for x in q.split(",") if x.strip()]
        except ValueError:
            raise HTTPError(400, "chats is a list of numbers, or all")
    return con.harvest(cid, data=req.body, name=str(req.arg("name") or "chat"), chats=chats)


def remove(req):
    """Take datasets out of the basket ({ids})."""
    ids = body(req).get("ids") or []
    if not isinstance(ids, list):
        raise HTTPError(400, "ids is a list")
    c = _con(req).get(req.params["cid"])
    n = c.remove([str(i) for i in ids])
    c.save()
    req.session.bus.publish("console", {"cid": c.id, "type": "basket", "ids": []})
    return {"removed": n, "conversation": c.summary()}


def check(req):
    """Ask the archives about the basket's datasets (or {ids}), in the background."""
    b = body(req)
    job = _con(req).check(req.params["cid"], b.get("ids") or None)
    return {"job": job.summary()}


def topics(req):
    """Keywords and LDA topics over the basket; ?k= fixes the number of topics."""
    k = req.int("k")
    if k is not None and not 1 <= k <= 12:
        raise HTTPError(400, "k is between 1 and 12")
    c = _con(req).get(req.params["cid"])
    if not c.basket:
        return {"topics": [], "leads": [], "keywords": [], "n_topics": 0}
    d = c.topics(k)
    c.save()
    return d


def sheet(req):
    """The basket as a CSV the Inventory reads, with topics, keywords and what the archives said."""
    import tempfile
    c = _con(req).get(req.params["cid"])
    with tempfile.TemporaryDirectory() as d:
        p = _con(req).sheet(c.id, os.path.join(d, "basket.csv"))
        with open(p, "rb") as fh:
            data = fh.read()
    name = "".join(ch if ch.isalnum() else "-" for ch in c.title.lower()).strip("-")[:40] or "basket"
    return Response(data, "text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})


def to_inventory(req):
    """Put the basket among the Inventory's sheets; the page then describes it there."""
    path = _con(req).to_inventory(req.params["cid"])
    return {"path": path, "name": os.path.basename(path)}

