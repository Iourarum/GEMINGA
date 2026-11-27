"""GEMINGA's tools over Apache Arrow Flight: typed calls, and tables that arrive as tables.

Flight is gRPC carrying Arrow. An agent — in Python, R, Rust, Go, Java, C++, C# or JavaScript —
calls a tool with ``DoAction`` (a JSON object in, a JSON object out) and reads what the interface
holds with ``DoGet``, as Arrow record batches it can hand to pandas, polars, DuckDB or R without
parsing anything:

=====================  =================================================================
ticket                 table
=====================  =================================================================
``conversations``      the Console's conversations
``leads/<id>``         a conversation's basket: one row per dataset, facets as list columns,
                       who named it, what the archive said, its topic and keywords
``topics/<id>``        the basket's LDA topics: label, share, words, datasets
``datasets``           the datasets open in this workspace, with their slices of the ceiling
``tools``              the tools, with their JSON Schemas
=====================  =================================================================

``DoPut`` to ``leads/<id>`` (or ``leads`` for "From agents") puts a table of datasets — columns
``accession`` and any of ``title organism tissue assay disease platform n_cells n_samples notes``
— in a basket, the way ``keep_datasets`` does.

Started with ``geminga-ui --flight-port 8815``; it listens where the HTTP server does (this
machine, unless told otherwise) and wants the same token: ``authorization: Bearer <token>``.

    from geminga_ui.flight import connect
    agent = connect("grpc://127.0.0.1:8815", token)
    agent.call("pick_up_datasets", text=chat_text)          # -> dict
    basket = agent.table("leads/agents")                     # -> pyarrow.Table
"""
from __future__ import annotations

import json
import threading
from typing import Optional

import pyarrow as pa

try:
    import pyarrow.flight as fl
except ImportError:                                        # pragma: no cover - a pyarrow built without Flight
    fl = None

__all__ = ["available", "FlightService", "serve_flight", "connect", "FlightAgent"]


def available() -> bool:
    return fl is not None


def _need():
    if fl is None:
        raise RuntimeError("this pyarrow was built without Arrow Flight: pip install pyarrow (the wheels have it)")


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------

_LIST = pa.list_(pa.string())
CONVERSATIONS = pa.schema([("id", pa.string()), ("title", pa.string()), ("datasets", pa.int32()),
                           ("found", pa.int32()), ("messages", pa.int32()), ("model", pa.string()),
                           ("updated", pa.timestamp("s", tz="UTC"))])
TOPICS = pa.schema([("topic", pa.int32()), ("label", pa.string()), ("share", pa.float64()),
                    ("words", _LIST), ("datasets", _LIST), ("coherence", pa.float64())])
DATASETS = pa.schema([("id", pa.string()), ("name", pa.string()), ("kind", pa.string()), ("family", pa.string()),
                      ("state", pa.string()), ("path", pa.string()), ("slice_bytes", pa.int64()),
                      ("used_bytes", pa.int64())])
TOOLS = pa.schema([("name", pa.string()), ("title", pa.string()), ("description", pa.string()),
                   ("read_only", pa.bool_()), ("parameters", pa.string())])


def _leads_table(conv) -> pa.Table:
    from geminga.mentions import leads_table
    with conv.lock:
        rows = list(conv.basket.values())
    leads = conv.leads()
    t = leads_table(leads) if leads else leads_table([])
    chk = [r.get("check") or {} for r in rows]
    extra = {"sources": pa.array([r.get("sources") or [] for r in rows], _LIST),
             "check": pa.array([c.get("state") for c in chk], pa.string()),
             "archive_title": pa.array([c.get("title") for c in chk], pa.string()),
             "archive_organism": pa.array([c.get("organism") or [] for c in chk], _LIST),
             "topic": pa.array([r.get("topic") for r in rows], pa.int32()),
             "keywords": pa.array([r.get("keywords") or [] for r in rows], _LIST)}
    for k, v in extra.items():
        t = t.append_column(k, v)
    return t


def _topics_table(conv) -> pa.Table:
    d = conv.topics() if conv.basket else {"topics": []}
    ts = d.get("topics") or []
    return pa.table({"topic": pa.array(list(range(len(ts))), pa.int32()),
                     "label": pa.array([t["label"] for t in ts], pa.string()),
                     "share": pa.array([float(t["share"]) for t in ts], pa.float64()),
                     "words": pa.array([[w for w, _ in t["words"]] for t in ts], _LIST),
                     "datasets": pa.array([list(t["docs"]) for t in ts], _LIST),
                     "coherence": pa.array([t.get("coherence") for t in ts], pa.float64())}, schema=TOPICS)


def _conversations_table(con) -> pa.Table:
    import datetime as dt
    cs = con.list()
    return pa.table({"id": [c["id"] for c in cs], "title": [c["title"] for c in cs],
                     "datasets": pa.array([c["datasets"] for c in cs], pa.int32()),
                     "found": pa.array([c.get("found", 0) for c in cs], pa.int32()),
                     "messages": pa.array([c["messages"] for c in cs], pa.int32()),
                     "model": [c.get("model") or "" for c in cs],
                     "updated": pa.array([dt.datetime.fromtimestamp(int(c["updated"]), dt.timezone.utc) for c in cs],
                                         pa.timestamp("s", tz="UTC"))}, schema=CONVERSATIONS)


def _datasets_table(session) -> pa.Table:
    snap = session.budget_snapshot()
    paths = {ds.id: ds.target for ds in list(session.datasets.values())}
    ds = snap.get("datasets") or []
    return pa.table({"id": [d["id"] for d in ds], "name": [d["name"] for d in ds], "kind": [d["kind"] for d in ds],
                     "family": [d["family"] for d in ds], "state": [d["state"] for d in ds],
                     "path": [paths.get(d["id"], "") for d in ds],
                     "slice_bytes": pa.array([d["slice"] for d in ds], pa.int64()),
                     "used_bytes": pa.array([d["used"] for d in ds], pa.int64())}, schema=DATASETS)


def _tools_table() -> pa.Table:
    from . import tools as T
    return pa.table({"name": [t.name for t in T.TOOLS], "title": [t.title for t in T.TOOLS],
                     "description": [t.description for t in T.TOOLS],
                     "read_only": pa.array([t.read_only for t in T.TOOLS], pa.bool_()),
                     "parameters": [json.dumps(t.parameters) for t in T.TOOLS]}, schema=TOOLS)


def _rows_to_items(table: pa.Table) -> list:
    """Rows of a put table as keep_datasets items (list cells joined, numbers kept)."""
    names = {n.lower(): n for n in table.column_names}
    acc = names.get("accession") or names.get("id")
    if acc is None:
        raise ValueError("the table needs an accession (or id) column")
    out = []
    for row in table.to_pylist():
        it = {}
        for key in ("title", "organism", "tissue", "assay", "disease", "platform", "notes", "n_cells", "n_samples", "year"):
            col = names.get(key) or (names.get("species") if key == "organism" else None)
            if col is None:
                continue
            v = row.get(col)
            if isinstance(v, list):
                v = "; ".join(str(x) for x in v if x is not None)
            if v not in (None, ""):
                it[key] = v
        it["accession"] = str(row.get(acc) or "")
        if it["accession"]:
            out.append(it)
    return out


# ---------------------------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------------------------

if fl is not None:
    class _Auth(fl.ServerMiddleware):
        pass

    class _AuthFactory(fl.ServerMiddlewareFactory):
        def __init__(self, token: str):
            super().__init__()
            self.token = token

        def start_call(self, info, headers):
            import secrets
            vals = headers.get("authorization") or headers.get("Authorization") or []
            for v in vals:
                v = v.decode() if isinstance(v, bytes) else str(v)
                if v.startswith("Bearer ") and secrets.compare_digest(v[7:].strip(), self.token):
                    return _Auth()
            raise fl.FlightUnauthenticatedError("send the interface's token: authorization: Bearer <token>")

    class FlightService(fl.FlightServerBase):
        """Arrow Flight over the interface's session (see the module's docstring)."""

        def __init__(self, session, location: str = "grpc://127.0.0.1:8815", token: Optional[str] = None, **kw):
            mw = {"auth": _AuthFactory(token)} if token else {}
            super().__init__(location, middleware=mw, **kw)
            self.session = session
            self.location_uri = location.rsplit(":", 1)[0] + f":{self.port}"

        # ---- tables ----
        def _console(self):
            from .console import console_of
            return console_of(self.session)

        def _table(self, name: str) -> pa.Table:
            parts = name.strip("/").split("/", 1)
            head, rest = parts[0], (parts[1] if len(parts) > 1 else "")
            if head == "conversations":
                return _conversations_table(self._console())
            if head == "datasets":
                return _datasets_table(self.session)
            if head == "tools":
                return _tools_table()
            if head in ("leads", "topics"):
                con = self._console()
                conv = con.get(rest) if rest else con.agents()
                return _leads_table(conv) if head == "leads" else _topics_table(conv)
            raise KeyError(f"no table {name!r}: conversations, datasets, tools, leads/<id>, topics/<id>")

        def _name(self, descriptor) -> str:
            if descriptor.descriptor_type == fl.DescriptorType.PATH:
                return "/".join(p.decode() if isinstance(p, bytes) else str(p) for p in descriptor.path)
            cmd = descriptor.command
            return cmd.decode() if isinstance(cmd, bytes) else str(cmd)

        def _info(self, name: str, table: pa.Table):
            desc = fl.FlightDescriptor.for_path(*name.split("/"))
            ep = fl.FlightEndpoint(name.encode(), [self.location_uri])
            return fl.FlightInfo(table.schema, desc, [ep], table.num_rows, table.nbytes)

        def list_flights(self, context, criteria):
            names = ["conversations", "datasets", "tools"]
            for c in self._console().list():
                names.append(f"leads/{c['id']}")
            for n in names:
                try:
                    yield self._info(n, self._table(n))
                except Exception:
                    continue

        def get_flight_info(self, context, descriptor):
            name = self._name(descriptor)
            try:
                return self._info(name, self._table(name))
            except KeyError as e:
                raise fl.FlightServerError(str(e.args[0] if e.args else e))
            except Exception as e:
                raise fl.FlightServerError(_why(e))

        def do_get(self, context, ticket):
            name = ticket.ticket.decode()
            try:
                return fl.RecordBatchStream(self._table(name))
            except KeyError as e:
                raise fl.FlightServerError(str(e.args[0] if e.args else e))
            except Exception as e:
                raise fl.FlightServerError(_why(e))

        def do_put(self, context, descriptor, reader, writer):
            from . import tools as T
            name = self._name(descriptor)
            head, _, cid = name.strip("/").partition("/")
            if head != "leads":
                raise fl.FlightServerError("put a table of datasets to leads/<conversation> (or leads)")
            con = self._console()
            try:
                conv = con.get(cid) if cid else con.agents()
                items = _rows_to_items(reader.read_all())
                kept = conv.keep(items, "flight")
                T._touched(T.Context(self.session, conv, "flight"), conv, kept)
            except Exception as e:
                raise fl.FlightServerError(_why(e))
            writer.write(pa.py_buffer(json.dumps({"kept": kept, "conversation": conv.id}).encode()))

        # ---- tools ----
        def list_actions(self, context):
            from . import tools as T
            out = [fl.ActionType(t.name, t.title + ". " + t.description) for t in T.TOOLS]
            out.append(fl.ActionType("health", "Whether the interface is up, and its versions"))
            out.append(fl.ActionType("harvest", "Read a chat into a conversation's basket: {text, conversation}"))
            return out

        def do_action(self, context, action):
            from . import tools as T
            name = action.type
            raw = action.body.to_pybytes() if action.body is not None else b""
            try:
                args = json.loads(raw.decode("utf-8") or "{}") if raw.strip() else {}
            except ValueError as e:
                raise pa.ArrowInvalid(f"{name}: the body is not JSON ({e})")
            if not isinstance(args, dict):
                raise pa.ArrowInvalid(f"{name} takes a JSON object")
            try:
                if name == "health":
                    import geminga as g

                    from . import __version__
                    out = {"ok": True, "geminga": g.__version__, "geminga_ui": __version__}
                elif name == "harvest":
                    con = self._console()
                    cid = str(args.get("conversation") or "")
                    conv = con.get(cid) if cid else con.agents()
                    out = con.harvest(conv.id, str(args.get("text") or ""), chats=args.get("chats"), source="flight")
                else:
                    out = T.call(T.Context(self.session, None, "flight"), name, args)
            except T.ToolError as e:
                raise pa.ArrowInvalid(str(e))
            except Exception as e:
                raise fl.FlightServerError(_why(e))
            yield fl.Result(pa.py_buffer(json.dumps(out, default=str).encode("utf-8")))
else:                                                       # pragma: no cover
    FlightService = None


def _why(e) -> str:
    from .web import HTTPError
    if isinstance(e, HTTPError):
        return e.message
    return f"{type(e).__name__}: {e}"


def serve_flight(session, host: str = "127.0.0.1", port: int = 8815, token: Optional[str] = None):
    """Start the Flight service on a thread of its own; returns it (`.location_uri`, `.shutdown()`)."""
    _need()
    shown = "[" + host + "]" if ":" in host else host
    svc = FlightService(session, f"grpc://{shown}:{int(port)}", token=token)
    t = threading.Thread(target=svc.serve, name="geminga-ui-flight", daemon=True)
    t.start()
    svc._thread = t
    return svc


# ---------------------------------------------------------------------------------------------
# A small client
# ---------------------------------------------------------------------------------------------

class FlightAgent:
    """What an agent needs: call a tool, read a table, put datasets in a basket."""

    def __init__(self, location: str, token: str = ""):
        _need()
        self.client = fl.connect(location)
        self.options = fl.FlightCallOptions(headers=[(b"authorization", f"Bearer {token}".encode())] if token else [])

    def actions(self) -> list:
        return [(a.type, a.description) for a in self.client.list_actions(options=self.options)]

    def call(self, tool: str, **args) -> dict:
        res = list(self.client.do_action(fl.Action(tool, json.dumps(args).encode()), options=self.options))
        return json.loads(res[0].body.to_pybytes()) if res else {}

    def tables(self) -> list:
        return ["/".join(p.decode() for p in f.descriptor.path) for f in self.client.list_flights(options=self.options)]

    def table(self, name: str) -> pa.Table:
        return self.client.do_get(fl.Ticket(name.encode()), options=self.options).read_all()

    def put_leads(self, table: pa.Table, conversation: str = "") -> dict:
        desc = fl.FlightDescriptor.for_path("leads", *([conversation] if conversation else []))
        writer, meta = self.client.do_put(desc, table.schema, options=self.options)
        writer.write_table(table)
        writer.done_writing()
        buf = meta.read()
        writer.close()
        return json.loads(buf.to_pybytes()) if buf is not None else {}

    def close(self) -> None:
        self.client.close()


def connect(location: str, token: str = "") -> FlightAgent:
    return FlightAgent(location, token)
