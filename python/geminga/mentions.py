"""Datasets named in a conversation: their accession numbers and what was said about each.

Ask Claude, Gemini or ChatGPT for "Visium datasets of human glioblastoma" and the answer is a
list of studies — a GEO series here, a Zenodo DOI there, the organism and the assay in a table
row or a bullet, the cell count in a sentence. This module reads that conversation back and
turns it into *leads*: one per dataset, with every accession that belongs to it and the facets
the text gave (organism, tissue, assay, disease, platform, cells, samples, year, authors), plus
who named it — you, or the model.

    leads = g.datasets_in("conversations.json")       # a Claude or ChatGPT export, or a pasted chat
    for lead in leads:
        print(lead.id, lead.title, lead.organism, lead.assay, lead.said_by)
    g.write_sheet(leads, "wanted.csv")                 # the Inventory reads it as it is

What it reads: Claude and ChatGPT ``conversations.json`` exports (or their zip), Google Takeout's
Gemini activity, lists of ``{"role", "content"}`` messages, a saved chat page (HTML: its tables
and lists are kept), and text or Markdown pasted from any chat window — turns are told apart by
the markers chat windows copy ("You said:", "Claude:", "## Assistant" …), and a text without any
is read as one turn.

Nothing here talks to a network or a model. A model can name an accession that does not exist,
or one that is another dataset than it says; `geminga.check_leads` asks each archive and compares
its record with what was said (`geminga.lookup`).
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Optional, Sequence

from .harmonize import Vocabulary
from .orchestrate import _ACC_PATTERNS, _UNITS, Accession, _first_int, find_accessions

__all__ = ["Turn", "Chat", "Lead", "read_chats", "read_chat", "datasets_in", "write_sheet",
           "leads_table", "html_to_text", "LEAD_COLUMNS", "repository_of"]


# ---------------------------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------------------------

@dataclass
class Turn:
    """One message: who said it ("user", "assistant", or "" when the text does not say)."""
    role: str
    text: str
    model: str = ""
    time: str = ""


@dataclass
class Chat:
    """A conversation, as turns in order."""
    turns: list
    title: str = ""
    source: str = ""
    format: str = ""

    def text(self) -> str:
        return "\n\n".join(t.text for t in self.turns)

    def __repr__(self) -> str:
        roles = {}
        for t in self.turns:
            roles[t.role or "?"] = roles.get(t.role or "?", 0) + 1
        return f"Chat({self.title or self.source or 'pasted'!r}, {len(self.turns)} turns {roles}, {self.format})"


def _is_path(s) -> bool:
    if isinstance(s, os.PathLike):
        return True
    if not isinstance(s, str) or "\n" in s or len(s) > 4096 or not s.strip():
        return False
    try:
        return os.path.isfile(os.path.expanduser(s))
    except (OSError, ValueError):
        return False


def _read_text(path: str) -> str:
    path = os.path.expanduser(os.fspath(path))
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            pick = [n for n in names if os.path.basename(n) == "conversations.json"]
            if not pick:
                pick = [n for n in names if n.lower().endswith((".json", ".md", ".txt", ".html", ".htm"))]
            if not pick:
                raise ValueError(f"{os.path.basename(path)} holds no conversation (no .json, .md, .txt or .html)")
            if len(pick) == 1:
                return z.read(pick[0]).decode("utf-8", "replace")
            # several files: each read on its own and joined, JSON ones as a JSON list
            parts = [z.read(n).decode("utf-8", "replace") for n in pick]
            if all(n.lower().endswith(".json") for n in pick):
                merged = []
                for p in parts:
                    try:
                        d = json.loads(p)
                    except ValueError:
                        continue
                    merged.extend(d if isinstance(d, list) else [d])
                return json.dumps(merged)
            return "\n\n".join(parts)
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:2] == b"\x1f\x8b":
        import gzip
        data = gzip.decompress(data)
    return data.decode("utf-8", "replace")


def read_chats(source) -> list:
    """Every conversation in `source`: a path (JSON export, zip, HTML, Markdown, text), the text
    itself, bytes, parsed JSON, a :class:`Chat`, or a list of them."""
    if isinstance(source, Chat):
        return [source]
    if isinstance(source, (list, tuple)) and source and all(isinstance(c, Chat) for c in source):
        return list(source)
    if isinstance(source, (dict, list)):
        return _from_json(source, "") or []
    label = ""
    if isinstance(source, bytes):
        text = source.decode("utf-8", "replace")
    elif _is_path(source):
        label = os.fspath(source)
        text = _read_text(label)
    else:
        text = "" if source is None else str(source)
    stripped = text.lstrip()
    if stripped[:1] in ("[", "{"):
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if data is not None:
            chats = _from_json(data, label)
            if chats:
                return chats
    fmt = "text"
    if _looks_html(stripped):
        text, fmt = html_to_text(text), "html"
    elif re.search(r"(?m)^\s*(#{1,6}\s|\|.*\|\s*$|[-*]\s)", text):
        fmt = "markdown"
    return [_from_text(text, label, fmt)]


def read_chat(source) -> Chat:
    """One conversation: the only one in `source`, or all of them joined in order."""
    chats = read_chats(source)
    if len(chats) == 1:
        return chats[0]
    turns = [t for c in chats for t in c.turns]
    return Chat(turns, title=f"{len(chats)} conversations", source=chats[0].source if chats else "",
                format=chats[0].format if chats else "")


# ---- JSON exports ------------------------------------------------------------------------------

def _parts_text(content) -> str:
    """Text out of a message's content, whatever shape it takes (a string, a list of parts, a
    dict with parts) — tool calls and images are left out."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("parts"), list):
            return _parts_text(content["parts"])
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), (str, list)):
            return _parts_text(content["content"])
        return ""
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and p.get("type", "text") in ("text", "output_text", "input_text", None):
                t = p.get("text")
                if isinstance(t, str):
                    out.append(t)
        return "\n".join(x for x in out if x)
    return ""


_ROLE = {"human": "user", "user": "user", "you": "user", "prompt": "user",
         "assistant": "assistant", "model": "assistant", "ai": "assistant", "bot": "assistant",
         "claude": "assistant", "chatgpt": "assistant", "gemini": "assistant"}


def _role(r) -> str:
    return _ROLE.get(str(r or "").strip().lower(), "")


def _from_json(data, label: str) -> list:
    """Chats out of the JSON shapes chat services export."""
    items = data if isinstance(data, list) else [data]
    chats: list = []
    # a list of plain messages: one conversation
    if items and all(isinstance(m, dict) and "role" in m and ("content" in m or "text" in m) for m in items):
        turns = [Turn(_role(m.get("role")) or str(m.get("role") or ""),
                      _parts_text(m.get("content", m.get("text")))) for m in items]
        turns = [t for t in turns if t.text.strip() and t.role != "system"]
        return [Chat(turns, source=label, format="messages")] if turns else []
    for it in items:
        if not isinstance(it, dict):
            continue
        if isinstance(it.get("chat_messages"), list):                          # Claude export
            turns = []
            for m in it["chat_messages"]:
                text = m.get("text") or _parts_text(m.get("content"))
                if text and text.strip():
                    turns.append(Turn(_role(m.get("sender")), text, time=str(m.get("created_at") or "")))
            if turns:
                chats.append(Chat(turns, title=str(it.get("name") or ""), source=label, format="claude"))
        elif isinstance(it.get("mapping"), dict):                              # ChatGPT export
            turns = _chatgpt_turns(it)
            if turns:
                chats.append(Chat(turns, title=str(it.get("title") or ""), source=label, format="chatgpt"))
        elif isinstance(it.get("messages"), list):                             # {"messages": [...]}
            sub = _from_json(it["messages"], label)
            for c in sub:
                c.title = str(it.get("title") or it.get("name") or c.title)
            chats.extend(sub)
        elif str(it.get("title") or "").startswith("Prompted ") or "safeHtmlItem" in it:   # Gemini Takeout
            prompt = str(it.get("title") or "")[len("Prompted "):].strip()
            reply = "\n\n".join(html_to_text(h.get("html", "")) for h in (it.get("safeHtmlItem") or [])
                                if isinstance(h, dict))
            turns = [Turn("user", prompt)] if prompt else []
            if reply.strip():
                turns.append(Turn("assistant", reply, model="gemini", time=str(it.get("time") or "")))
            if turns:
                chats.append(Chat(turns, title=prompt[:80], source=label, format="gemini"))
    if chats and all(c.format == "gemini" for c in chats):
        chats.reverse()                                     # Takeout lists the newest first
    return chats


def _chatgpt_turns(conv: dict) -> list:
    mapping = conv["mapping"]
    node = conv.get("current_node")
    path = []
    seen = set()
    while node and node in mapping and node not in seen:   # the branch the user ended on
        seen.add(node)
        path.append(node)
        node = mapping[node].get("parent")
    if not path:                                           # no current node: time order
        path = sorted(mapping, key=lambda k: ((mapping[k].get("message") or {}).get("create_time") or 0))
    else:
        path.reverse()
    turns = []
    for k in path:
        m = (mapping.get(k) or {}).get("message") or {}
        role = _role((m.get("author") or {}).get("role"))
        if role not in ("user", "assistant"):
            continue
        text = _parts_text(m.get("content"))
        if text.strip():
            turns.append(Turn(role, text, model=str((m.get("metadata") or {}).get("model_slug") or "")))
    return turns


# ---- HTML --------------------------------------------------------------------------------------

def _looks_html(s: str) -> bool:
    head = s[:2000].lower()
    return head.startswith(("<!doctype html", "<html")) or bool(re.search(r"<(p|div|table|ul|ol|li|h[1-6])[\s>]", head))


class _HTMLText(HTMLParser):
    """Visible text, with the structure the reader needs: paragraphs, list items as "- ",
    headings as "#", table rows as "| a | b |" (header row followed by a separator), and a link's
    address after its text when the text does not already show it."""
    _BLOCK = {"p", "div", "section", "article", "blockquote", "pre", "br", "ul", "ol", "header", "footer", "main"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list = []
        self.skip = 0
        self.href: list = []
        self.row: Optional[list] = None
        self.rows_in_table: list = []
        self.cell: Optional[list] = None

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg", "head"):
            self.skip += 1
            return
        a = dict(attrs)
        if tag == "table":
            self.out.append("\n")
            self.rows_in_table.append(0)
        elif tag in self._BLOCK:
            self.out.append("\n")
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n" + "#" * int(tag[1]) + " ")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "a":
            self.href.append(a.get("href") or "")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg", "head"):
            self.skip = max(0, self.skip - 1)
            return
        if tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            cells = [c.replace("|", "/") for c in self.row]
            self.out.append("\n| " + " | ".join(cells) + " |")
            if self.rows_in_table:
                if self.rows_in_table[-1] == 0:
                    self.out.append("\n|" + "|".join(" --- " for _ in cells) + "|")
                self.rows_in_table[-1] += 1
            self.row = None
        elif tag == "table":
            if self.rows_in_table:
                self.rows_in_table.pop()
            self.out.append("\n")
        elif tag == "a" and self.href:
            href = self.href.pop()
            if href.startswith(("http://", "https://", "ftp://")):
                target = self.cell if self.cell is not None else self.out
                shown = "".join(target[-8:])
                if href not in shown:
                    target.append(f" ({href})")
        elif tag in self._BLOCK or tag in ("h1", "h2", "h3", "h4", "h5", "h6", "li"):
            self.out.append("\n")

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif self.rows_in_table and not data.strip():
            return                                       # the space between a table's rows
        else:
            self.out.append(data)


def html_to_text(markup: str) -> str:
    """A page's visible text, keeping its tables, lists and headings in Markdown form."""
    p = _HTMLText()
    try:
        p.feed(markup or "")
        p.close()
    except Exception:
        pass
    text = "".join(p.out)
    lines = [ln.rstrip() for ln in text.splitlines()]
    out, blank = [], 0
    for ln in lines:
        if not ln.strip():
            blank += 1
            if blank <= 1:
                out.append("")
            continue
        blank = 0
        out.append(re.sub(r"[ \t]+", " ", ln))
    return "\n".join(out).strip()


# ---- text --------------------------------------------------------------------------------------

_USER_WORDS = r"you|user|human|prompt|question|me"
_BOT_WORDS = (r"assistant|ai|claude|chatgpt|gpt-?[\w.]*|gemini|bard|copilot|perplexity|model|llama|"
              r"mistral|deepseek|grok|qwen")
#: Words that are a speaker only when they stand alone on their line ("Model:" can also start
#: an ordinary sentence of a dataset's description).
_LONE_WORDS = {"prompt", "question", "me", "ai", "model"}
_MARK = re.compile(
    rf"^\s{{0,3}}(?:#{{1,4}}\s*)?(?:\*\*|__)?\s*(?P<who>(?:{_USER_WORDS}|{_BOT_WORDS})(?:\s+said)?)\s*(?:\*\*|__)?"
    rf"\s*(?:[:：]|$)\s*(?:\*\*|__)?\s*(?P<rest>.*)$", re.I)


def _from_text(text: str, label: str, fmt: str) -> Chat:
    turns: list = []
    role, buf, marks = "", [], 0
    for line in text.splitlines():
        m = _MARK.match(line)
        if m and m.group("rest") and m.group("who").lower() in _LONE_WORDS:
            m = None
        if m and (m.group("rest") or not line.strip().endswith((".", ","))) and len(line) < 200:
            who = m.group("who").lower().replace(" said", "").strip()
            r = "user" if re.fullmatch(_USER_WORDS, who) else "assistant"
            if buf and "".join(buf).strip():
                turns.append(Turn(role, "\n".join(buf).strip()))
            role, buf, marks = r, [], marks + 1
            if m.group("rest"):
                buf.append(m.group("rest"))
            continue
        buf.append(line)
    if buf and "\n".join(buf).strip():
        turns.append(Turn(role, "\n".join(buf).strip()))
    if marks < 2:                                          # one marker is not a conversation
        return Chat([Turn("", text.strip())] if text.strip() else [], source=label, format=fmt)
    return Chat(turns, source=label, format=fmt)


# ---------------------------------------------------------------------------------------------
# Accessions with their places in the text
# ---------------------------------------------------------------------------------------------

_L = r"(?<![A-Za-z0-9])"
_R = r"(?![A-Za-z0-9])"
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"

#: Patterns the inventory's accession table does not have: places that name a dataset by a UUID
#: in an address, project codes, and the references (PubMed) that come with them.
_EXTRA = [
    (re.compile(r"cellxgene\.cziscience\.com/collections/(" + _UUID + ")", re.I), "cellxgene_collection"),
    (re.compile(r"cellxgene\.cziscience\.com/(?:e/|datasets/|d/)(" + _UUID + ")", re.I), "cellxgene_dataset"),
    (re.compile(r"humancellatlas\.org/(?:explore/)?projects/(" + _UUID + ")", re.I), "hca_project"),
    (re.compile(_L + r"(TCGA-[A-Z]{2,4})" + _R), "tcga_project"),
    (re.compile(_L + r"([SED]RA\d{6,9})" + _R), "sra_submission"),
]
_PMID = re.compile(r"(?<![A-Za-z0-9])PMID[:\s]*(\d{6,9})(?!\d)", re.I)
_PMCID = re.compile(_L + r"(PMC\d{5,9})" + _R)

#: DOI prefixes that name data rather than papers.
_DATA_DOI = ("10.5281/", "10.6084/", "10.17632/", "10.5061/", "10.7910/", "10.5524/", "10.6019/", "10.25345/")

#: Accession kinds that name a whole dataset (a study, a series, a collection); the others —
#: runs, samples, files, platforms — belong to the dataset named beside them.
_TOP = {"geo_series", "geo_dataset", "sra_study", "bioproject", "arrayexpress", "ega_study", "ega_dataset",
        "dbgap", "cngb", "gsa", "gsa_human", "gsa_project", "omix", "stomics", "scp", "duos", "openneuro",
        "pride", "synapse", "metabolights", "zenodo_doi", "figshare_doi", "mendeley_doi", "data_doi",
        "cellxgene_collection", "cellxgene_dataset", "hca_project", "tcga_project", "sra_submission", "data_url",
        "kaggle", "figshare_url", "mendeley_url", "nitrc"}

#: Where a dataset lives, by accession kind (or by the host of an address).
_REPO = {
    "geo_series": "GEO", "geo_sample": "GEO", "geo_dataset": "GEO", "geo_platform": "GEO",
    "sra_run": "SRA", "sra_experiment": "SRA", "sra_study": "SRA", "sra_sample": "SRA", "sra_submission": "SRA",
    "bioproject": "BioProject", "biosample": "BioSample", "arrayexpress": "ArrayExpress",
    "ega_study": "EGA", "ega_dataset": "EGA", "ega_file": "EGA", "dbgap": "dbGaP", "duos": "DUOS",
    "cngb": "CNGB", "stomics": "STOmics", "gsa": "GSA", "gsa_human": "GSA-Human", "gsa_project": "GSA",
    "omix": "OMIX", "scp": "Single Cell Portal", "openneuro": "OpenNeuro", "pride": "PRIDE",
    "synapse": "Synapse", "metabolights": "MetaboLights", "zenodo_doi": "Zenodo", "figshare_doi": "figshare",
    "figshare_url": "figshare", "mendeley_doi": "Mendeley Data", "mendeley_url": "Mendeley Data",
    "cellxgene_collection": "CELLxGENE", "cellxgene_dataset": "CELLxGENE", "hca_project": "Human Cell Atlas",
    "tcga_project": "TCGA (GDC)", "kaggle": "Kaggle", "nitrc": "NITRC", "data_doi": "DOI",
}
_DATA_HOSTS = (
    ("cellxgene.cziscience.com", "CELLxGENE"), ("humancellatlas.org", "Human Cell Atlas"),
    ("singlecell.broadinstitute.org", "Single Cell Portal"), ("ncbi.nlm.nih.gov/geo", "GEO"),
    ("ncbi.nlm.nih.gov/sra", "SRA"), ("ncbi.nlm.nih.gov/bioproject", "BioProject"), ("ebi.ac.uk/ena", "ENA"),
    ("ebi.ac.uk/biostudies", "BioStudies"), ("ebi.ac.uk/arrayexpress", "ArrayExpress"), ("ebi.ac.uk/pride", "PRIDE"),
    ("ebi.ac.uk/metabolights", "MetaboLights"), ("ega-archive.org", "EGA"), ("zenodo.org", "Zenodo"),
    ("figshare.com", "figshare"), ("db.cngb.org", "CNGB"), ("stomics", "STOmics"), ("synapse.org", "Synapse"),
    ("openneuro.org", "OpenNeuro"), ("gdc.cancer.gov", "GDC"), ("kaggle.com/datasets", "Kaggle"),
    ("huggingface.co/datasets", "Hugging Face"), ("10xgenomics.com/datasets", "10x Genomics"),
    ("10xgenomics.com/resources/datasets", "10x Genomics"), ("datadryad.org", "Dryad"), ("dataverse", "Dataverse"),
    ("data.mendeley.com", "Mendeley Data"), ("gigadb.org", "GigaDB"), ("cancerimagingarchive.net", "TCIA"),
    ("brain-map.org", "Allen Brain Map"), ("idr.openmicroscopy.org", "IDR"), ("nemoarchive.org", "NeMO"),
    ("ngdc.cncb.ac.cn", "NGDC"), ("spatialresearch.org", "Spatial Research"), ("nitrc.org", "NITRC"),
    ("cgga.org.cn", "CGGA"), ("depmap.org", "DepMap"), ("gtexportal.org", "GTEx"), ("pdc.cancer.gov", "PDC"),
    ("cbioportal.org", "cBioPortal"), ("xenabrowser.net", "UCSC Xena"), ("physionet.org", "PhysioNet"),
    ("ida.loni.usc.edu", "LONI IDA"), ("massive.ucsd.edu", "MassIVE"), ("proteomexchange.org", "ProteomeXchange"),
)


def repository_of(acc: Accession) -> str:
    """The archive an accession belongs to ("GEO", "Zenodo", "CELLxGENE" …)."""
    if acc.kind in _REPO:
        return _REPO[acc.kind]
    low = acc.id.lower()
    for host, name in _DATA_HOSTS:
        if host in low:
            return name
    if acc.kind == "doi":
        return "DOI"
    return "web" if low.startswith(("http://", "https://", "ftp://")) else ""


@dataclass
class _Hit:
    start: int
    end: int
    acc: Accession
    top: bool


def _data_host(url: str) -> str:
    low = url.lower()
    for host, name in _DATA_HOSTS:
        if host in low:
            return name
    return ""


def _scan(text: str) -> tuple:
    """(hits, references) in a text: data accessions with their spans, and paper references
    (DOIs, PubMed and PMC ids) by kind."""
    hits: list = []
    refs = {"doi": [], "pmid": [], "pmcid": []}
    taken: list = []                                       # spans already claimed by an accession

    def overlaps(a, b):
        return any(not (b <= s or a >= e) for s, e in taken)

    low = text.lower()
    for rx, kind in _EXTRA:
        for m in rx.finditer(text):
            raw = m.group(1)
            raw = raw.lower() if kind.startswith(("cellxgene", "hca")) else raw.upper()
            hits.append(_Hit(m.start(1), m.end(1), Accession(raw, kind), kind in _TOP))
            taken.append((m.start(1), m.end(1)))
    for rx, _kind, _case, hint in _ACC_PATTERNS:
        if hint not in low:
            continue
        for m in rx.finditer(text):
            s, e = m.start(), m.end()
            if hint == "://":                              # an address: last, after what it carries
                url = m.group(1).rstrip(".)")
                inside = [h for h in hits if s <= h.start and h.end <= e]
                for h in inside:
                    h.acc.context = h.acc.context or url
                if inside or overlaps(s, e) or url.lower().split("//", 1)[-1].startswith(("doi.org/", "dx.doi.org/")):
                    continue
                host = _data_host(url)
                if host:                                   # a data portal's page: a lead of its own
                    hits.append(_Hit(s, e, Accession(url, "data_url"), True))
                    taken.append((s, e))
                continue
            if overlaps(s, e):
                continue
            got = find_accessions(m.group(0))
            if not got:
                continue
            acc = got[0]
            if acc.kind == "doi":
                if any(acc.id.lower().startswith(p) for p in _DATA_DOI):
                    acc = Accession(acc.id, "data_doi")
                else:
                    if acc.id not in refs["doi"]:
                        refs["doi"].append(acc.id)
                    taken.append((s, e))
                    continue
            top = acc.kind in _TOP or (acc.kind == "cngb" and acc.id.startswith("CNP"))
            hits.append(_Hit(s, e, Accession(acc.id, acc.kind), top))
            taken.append((s, e))
    for m in _PMID.finditer(text):
        if m.group(1) not in refs["pmid"]:
            refs["pmid"].append(m.group(1))
    for m in _PMCID.finditer(text):
        if m.group(1) not in refs["pmcid"]:
            refs["pmcid"].append(m.group(1))
    hits.sort(key=lambda h: h.start)
    # one accession named twice in the same text is one hit
    out, seen = [], set()
    for h in hits:
        k = h.acc.id.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(h)
    return out, refs


# ---------------------------------------------------------------------------------------------
# Blocks of a turn: sections, list items, paragraphs, table rows
# ---------------------------------------------------------------------------------------------

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_BOLD_LINE = re.compile(r"^\s{0,3}(?:\d+[.)]\s*)?(\*\*|__)(.+?)\1\s*:?\s*$")
_ITEM = re.compile(r"^(\s*)(?:[-*•+]|\d+[.)])\s+")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass
class _Block:
    kind: str                     # "item" | "para" | "row"
    text: str
    section: str
    row: Optional[dict] = None


def _cells(line: str) -> list:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", s)]


def _sections(text: str) -> list:
    """[(heading, [blocks])] for a turn's text."""
    lines = text.splitlines()
    out: list = []
    heading, blocks = "", []
    i, n = 0, len(lines)
    para: list = []
    item: Optional[list] = None

    def flush():
        nonlocal para, item
        if item:
            blocks.append(_Block("item", "\n".join(item).strip(), heading))
        if para and "\n".join(para).strip():
            blocks.append(_Block("para", "\n".join(para).strip(), heading))
        para, item = [], None

    while i < n:
        line = lines[i]
        if _FENCE.match(line):                              # a code block: one paragraph
            flush()
            j = i + 1
            while j < n and not _FENCE.match(lines[j]):
                j += 1
            blocks.append(_Block("para", "\n".join(lines[i + 1:j]), heading))
            i = j + 1
            continue
        h = _HEADING.match(line) or (_BOLD_LINE.match(line) if not _ITEM.match(line) else None)
        if h:
            flush()
            if blocks or heading:
                out.append((heading, blocks))
            heading = _clean(h.group(2))
            blocks = []
            if _scan(heading)[0]:                           # "### GSE131928 — Neftel et al. 2019"
                blocks.append(_Block("item", heading, heading))
            i += 1
            continue
        if line.strip().startswith("|") and i + 1 < n and _TABLE_SEP.match(lines[i + 1]):
            flush()
            header = [_clean(c) for c in _cells(line)]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                cells = _cells(lines[i])
                row = {header[k] if k < len(header) and header[k] else f"column {k + 1}": cells[k]
                       for k in range(len(cells))}
                text_row = " | ".join(f"{k}: {v}" for k, v in row.items() if v)
                blocks.append(_Block("row", text_row, heading, row))
                i += 1
            continue
        m = _ITEM.match(line)
        if m:
            indent = len(m.group(1).expandtabs(4))
            if indent < 2 or item is None:                  # a new top-level item
                flush()
                item = [line.strip()]
            else:                                           # nested: part of the item above
                item.append(line.strip())
            i += 1
            continue
        if not line.strip():
            if item is not None:
                # an item continues past a blank line only through indented lines
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                if j < n and lines[j].startswith(("  ", "\t")) and not _ITEM.match(lines[j]):
                    i = j
                    continue
            flush()
            i += 1
            continue
        if item is not None and (line.startswith(("  ", "\t")) or not para):
            item.append(line.strip())
        else:
            if item is not None:
                flush()
            para.append(line)
        i += 1
    flush()
    if blocks or heading:
        out.append((heading, blocks))
    return out


# ---------------------------------------------------------------------------------------------
# What a block says about a dataset
# ---------------------------------------------------------------------------------------------

_V = Vocabulary()
_MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_AUTHORS = re.compile(r"([A-Z][A-Za-z'’\-]+(?:\s+(?:et\s+al\.?|and\s+[A-Z][A-Za-z'’\-]+|&\s+[A-Z][A-Za-z'’\-]+)))"
                      r"[,\s]*\(?((?:19|20)\d{2})\)?")
_YEAR_ONLY = re.compile(r"(?<!\d)\(((?:19|20)\d{2})\)(?!\d)")
_SENT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\"'“])")


def _clean(s: str) -> str:
    """Plain words from a Markdown fragment: links to their text, no emphasis or code marks, no
    list numbering."""
    s = _MD_LINK.sub(lambda m: m.group(1), str(s or ""))
    s = re.sub(r"(\*\*|__|`|~~)", "", s)
    s = re.sub(r"^\s*(?:[-*•+]|\d+[.)])\s+", "", s)
    s = re.sub(r"^\s*#+\s*", "", s)
    return " ".join(s.split()).strip(" :-—–|")


def _facets(text: str) -> dict:
    """Facets named in free text. Synonyms of one or two letters ('ms', 'hs', 'mm') count only
    in capitals as a word of their own — 'MS', not '5 ms' or '2 mm'."""
    out = {}
    s = " ".join(str(text or "").split())
    if not s:
        return out

    def keep(table):
        rx_hits = _V._matches(table, s.lower())
        labels = []
        for _start, syn, label in sorted(rx_hits):
            if len(syn) <= 2 or syn.isdigit():
                if syn.isdigit() or not re.search(r"(?<![A-Za-z0-9])" + re.escape(syn.upper()) + r"(?![A-Za-z0-9])", s):
                    continue
            if label not in labels:
                labels.append(label)
        return labels

    out["organism"] = keep("organism")
    out["tissue"] = keep("tissue")
    out["assay"] = []
    assays = keep("assay")
    # the measurement first: CROP-seq *is* scRNA-seq with guides, so a wrapper is not the primary assay
    wrappers = ("Perturb-seq", "CROP-seq", "Perturb-CITE-seq", "TAP-seq", "ECCITE-seq", "pooled CRISPR screen",
                "arrayed CRISPR")
    out["assay"] = [a for a in assays if a not in wrappers] + [a for a in assays if a in wrappers]
    dis = keep("disease")
    if len(dis) > 1 and "healthy" in dis:
        dis = [d for d in dis if d != "healthy"] + ["healthy"]
    out["disease"] = dis
    out["platform"] = keep("platform")
    out["n_cells"] = _first_int(s, _UNITS["n_cells"], require_unit=True)
    out["n_samples"] = _first_int(s, _UNITS["n_samples"], require_unit=True)
    m = _AUTHORS.search(s)
    if m:
        out["authors"], out["year"] = " ".join(m.group(1).split()), int(m.group(2))
    else:
        y = _YEAR_ONLY.search(s)
        if y:
            out["year"] = int(y.group(1))
    # "Cells: ~1.1 million", "Organism: human": a description's own fields say it best
    for line in str(text or "").splitlines():
        key = _field_key(line)
        facet = _FIELD_FACET.get(key) or _FIELD_FACET.get(key.split(" ")[0]) if key else None
        if not facet:
            continue
        value = _clean(line[_FIELD.match(line).end():])
        if facet in ("n_cells", "n_samples"):
            n = _count(value)
            if n is not None:
                out[facet] = n
            continue
        found = _facets(value)
        vals = found.get(facet) or []
        if facet == "assay":
            plats = [p for p in found.get("platform") or [] if p not in out["platform"]]
            out["platform"] = out["platform"] + plats
        if vals:
            out[facet] = vals + [v for v in out[facet] if v not in vals]
    return out


#: Words that start a "Key: value" line of a dataset's description rather than name it.
_FIELD_KEYS = {"accession", "accessions", "accession number", "accession numbers", "geo", "sra", "ena", "id", "ids",
               "link", "links", "url", "data", "dataset", "datasets", "source", "repository", "database", "doi",
               "paper", "reference", "citation", "study", "organism", "species", "tissue", "tissues", "assay",
               "assays", "technology", "technologies", "platform", "method", "modality", "modalities", "cells",
               "cell count", "number of cells", "samples", "sample size", "patients", "donors", "size", "scale",
               "disease", "condition", "notes", "note", "access", "format", "formats", "why", "relevance",
               "description", "summary", "year", "authors", "publication", "available", "availability",
               "cell types", "resolution", "status", "where", "host", "type", "data type", "raw data", "processed data",
               "resource", "collection", "portal", "atlas", "project", "cohort", "name", "count", "number of samples",
               "number of patients", "cell number", "spots", "nuclei", "sequencing", "chemistry", "instrument",
               "sample", "subjects", "individuals", "file", "files", "download", "archive", "accession id"}

#: Field keys that carry one facet's value.
_FIELD_FACET = {
    "organism": "organism", "species": "organism",
    "tissue": "tissue", "tissues": "tissue",
    "assay": "assay", "assays": "assay", "technology": "assay", "technologies": "assay", "method": "assay",
    "modality": "assay", "modalities": "assay", "data type": "assay", "type": "assay", "sequencing": "assay",
    "platform": "platform", "chemistry": "platform", "instrument": "platform",
    "disease": "disease", "condition": "disease",
    "cells": "n_cells", "cell count": "n_cells", "number of cells": "n_cells", "cell number": "n_cells",
    "nuclei": "n_cells", "spots": "n_cells", "size": "n_cells", "scale": "n_cells",
    "samples": "n_samples", "sample size": "n_samples", "patients": "n_samples", "donors": "n_samples",
    "number of samples": "n_samples", "number of patients": "n_samples", "subjects": "n_samples",
    "individuals": "n_samples",
}
_FIELD = re.compile(r"^\s*(?:[-*•+]|\d+[.)])?\s*(?:\*\*|__)?\s*([A-Za-z][A-Za-z /&()'-]{0,30}?)\s*(?:\*\*|__)?"
                    r"\s*[:：]\s*(?:\*\*|__)?")


_COUNT = re.compile(r"(?<![A-Za-z0-9_.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(k|K|M|thousand|million|billion)?(?![A-Za-z0-9])")
_TIMES = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "billion": 1e9}


def _count(text: str) -> Optional[int]:
    """The first count in a value: "~1.1 million" → 1100000, "200k" → 200000, "3,589" → 3589."""
    m = _COUNT.search(str(text or ""))
    if not m:
        return None
    n = float(m.group(1).replace(",", "")) * _TIMES.get(m.group(2) or "", 1)
    return int(round(n))


def _field_key(line: str) -> str:
    """The key of a 'Key: value' line when it is one of the words a description uses."""
    m = _FIELD.match(line)
    if not m:
        return ""
    k = " ".join(m.group(1).lower().split()).strip(" ()")
    return k if k in _FIELD_KEYS or k.split(" ")[0] in _FIELD_KEYS else ""


def _title(block_text: str, hits: Sequence[_Hit], heading: str, kind: str) -> str:
    """A name for the dataset: the heading of a section that describes one dataset; else a bold
    phrase at the start (not a field key such as 'Accession:'); else the words before the first
    accession; else the heading; else the words after the accession."""
    if kind == "section" and heading:
        t = _strip_accessions(heading)
        if len(t) >= 4:
            return t[:120]
    first = block_text.strip().splitlines()[0] if block_text.strip() else ""
    if not _field_key(first):
        m = re.match(r"^\s*(?:[-*•+]|\d+[.)])?\s*(\*\*|__)(.+?)\1", first)
        if m:
            t = _strip_accessions(_clean(m.group(2)))
            if len(t) >= 4:
                return t[:120]
    if hits:
        line_start = block_text.rfind("\n", 0, hits[0].start) + 1
        before = block_text[line_start:hits[0].start]
        # a name in bold, or "Author et al. year", before the accession says it best
        b = re.search(r"(\*\*|__)(.+?)\1", before)
        if b and not _field_key(b.group(2) + ":"):
            t = _strip_accessions(_clean(b.group(2)))
            if len(t) >= 4:
                return t[:120]
        au = _AUTHORS.search(_clean(before))
        if au:
            return f"{' '.join(au.group(1).split())} {au.group(2)}"
        if not _field_key(before + ":") and not _field_key(before):
            t = _strip_accessions(_clean(before))
            t = re.sub(r"(?i)\b(accession|accessions|geo|id|ids|link|data|dataset|available at|deposited (?:in|at|under))"
                       r"\s*[:(]?\s*$", "", t).strip(" :-—–(")
            # "… has scRNA-seq in GSE…": the sentence's tail is not part of the name
            t = re.sub(r"(?i)(?:\s+(?:in|at|from|under|via|see|on|and|of|for|with|is|are|was|were|as|by|the))+\s*$", "", t)
            if len(t) >= 6:
                return t[:120]
    if heading and kind != "row":
        t = _strip_accessions(heading)
        if len(t) >= 4:
            return t[:120]
    after = _clean(block_text[hits[0].end:] if hits else block_text)
    after = re.split(r"[.;\n]", after.strip(" :-—–()"))[0]
    # "GSE… is human Smart-seq2 …": the description, without the verb that introduced it
    after = re.sub(r"(?i)^(?:(?:is|are|was|were|has|have|had|contains?|includes?|holds?|provides?|offers?|"
                   r"with|from|of|for|a|an|the)\s+)+", "", after.strip())
    return _strip_accessions(after)[:120]


def _strip_accessions(t: str) -> str:
    hits, _refs = _scan(t)
    for h in sorted(hits, key=lambda h: -h.start):
        t = t[:h.start] + t[h.end:]
    t = re.sub(r"\(\s*[,;/:]*\s*\)|\[\s*[,;/:]*\s*\]", "", t)
    t = " ".join(t.split()).strip(" :-—–,;/")
    # a bracket left open or closed alone by the cut goes too; balanced ones stay ("(Cell)")
    while t.endswith(("(", "[")):
        t = t[:-1].rstrip(" :-—–,;/")
    while t.startswith((")", "]")):
        t = t[1:].lstrip(" :-—–,;/")
    if t.count("(") > t.count(")") and t.rstrip().endswith(tuple("abcdefghijklmnopqrstuvwxyz.")):
        t = t + ")"
    if t.endswith(")") and t.count(")") > t.count("("):
        t = t[:-1].rstrip()
    return t


def _only_accessions(t: str) -> bool:
    return not _strip_accessions(t)


# ---------------------------------------------------------------------------------------------
# Leads
# ---------------------------------------------------------------------------------------------

@dataclass
class Lead:
    """One dataset named in a conversation."""
    id: str                                              # its main accession
    accessions: list = field(default_factory=list)       # list[Accession], the main one first
    title: str = ""
    organism: list = field(default_factory=list)
    tissue: list = field(default_factory=list)
    assay: list = field(default_factory=list)
    disease: list = field(default_factory=list)
    platform: list = field(default_factory=list)
    n_cells: Optional[int] = None
    n_samples: Optional[int] = None
    year: Optional[int] = None
    authors: str = ""
    doi: str = ""                                        # the paper's
    pmid: str = ""
    urls: list = field(default_factory=list)
    context: str = ""                                    # what was said where it was first named
    section: str = ""
    said_by: list = field(default_factory=list)          # "user", "assistant"
    turns: list = field(default_factory=list)
    mentions: int = 1
    chat: str = ""

    @property
    def repository(self) -> str:
        return repository_of(self.accessions[0]) if self.accessions else ""

    @property
    def kind(self) -> str:
        return self.accessions[0].kind if self.accessions else ""

    def accession_ids(self) -> list:
        return [a.id for a in self.accessions]

    def text(self) -> str:
        """What the conversation said about it, as one text — for keywords and topics. Fields
        end with a full stop, so no two-word term is made across two of them."""
        # a table row's context reads "Study: … | Assay: … | Size: …": the column names are not what it is about
        context = re.sub(r"(^|\|\s*|;\s*)[A-Za-z][\w ()/.-]{0,30}:\s+", r"\1", self.context).replace(" | ", ". ")
        parts = [self.title, self.section, context, ", ".join(self.assay), ", ".join(self.tissue),
                 ", ".join(self.disease)]
        return ". ".join(x.strip(" .") for x in parts if x and x.strip(" ."))

    def to_row(self) -> dict:
        """A row the Inventory reads (`geminga.read_descriptions` knows every column name)."""
        ref = ", ".join(x for x in (self.authors, str(self.year or "")) if x)
        return {
            "id": self.id, "title": self.title, "accession": "; ".join(self.accession_ids()),
            "species": "; ".join(self.organism), "tissue": "; ".join(self.tissue),
            "modalities": "; ".join(self.assay), "disease": "; ".join(self.disease),
            "platform": "; ".join(self.platform),
            "n_cells": "" if self.n_cells is None else self.n_cells,
            "n_samples": "" if self.n_samples is None else self.n_samples,
            "reference": ref, "doi": self.doi, "notes": self.context[:500],
            "said_by": "+".join(self.said_by), "source": self.chat,
        }

    def to_dict(self) -> dict:
        d = self.to_row()
        d.update({"accessions": [{"id": a.id, "kind": a.kind, "repository": repository_of(a)} for a in self.accessions],
                  "repository": self.repository, "kind": self.kind, "organism": self.organism,
                  "tissue": self.tissue, "assay": self.assay, "disease": self.disease, "platform": self.platform,
                  "year": self.year, "authors": self.authors, "pmid": self.pmid, "urls": self.urls,
                  "context": self.context, "section": self.section, "said_by": self.said_by,
                  "turns": self.turns, "mentions": self.mentions, "chat": self.chat,
                  "n_cells": self.n_cells, "n_samples": self.n_samples})
        return d

    def __repr__(self) -> str:
        facts = ", ".join(x for x in ("/".join(self.organism), "/".join(self.assay), "/".join(self.tissue)) if x)
        return f"Lead({self.id}, {self.title[:40]!r}{', ' + facts if facts else ''})"


#: The sheet `write_sheet` writes, in this order.
LEAD_COLUMNS = ("id", "title", "accession", "species", "tissue", "modalities", "disease", "platform",
                "n_cells", "n_samples", "reference", "doi", "notes", "said_by", "source")


def _units(blocks: list, heading: str) -> list:
    """(text, hits, refs, kind, row) for each dataset a section names.

    A section is one dataset when it has one block with accessions, or when its accessions sit
    in 'Key: value' lines ("Accession: GSE…", "SRA: SRP…") without a kind repeating — then the
    unit is the whole section, so the organism and assay bullets beside the accession count.
    Otherwise each block with accessions is a dataset, and a block naming several of one kind
    (two GEO series in a sentence) is split into its sentences. Table rows are datasets each."""
    scanned = [(b, *_scan(b.text)) for b in blocks]
    units = [(b.text, h, r, "row", b.row) for b, h, r in scanned if b.kind == "row" and h]
    rest = [(b, h, r) for b, h, r in scanned if b.kind != "row"]
    acc_rest = [(b, h, r) for b, h, r in rest if h]
    if not acc_rest:
        return units
    tops: dict = {}
    for _b, h, _r in acc_rest:
        for x in h:
            if x.top:
                tops.setdefault(x.acc.kind, set()).add(x.acc.id.lower())
    repeated = any(len(v) > 1 for v in tops.values())
    fields = all(_field_key(b.text.splitlines()[0]) for b, _h, _r in acc_rest)
    # blocks naming only runs, samples or platforms belong to the dataset beside them
    with_top = [b for b, h, _r in acc_rest if any(x.top for x in h)]
    if not repeated and (len(with_top) <= 1 or fields):
        text = "\n".join(b.text for b, _h, _r in rest)
        hits, refs = _scan(text)
        units.append((text, hits, refs, "section", None))
        return units
    # each block with accessions is a dataset; the 'Key: value' blocks next to it (organism,
    # cells …) describe it — those after it, or those before it when they lead the section
    pending: list = []
    last = None
    for b, h, r in rest:
        if not h:
            if _field_key(b.text.splitlines()[0]):
                if last is not None:
                    t, lh, lr, lk, _ = units[last]
                    units[last] = (t + "\n" + b.text, lh, lr, lk, None)
                else:
                    pending.append(b.text)
            else:
                last = None
            continue
        if last is not None and not any(x.top for x in h):        # runs or samples of the one above
            t, _lh, _lr, lk, _ = units[last]
            t = t + "\n" + b.text
            units[last] = (t, *_scan(t), lk, None)
            continue
        kinds: dict = {}
        for x in h:
            if x.top:
                kinds[x.acc.kind] = kinds.get(x.acc.kind, 0) + 1
        if not any(c > 1 for c in kinds.values()):
            text = "\n".join(pending + [b.text])
            pending = []
            hits, refs = _scan(text) if len(text) != len(b.text) else (h, r)
            units.append((text, hits, refs, b.kind, None))
            last = len(units) - 1
            continue
        pending, last = [], None
        for sent in _SENT.split(b.text):
            sh, sr = _scan(sent)
            if sh:
                units.append((sent, sh, sr, "sentence", None))
    return units


#: Kinds that name a resource of their own (a portal's page, an atlas collection): beside a
#: study's accessions they are another dataset, not another copy of the same one.
_SEPARATE = {"data_url", "cellxgene_collection", "cellxgene_dataset", "hca_project"}


def _split_unit(text: str, hits: list) -> list:
    """Hits grouped into datasets: one group, unless a kind of top accession repeats — then
    each top accession leads a group, and the rest join the one named just before them. A
    portal's page or an atlas collection is a group of its own either way."""
    alone = [[h] for h in hits if h.acc.kind in _SEPARATE]
    hits = [h for h in hits if h.acc.kind not in _SEPARATE]
    if not hits:
        return alone
    tops = [h for h in hits if h.top]
    by_kind = {}
    for h in tops:
        by_kind[h.acc.kind] = by_kind.get(h.acc.kind, 0) + 1
    if not tops or not any(c > 1 for c in by_kind.values()):
        main = tops[0] if tops else hits[0]
        groups = [[main] + [h for h in hits if h is not main]]
        return sorted(alone + groups, key=lambda g: g[0].start)
    groups = [[t] for t in tops]
    for h in hits:
        if h.top:
            continue
        before = [g for g in groups if g[0].start <= h.start]
        (before[-1] if before else groups[0]).append(h)
    return sorted(alone + groups, key=lambda g: g[0].start)


_NOT_CELLS = re.compile(r"\b(sections?|samples?|patients?|donors?|subjects?|slides?|tumou?rs?|mice|specimens?|"
                        r"biopsy|biopsies|individuals?|cases?|regions?|participants?|libraries|runs?)\b", re.I)


def _lead_from(text: str, group: list, refs: dict, kind: str, row: Optional[dict], heading: str,
               role: str, turn: int, chat: str) -> Lead:
    f = _facets(text)
    hf = _facets(heading) if heading else {}
    title = ""
    n_cells = f.get("n_cells")
    n_samples = f.get("n_samples")
    if row is not None:
        from .orchestrate import read_descriptions
        try:
            p = read_descriptions([row])[0]
        except Exception:
            p = None
        if p is not None:
            title = p.title if p.title and not _only_accessions(p.title) else ""
            if not title:
                for v in row.values():
                    v = _clean(v)
                    if v and not _only_accessions(v) and not v.replace(",", "").replace(".", "").isdigit() \
                            and len(v) > 3:
                        title = _strip_accessions(v)
                        break
            n_cells = p.expected.get("n_cells", n_cells)
            n_samples = p.expected.get("n_samples", n_samples)
            if n_cells is not None and p.expected.get("n_cells") is not None:
                # a "Size" column saying "16 sections" counts sections, not cells
                for v in row.values():
                    cell = str(v or "")
                    num = re.search(r"\d[\d,]*", cell)
                    if num and int(num.group().replace(",", "")) == n_cells and _NOT_CELLS.search(cell) \
                            and not re.search(r"\b(cells?|nuclei|spots?|barcodes?)\b", cell, re.I):
                        n_samples = n_samples or n_cells
                        n_cells = f.get("n_cells")
                        break
            for facet, key in (("organism", "organism"), ("disease", "disease")):
                val = p.facets.get(key)
                if val and val not in f[facet]:
                    vocab = _facets(val)[facet]
                    f[facet] = (vocab or [val]) + [x for x in f[facet] if x not in (vocab or [val])]
            if p.modalities:
                f["assay"] = p.modalities + [a for a in f["assay"] if a not in p.modalities]
            tissue_cell = p.facets.get("tissue")
            if tissue_cell and not f["tissue"]:
                f["tissue"] = _facets(tissue_cell)["tissue"] or [tissue_cell]
    if not title:
        title = _title(text, group, heading, kind)
    for k in ("organism", "tissue", "assay", "disease", "platform"):
        if not f.get(k) and hf.get(k):
            f[k] = hf[k]
    main = group[0]
    accs = [main.acc] + [h.acc for h in group[1:]]
    urls = [a.id for a in accs if a.kind == "data_url"] + \
           [a.context for a in accs if a.context.startswith(("http://", "https://"))]
    return Lead(
        id=main.acc.id, accessions=[Accession(a.id, a.kind) for a in accs], title=title,
        organism=f.get("organism") or [], tissue=f.get("tissue") or [], assay=f.get("assay") or [],
        disease=f.get("disease") or [], platform=f.get("platform") or [],
        n_cells=n_cells, n_samples=n_samples, year=f.get("year") or hf.get("year"),
        authors=f.get("authors") or "", doi=(refs.get("doi") or [""])[0], pmid=(refs.get("pmid") or [""])[0],
        urls=list(dict.fromkeys(urls)), context=" ".join(_clean(text).split())[:600], section=heading,
        said_by=[role] if role else [], turns=[turn], chat=chat)


def _merge(into: Lead, new: Lead) -> None:
    into.mentions += 1
    for a in new.accessions:
        if a.id.lower() not in {x.id.lower() for x in into.accessions}:
            into.accessions.append(a)
    for k in ("organism", "tissue", "assay", "disease", "platform", "urls"):
        cur = getattr(into, k)
        for v in getattr(new, k):
            if v not in cur:
                cur.append(v)
    for k in ("title", "authors", "doi", "pmid", "section"):
        if not getattr(into, k) and getattr(new, k):
            setattr(into, k, getattr(new, k))
    for k in ("n_cells", "n_samples", "year"):
        if getattr(into, k) is None and getattr(new, k) is not None:
            setattr(into, k, getattr(new, k))
    if len(into.context) < 200 and new.context and new.context not in into.context:
        into.context = (into.context + " … " + new.context)[:600] if into.context else new.context
    for r in new.said_by:
        if r not in into.said_by:
            into.said_by.append(r)
    for t in new.turns:
        if t not in into.turns:
            into.turns.append(t)


def datasets_in(source, *, roles: Optional[Sequence[str]] = None) -> list:
    """Every dataset named in a conversation (or several), as :class:`Lead` objects in the order
    they were first named. `roles` keeps only what certain speakers said (``("assistant",)``:
    only what the model named)."""
    chats = read_chats(source)
    leads: list = []
    by_acc: dict = {}
    for chat in chats:
        label = chat.title or (os.path.basename(chat.source) if chat.source else "")
        for ti, turn in enumerate(chat.turns):
            if roles and turn.role not in roles:
                continue
            for heading, blocks in _sections(turn.text):
                for text, hits, refs, kind, row in _units(blocks, heading):
                    for group in _split_unit(text, hits):
                        lead = _lead_from(text, group, refs, kind, row, heading, turn.role, ti, label)
                        known = next((by_acc[a.id.lower()] for a in lead.accessions if a.id.lower() in by_acc), None)
                        if known is not None:
                            _merge(known, lead)
                            target = known
                        else:
                            leads.append(lead)
                            target = lead
                        for a in target.accessions:
                            by_acc.setdefault(a.id.lower(), target)
    return leads


def write_sheet(leads: Sequence[Lead], path, extra: Optional[dict] = None) -> str:
    """The leads as a CSV the Inventory reads: one row each, `LEAD_COLUMNS`, plus any `extra`
    columns ({name: [value per lead]}, e.g. topics and keywords). Returns the path."""
    path = os.fspath(path)
    extra = extra or {}
    cols = list(LEAD_COLUMNS) + [c for c in extra if c not in LEAD_COLUMNS]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for i, lead in enumerate(leads):
        row = lead.to_row()
        for c, vals in extra.items():
            row[c] = vals[i] if i < len(vals) else ""
        w.writerow(row)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    return path


def leads_table(leads: Sequence[Lead]):
    """The leads as an Arrow table (one row each; list columns for the facets)."""
    import pyarrow as pa
    d = [lead.to_dict() for lead in leads]
    cols = {
        "id": pa.array([x["id"] for x in d], pa.string()),
        "title": pa.array([x["title"] for x in d], pa.string()),
        "repository": pa.array([x["repository"] for x in d], pa.string()),
        "accessions": pa.array([[a["id"] for a in x["accessions"]] for x in d], pa.list_(pa.string())),
        "organism": pa.array([x["organism"] for x in d], pa.list_(pa.string())),
        "tissue": pa.array([x["tissue"] for x in d], pa.list_(pa.string())),
        "assay": pa.array([x["assay"] for x in d], pa.list_(pa.string())),
        "disease": pa.array([x["disease"] for x in d], pa.list_(pa.string())),
        "platform": pa.array([x["platform"] for x in d], pa.list_(pa.string())),
        "n_cells": pa.array([x["n_cells"] for x in d], pa.int64()),
        "n_samples": pa.array([x["n_samples"] for x in d], pa.int64()),
        "year": pa.array([x["year"] for x in d], pa.int32()),
        "authors": pa.array([x["authors"] for x in d], pa.string()),
        "doi": pa.array([x["doi"] for x in d], pa.string()),
        "said_by": pa.array([x["said_by"] for x in d], pa.list_(pa.string())),
        "mentions": pa.array([x["mentions"] for x in d], pa.int32()),
        "context": pa.array([x["context"] for x in d], pa.string()),
    }
    return pa.table(cols)
