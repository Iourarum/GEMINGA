"""Is that accession real, and is it the dataset that was meant?

A model asked for datasets names accessions, and some of them do not exist — or exist and are
something else (a mouse liver series offered as human glioblastoma). This module asks the
archive itself, one small request per accession, and compares what the archive says with what
the conversation said:

    rec = g.look_up("GSE131928")              # GEO: its title, organism, samples, status
    rec["state"], rec["title"], rec["organism"]
    checks = g.check_leads(leads)              # every lead: found / differs / missing / private / unknown

What is asked, by kind of accession:

* GEO series, samples and platforms — GEO's own record in its text form (``acc.cgi … form=text``);
* SRA and ENA runs, experiments, studies, samples and submissions, BioProjects and BioSamples —
  the ENA browser's XML record (ENA mirrors every INSDC accession, NCBI's included);
* ArrayExpress (``E-MTAB-…``) — the BioStudies study record;
* data DOIs (Zenodo, figshare, Mendeley Data, Dryad, Dataverse, GigaDB …) — DataCite, and for any
  other DOI the doi.org handle service, which says whether it exists;
* CELLxGENE collections — the CELLxGENE curation API; Human Cell Atlas projects — HCA's Azul index.

Anything else (EGA, dbGaP, CNGB, GSA, OpenNeuro, Synapse …) is "unknown": the record gives its
page to open. Nothing is downloaded beyond a record of a few kilobytes, and a failed request is
"unknown", never "missing" — "the archive could not be reached" is not "the data does not exist".
"""
from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Sequence

from .orchestrate import Accession, find_accessions

__all__ = ["look_up", "check_lead", "check_leads", "landing_page", "STATES"]

#: What a check can conclude.
STATES = ("found", "differs", "missing", "private", "unknown")

Fetch = Callable[[str, dict], tuple]           # (url, headers) -> (status, text)

_GEO = {"geo_series": "Series", "geo_sample": "Sample", "geo_platform": "Platform"}
_ENA = {"sra_run", "sra_experiment", "sra_study", "sra_sample", "sra_submission", "bioproject", "biosample"}
_DOI = {"zenodo_doi", "figshare_doi", "mendeley_doi", "data_doi", "doi"}
_TAXA = {"9606": "Homo sapiens", "10090": "Mus musculus", "10116": "Rattus norvegicus", "7955": "Danio rerio",
         "7227": "Drosophila melanogaster", "6239": "Caenorhabditis elegans", "9544": "Macaca mulatta",
         "9541": "Macaca fascicularis", "9598": "Pan troglodytes", "3702": "Arabidopsis thaliana",
         "4932": "Saccharomyces cerevisiae", "559292": "Saccharomyces cerevisiae", "9823": "Sus scrofa",
         "9913": "Bos taurus", "9031": "Gallus gallus", "8355": "Xenopus laevis", "9615": "Canis lupus familiaris",
         "10029": "Cricetulus griseus", "9483": "Callithrix jacchus", "562": "Escherichia coli"}


def landing_page(acc) -> str:
    """The page a person opens to see the record, by kind of accession ("" when there is none)."""
    a = _as_accession(acc)
    i, k = a.id, a.kind
    if k in ("geo_series", "geo_sample", "geo_platform", "geo_dataset"):
        return f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={i}"
    if k in _ENA:
        return (f"https://www.ebi.ac.uk/biosamples/samples/{i}" if k == "biosample"
                else f"https://www.ebi.ac.uk/ena/browser/view/{i}")
    if k == "arrayexpress":
        return f"https://www.ebi.ac.uk/biostudies/arrayexpress/studies/{i}"
    if k in _DOI:
        return f"https://doi.org/{i}"
    pages = {
        "cellxgene_collection": "https://cellxgene.cziscience.com/collections/{}",
        "cellxgene_dataset": "https://cellxgene.cziscience.com/e/{}.cxg/",
        "hca_project": "https://explore.data.humancellatlas.org/projects/{}",
        "ega_study": "https://ega-archive.org/studies/{}", "ega_dataset": "https://ega-archive.org/datasets/{}",
        "dbgap": "https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id={}",
        "openneuro": "https://openneuro.org/datasets/{}", "synapse": "https://www.synapse.org/Synapse:{}",
        "pride": "https://www.ebi.ac.uk/pride/archive/projects/{}", "metabolights": "https://www.ebi.ac.uk/metabolights/{}",
        "cngb": "https://db.cngb.org/search/project/{}/", "stomics": "https://db.cngb.org/stomics/datasets/{}",
        "gsa": "https://ngdc.cncb.ac.cn/gsa/browse/{}", "gsa_human": "https://ngdc.cncb.ac.cn/gsa-human/browse/{}",
        "gsa_project": "https://ngdc.cncb.ac.cn/bioproject/browse/{}", "omix": "https://ngdc.cncb.ac.cn/omix/release/{}",
        "scp": "https://singlecell.broadinstitute.org/single_cell/study/{}",
        "tcga_project": "https://portal.gdc.cancer.gov/projects/{}",
    }
    if k in pages:
        return pages[k].format(i)
    if i.lower().startswith(("http://", "https://", "ftp://")):
        return i
    return ""


def _as_accession(acc) -> Accession:
    if isinstance(acc, Accession):
        return acc
    s = str(acc or "").strip()
    found = find_accessions(s)
    if found and found[0].id.lower() == s.lower():
        return found[0]
    return found[0] if len(found) == 1 else Accession(s, "unknown")


def _fetch(timeout: float) -> Fetch:
    def fetch(url: str, headers: dict) -> tuple:
        h = {"User-Agent": "geminga (dataset check)", "Accept": "*/*"}
        h.update(headers or {})
        req = urllib.request.Request(url, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(2 << 20).decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, (e.read(64 << 10).decode("utf-8", "replace") if e.fp else "")
    return fetch


def _record(a: Accession, state: str, **kw) -> dict:
    from .mentions import repository_of
    rec = {"accession": a.id, "kind": a.kind, "repository": repository_of(a) if a.kind != "unknown" else "",
           "state": state, "title": "", "organism": [], "summary": "", "facts": {}, "url": landing_page(a),
           "source": "", "note": ""}
    rec.update(kw)
    rec["organism"] = list(dict.fromkeys(x for x in rec["organism"] if x))
    rec["title"] = " ".join(str(rec["title"] or "").split())[:300]
    rec["summary"] = " ".join(str(rec["summary"] or "").split())[:600]
    return rec


def _unreached(a: Accession, where: str, e) -> dict:
    return _record(a, "unknown", note=f"{where} could not be reached ({type(e).__name__}: {str(e)[:120]}); "
                                      f"try again, or open its page")


# ---- GEO ---------------------------------------------------------------------------------------

def _geo(a: Accession, fetch: Fetch) -> dict:
    prefix = _GEO[a.kind]
    src = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={a.id}&targ=self&form=text&view=brief"
    status, body = fetch(src, {"Accept": "text/plain"})
    if status == 404:
        return _record(a, "missing", source=src, note=f"GEO has no {a.id}")
    if status != 200:
        return _record(a, "unknown", source=src, note=f"GEO answered {status}; open its page")
    fields: dict = {}
    for line in body.splitlines():
        if line.startswith("!") and " = " in line:
            k, v = line[1:].split(" = ", 1)
            fields.setdefault(k.strip(), []).append(v.strip())
    low = body.lower()
    if not fields:
        if "private" in low and ("scheduled" in low or "currently" in low):
            m = re.search(r"released? on ([A-Za-z]{3} \d{1,2},? \d{4})", body)
            return _record(a, "private", source=src,
                           note="GEO holds it privately" + (f" until {m.group(1)}" if m else "") +
                                " — real, but not public yet")
        if "could not find" in low or "not found" in low or "does not exist" in low or not body.strip():
            return _record(a, "missing", source=src, note=f"GEO has no public or private {a.id}")
        return _record(a, "unknown", source=src, note="GEO's answer could not be read; open its page")
    first = lambda k: (fields.get(f"{prefix}_{k}") or [""])[0]           # noqa: E731
    orgs = (fields.get(f"{prefix}_sample_organism") or fields.get(f"{prefix}_platform_organism")
            or fields.get("Sample_organism_ch1") or fields.get("Platform_organism") or [])
    if not orgs:
        taxa = fields.get(f"{prefix}_sample_taxid") or fields.get(f"{prefix}_platform_taxid") or \
            fields.get("Sample_taxid_ch1") or fields.get("Platform_taxid") or []
        orgs = [_TAXA.get(t, f"taxon {t}") for t in taxa]
    facts = {}
    if fields.get("Series_sample_id"):
        facts["samples"] = len(fields["Series_sample_id"])
    if fields.get("Series_type"):
        facts["type"] = "; ".join(dict.fromkeys(fields["Series_type"]))
    if first("status"):
        facts["status"] = first("status")
    if fields.get("Series_platform_id"):
        facts["platforms"] = ", ".join(dict.fromkeys(fields["Series_platform_id"]))[:120]
    if fields.get("Sample_library_strategy"):
        facts["library"] = fields["Sample_library_strategy"][0]
    for k in ("Series_relation", "Sample_relation"):
        for v in fields.get(k) or []:
            m = re.search(r"([A-Z]{2,6}\d{3,12})\s*$", v)
            if v.startswith(("BioProject:", "SRA:")) and m:
                facts.setdefault("links", []).append(m.group(1))
    summary = " ".join(fields.get(f"{prefix}_summary") or [])
    status_text = first("status").lower()
    state = "private" if status_text.startswith("private") else "found"
    return _record(a, state, title=first("title"), organism=orgs, summary=summary, facts=facts, source=src)


# ---- ENA ---------------------------------------------------------------------------------------

def _tag(body: str, *names: str) -> list:
    out = []
    for n in names:
        for m in re.finditer(rf"<{n}\b[^>]*>(.*?)</{n}>", body, re.S):
            v = html.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).strip()
            if v:
                out.append(" ".join(v.split()))
    return out


def _ena(a: Accession, fetch: Fetch) -> dict:
    src = f"https://www.ebi.ac.uk/ena/browser/api/xml/{urllib.parse.quote(a.id)}"
    status, body = fetch(src, {"Accept": "application/xml"})
    if status in (404, 410):
        return _record(a, "missing", source=src, note=f"ENA has no {a.id} (ENA mirrors NCBI's SRA and BioProject)")
    if status != 200:
        return _record(a, "unknown", source=src, note=f"ENA answered {status}; open its page")
    rec = re.search(r"<(PROJECT|STUDY|RUN|EXPERIMENT|SAMPLE|SUBMISSION|ANALYSIS)\b[^>]*\baccession=\"([^\"]+)\"", body)
    if rec is None:
        small = len(body.strip()) < 600
        if small or "not found" in body.lower() or "no results" in body.lower():
            return _record(a, "missing", source=src, note=f"ENA returned no record for {a.id}")
        return _record(a, "unknown", source=src, note="ENA's answer could not be read; open its page")
    title = (_tag(body, "STUDY_TITLE") or _tag(body, "TITLE") or _tag(body, "NAME") or [""])[0]
    orgs = _tag(body, "SCIENTIFIC_NAME")
    if not orgs:
        orgs = [_TAXA.get(t, f"taxon {t}") for t in _tag(body, "TAXON_ID")]
    facts = {"record": rec.group(1).lower()}
    for tag, key in (("LIBRARY_STRATEGY", "library"), ("LIBRARY_SOURCE", "source"), ("INSTRUMENT_MODEL", "instrument"),
                     ("CENTER_NAME", "center")):
        v = _tag(body, tag)
        if v:
            facts[key] = v[0]
    m = re.search(r"\bcenter_name=\"([^\"]+)\"", body)
    if m and "center" not in facts:
        facts["center"] = html.unescape(m.group(1))
    summary = (_tag(body, "STUDY_ABSTRACT") or _tag(body, "DESCRIPTION") or [""])[0]
    return _record(a, "found", title=title, organism=orgs, summary=summary, facts=facts, source=src)


# ---- BioStudies (ArrayExpress) ------------------------------------------------------------------

def _attributes(node, out: dict) -> None:
    if isinstance(node, dict):
        for at in node.get("attributes") or []:
            if isinstance(at, dict) and at.get("name") and at.get("value") not in (None, ""):
                out.setdefault(str(at["name"]).lower(), []).append(str(at["value"]))
        for k in ("section", "subsections", "sections"):
            v = node.get(k)
            if isinstance(v, list):
                for x in v:
                    _attributes(x, out)
            elif isinstance(v, dict):
                _attributes(v, out)
    elif isinstance(node, list):
        for x in node:
            _attributes(x, out)


def _biostudies(a: Accession, fetch: Fetch) -> dict:
    src = f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{urllib.parse.quote(a.id)}"
    status, body = fetch(src, {"Accept": "application/json"})
    if status in (404, 410):
        return _record(a, "missing", source=src, note=f"BioStudies (ArrayExpress) has no {a.id}")
    if status == 403:
        return _record(a, "private", source=src, note="BioStudies holds it, but not publicly")
    if status != 200:
        return _record(a, "unknown", source=src, note=f"BioStudies answered {status}; open its page")
    try:
        d = json.loads(body)
    except ValueError:
        return _record(a, "unknown", source=src, note="BioStudies' answer could not be read")
    at: dict = {}
    _attributes(d, at)
    facts = {}
    for k, name in (("releasedate", "released"), ("study type", "type"), ("experimental factor type", "factor")):
        if at.get(k):
            facts[name] = at[k][0]
    return _record(a, "found", title=(at.get("title") or [""])[0], organism=at.get("organism") or [],
                   summary=(at.get("description") or [""])[0], facts=facts, source=src)


# ---- DOIs ---------------------------------------------------------------------------------------

def _doi(a: Accession, fetch: Fetch) -> dict:
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", a.id, flags=re.I)
    src = f"https://api.datacite.org/dois/{urllib.parse.quote(doi, safe='/')}"
    status, body = fetch(src, {"Accept": "application/vnd.api+json"})
    if status == 200:
        try:
            att = (json.loads(body).get("data") or {}).get("attributes") or {}
        except ValueError:
            att = {}
        titles = [t.get("title") for t in att.get("titles") or [] if isinstance(t, dict) and t.get("title")]
        facts = {k: v for k, v in (("type", (att.get("types") or {}).get("resourceTypeGeneral")),
                                   ("publisher", att.get("publisher") if isinstance(att.get("publisher"), str)
                                    else (att.get("publisher") or {}).get("name")),
                                   ("year", att.get("publicationYear")),
                                   ("version", att.get("version"))) if v}
        if att.get("state") and att["state"] != "findable":
            facts["datacite_state"] = att["state"]
        descr = [x.get("description") for x in att.get("descriptions") or [] if isinstance(x, dict)]
        return _record(a, "found", title=(titles or [""])[0], summary=(descr or [""])[0] or "", facts=facts,
                       source=src, url=att.get("url") or landing_page(a))
    if status not in (404, 410):
        return _record(a, "unknown", source=src, note=f"DataCite answered {status}; open its page")
    # not a DataCite DOI: ask the DOI system itself whether it exists at all
    src2 = f"https://doi.org/api/handles/{urllib.parse.quote(doi, safe='/')}"
    status2, body2 = fetch(src2, {"Accept": "application/json"})
    code = None
    try:
        code = json.loads(body2).get("responseCode")
    except (ValueError, AttributeError):
        pass
    if status2 == 200 and code == 1:
        return _record(a, "found", source=src2, facts={"registrar": "not DataCite (likely a paper's DOI)"},
                       note="the DOI exists but is not registered as data — it may be the paper's, "
                            "not the dataset's")
    if status2 == 404 or code == 100:
        return _record(a, "missing", source=src2, note=f"no DOI {doi} is registered")
    return _record(a, "unknown", source=src2, note=f"doi.org answered {status2}; open its page")


# ---- CELLxGENE, HCA -----------------------------------------------------------------------------

def _labels(items) -> list:
    out = []
    for x in items or []:
        v = x.get("label") if isinstance(x, dict) else x
        if v:
            out.append(str(v))
    return out


def _cellxgene(a: Accession, fetch: Fetch) -> dict:
    src = f"https://api.cellxgene.cziscience.com/curation/v1/collections/{a.id}"
    status, body = fetch(src, {"Accept": "application/json"})
    if status in (404, 410):
        return _record(a, "missing", source=src, note="CELLxGENE has no such collection")
    if status != 200:
        return _record(a, "unknown", source=src, note=f"CELLxGENE answered {status}; open its page")
    try:
        d = json.loads(body)
    except ValueError:
        return _record(a, "unknown", source=src, note="CELLxGENE's answer could not be read")
    ds = d.get("datasets") or []
    orgs, assays, tissues, diseases, cells = [], [], [], [], 0
    for x in ds:
        if isinstance(x, dict):
            orgs += _labels(x.get("organism"))
            assays += _labels(x.get("assay"))
            tissues += _labels(x.get("tissue"))
            diseases += _labels(x.get("disease"))
            cells += int(x.get("cell_count") or 0)
    facts = {"datasets": len(ds)}
    if cells:
        facts["cells"] = cells
    for k, v in (("assay", assays), ("tissue", tissues), ("disease", diseases)):
        if v:
            facts[k] = "; ".join(list(dict.fromkeys(v))[:6])
    return _record(a, "found", title=d.get("name") or "", organism=orgs, summary=d.get("description") or "",
                   facts=facts, source=src)


def _first_key(node, key):
    if isinstance(node, dict):
        if node.get(key):
            return node[key]
        for v in node.values():
            r = _first_key(v, key)
            if r:
                return r
    elif isinstance(node, list):
        for v in node:
            r = _first_key(v, key)
            if r:
                return r
    return None


def _hca(a: Accession, fetch: Fetch) -> dict:
    src = f"https://service.azul.data.humancellatlas.org/index/projects/{a.id}"
    status, body = fetch(src, {"Accept": "application/json"})
    if status in (404, 410):
        return _record(a, "missing", source=src, note="the Human Cell Atlas has no such project")
    if status != 200:
        return _record(a, "unknown", source=src, note=f"the HCA index answered {status}; open its page")
    try:
        d = json.loads(body)
    except ValueError:
        return _record(a, "unknown", source=src, note="the HCA index's answer could not be read")
    orgs = _first_key(d, "genusSpecies") or []
    title = _first_key(d, "projectTitle") or ""
    facts = {}
    organ = _first_key(d, "organ")
    if organ:
        facts["organ"] = "; ".join(str(x) for x in (organ if isinstance(organ, list) else [organ]))[:120]
    lib = _first_key(d, "libraryConstructionApproach")
    if lib:
        facts["library"] = "; ".join(str(x) for x in (lib if isinstance(lib, list) else [lib]))[:120]
    return _record(a, "found", title=title if isinstance(title, str) else str(title),
                   organism=[str(x) for x in (orgs if isinstance(orgs, list) else [orgs])], facts=facts, source=src)


# ---- the one function ---------------------------------------------------------------------------

def look_up(accession, timeout: float = 15.0, fetch: Optional[Fetch] = None) -> dict:
    """What the archive says about one accession: ``state`` (found, missing, private or
    unknown), ``title``, ``organism``, ``summary``, ``facts`` (samples, library, type …), ``url``
    (its page) and a ``note`` saying what was asked and what it means."""
    a = _as_accession(accession)
    fetch = fetch or _fetch(timeout)
    k = a.kind
    try:
        if k in _GEO:
            return _geo(a, fetch)
        if k in _ENA:
            return _ena(a, fetch)
        if k == "arrayexpress":
            return _biostudies(a, fetch)
        if k in _DOI:
            return _doi(a, fetch)
        if k == "cellxgene_collection":
            return _cellxgene(a, fetch)
        if k == "hca_project":
            return _hca(a, fetch)
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as e:
        return _unreached(a, _record(a, "unknown")["repository"] or "the archive", e)
    if k == "unknown":
        return _record(a, "unknown", note="not an accession GEMINGA recognises")
    return _record(a, "unknown", note="this archive cannot be asked from here; open its page")


# ---- does the record match what was said? -------------------------------------------------------

_GENERIC = {"data", "dataset", "study", "analysis", "sample", "series", "project", "single", "cell", "rna", "seq",
            "sequencing", "human", "mouse", "profiling", "expression", "transcriptome", "transcriptomic", "atlas",
            "high", "throughput", "reveal", "reveals", "using", "based", "map", "landscape", "characterization"}


def _words(text: str) -> set:
    from .topics import tokenize
    return {w for w in tokenize(text or "") if len(w) > 2 and w not in _GENERIC and not w.isdigit()}


def check_lead(lead, record: dict) -> dict:
    """The record's verdict on one lead: `record` with ``state`` refined — ``differs`` when the
    archive names another organism than the conversation did, or its title and summary share no
    word with what was said — and ``note`` saying so."""
    from .harmonize import Vocabulary
    d = lead.to_dict() if hasattr(lead, "to_dict") else dict(lead or {})
    out = dict(record)
    if record.get("state") != "found":
        if record.get("state") == "missing":
            said = "the model" if "assistant" in (d.get("said_by") or []) else "the text"
            out["note"] = (record.get("note") or "not found") + f" — {said} may have made it up or mistyped it"
        return out
    v = Vocabulary()
    said_orgs = {x for o in d.get("organism") or [] for x in (v.organisms(o) or [o])}
    rec_orgs = {x for o in record.get("organism") or [] for x in (v.organisms(o) or [o])}
    problems = []
    if said_orgs and rec_orgs and not (said_orgs & rec_orgs):
        problems.append(f"it was said to be {', '.join(sorted(said_orgs))}; "
                        f"{record.get('repository') or 'the archive'} says {', '.join(sorted(rec_orgs))}")
    # what it was called and what it is of — not the sentence around it, which may be about another dataset
    said = _words(" ".join([str(d.get("title") or "")] + list(d.get("tissue") or []) + list(d.get("disease") or [])))
    rec = _words(f"{record.get('title') or ''} {record.get('summary') or ''}")
    shared = said & rec
    out["shared_words"] = sorted(shared)[:12]
    if len(_words(str(d.get("title") or ""))) >= 3 and len(rec) >= 4 and not shared:
        problems.append(f"{record.get('repository') or 'the archive'}'s title shares no word with what was said "
                        f"about it")
    if problems:
        out["state"] = "differs"
        out["note"] = "; ".join(problems) + " — check that this is the dataset meant"
    elif not out.get("note"):
        bits = [f"{record.get('repository') or 'the archive'}: “{record.get('title')}”" if record.get("title")
                else f"{record.get('repository') or 'the archive'} has it"]
        if record.get("facts", {}).get("samples"):
            bits.append(f"{record['facts']['samples']} samples")
        out["note"] = ", ".join(bits)
    return out


def check_leads(leads: Sequence, timeout: float = 15.0, fetch: Optional[Fetch] = None, workers: int = 4,
                on_result: Optional[Callable[[int, dict], None]] = None) -> list:
    """`check_lead` for each lead, asking the archives a few at a time. `on_result(i, verdict)` is
    called as each one is known (for a progress bar)."""
    items = list(leads)

    def one(i):
        lead = items[i]
        d = lead.to_dict() if hasattr(lead, "to_dict") else dict(lead)
        accs = d.get("accessions") or [{"id": d.get("id"), "kind": d.get("kind") or ""}]
        main = accs[0]
        acc = Accession(main["id"], main.get("kind") or "") if main.get("kind") else main["id"]
        verdict = check_lead(d, look_up(acc, timeout, fetch))
        if on_result is not None:
            on_result(i, verdict)
        return verdict

    if len(items) <= 1 or workers <= 1:
        return [one(i) for i in range(len(items))]
    with ThreadPoolExecutor(max_workers=min(workers, len(items)), thread_name_prefix="geminga-check") as ex:
        return list(ex.map(one, range(len(items))))


# ---- trying it for real -------------------------------------------------------------------------

#: One accession that exists and one that cannot, per archive: `python -m geminga.lookup` asks
#: for each and says where an archive answers otherwise than this module expects.
LIVE_PROBES = (
    ("GEO", "GSE131928", "found"), ("GEO", "GSE99999999", "missing"),
    ("ENA", "PRJNA546127", "found"), ("ENA", "SRR9264388", "found"), ("ENA", "PRJNA999999999", "missing"),
    ("BioStudies", "E-MTAB-5061", "found"), ("BioStudies", "E-MTAB-99999", "missing"),
    ("DataCite", "10.5281/zenodo.99999999999", "missing"),
    ("CELLxGENE", Accession("e5f58829-1a66-40b5-a624-9046778e74f5", "cellxgene_collection"), "found"),
    ("CELLxGENE", Accession("00000000-0000-4000-8000-000000000000", "cellxgene_collection"), "missing"),
    ("HCA", Accession("00000000-0000-4000-8000-000000000000", "hca_project"), "missing"),
)


def live_check(timeout: float = 20.0, out=None) -> int:
    """Ask every archive about an accession that exists and one that cannot, and report where
    the answer is not the one expected. Returns how many differ. Needs a network; changes
    nothing. Run it before trusting `check_leads` against an archive this module has only seen
    recorded answers from, and whenever an archive may have changed its format."""
    import sys
    out = out or sys.stdout
    odd = 0
    for archive, acc, expected in LIVE_PROBES:
        rec = look_up(acc, timeout)
        ok = rec["state"] == expected
        odd += not ok
        name = acc.id if isinstance(acc, Accession) else acc
        out.write(f"{'ok  ' if ok else 'LOOK'}  {archive:<10} {name:<38} {rec['state']:<8}"
                  f"{'' if ok else f' (expected {expected})'}  {(rec['title'] or rec['note'])[:70]}\n")
    out.write(f"\n{len(LIVE_PROBES) - odd} of {len(LIVE_PROBES)} as expected."
              + ("" if not odd else " 'unknown' means the archive was not reached or its answer was not understood: "
                 "open the record's source URL (look_up(...)['source']) and compare with geminga/lookup.py.") + "\n")
    return odd


def main(argv=None) -> int:
    """`python -m geminga.lookup` runs the live check; with accessions, looks each up."""
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return 1 if live_check() else 0
    for a in args:
        rec = look_up(a)
        print(json.dumps({k: v for k, v in rec.items() if v not in ("", [], {})}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
