"""Checking accessions against the archives (geminga.lookup), with the archives' answers played
back by a fake fetch: what each archive's record gives, what "missing" and "private" look like,
an unreachable archive (unknown, never missing), and a lead whose record is something else."""
from __future__ import annotations

import json
import urllib.error

from geminga import lookup as L
from geminga import mentions as mm

GEO_GSE = """^SERIES = GSE131928
!Series_title = An integrative model of cellular states, plasticity and genetics for glioblastoma
!Series_geo_accession = GSE131928
!Series_status = Public on Jul 11 2019
!Series_summary = Malignant cells in glioblastoma exist in a set of cellular states, profiled by single-cell RNA-seq.
!Series_type = Expression profiling by high throughput sequencing
!Series_sample_id = GSM3828672
!Series_sample_id = GSM3828673
!Series_sample_id = GSM3828674
!Series_platform_id = GPL16791
!Series_platform_taxid = 9606
!Series_sample_taxid = 9606
!Series_relation = BioProject: https://www.ncbi.nlm.nih.gov/bioproject/PRJNA546127
!Series_relation = SRA: https://www.ncbi.nlm.nih.gov/sra?term=SRP199538
"""

ENA_PROJECT = """<?xml version="1.0" encoding="UTF-8"?>
<PROJECT_SET>
  <PROJECT accession="PRJNA994130" alias="PRJNA994130" center_name="Example University">
    <IDENTIFIERS><PRIMARY_ID>PRJNA994130</PRIMARY_ID></IDENTIFIERS>
    <TITLE>Spatial transcriptomics of human glioblastoma &amp; its margins</TITLE>
    <DESCRIPTION>Visium sections of glioblastoma tumours.</DESCRIPTION>
    <SUBMISSION_PROJECT><SEQUENCING_PROJECT/>
      <ORGANISM><TAXON_ID>9606</TAXON_ID><SCIENTIFIC_NAME>Homo sapiens</SCIENTIFIC_NAME></ORGANISM>
    </SUBMISSION_PROJECT>
  </PROJECT>
</PROJECT_SET>"""

ENA_RUN = """<RUN_SET><RUN accession="SRR9264388" center_name="GEO">
<TITLE>Illumina NextSeq 500 sequencing; GSM3828672: MGH102</TITLE>
<EXPERIMENT_REF accession="SRX6080312"/></RUN></RUN_SET>"""

BIOSTUDIES = {"accno": "E-MTAB-8410", "attributes": [{"name": "Title", "value": "Mouse kidney single-cell atlas"},
                                                     {"name": "ReleaseDate", "value": "2020-02-01"}],
              "section": {"type": "Study", "attributes": [{"name": "Organism", "value": "Mus musculus"},
                                                          {"name": "Study type", "value": "RNA-seq of coding RNA from single cells"},
                                                          {"name": "Description", "value": "Single-cell RNA-seq of adult mouse kidney."}]}}

DATACITE = {"data": {"id": "10.5281/zenodo.7880845", "attributes": {
    "titles": [{"title": "Visium spatial transcriptomics of glioblastoma"}], "publisher": "Zenodo",
    "publicationYear": 2023, "types": {"resourceTypeGeneral": "Dataset"}, "state": "findable",
    "url": "https://zenodo.org/records/7880845"}}}

CXG = {"name": "A spatially resolved atlas of the human brain", "description": "...",
       "datasets": [{"title": "a", "organism": [{"label": "Homo sapiens"}], "assay": [{"label": "Visium Spatial Gene Expression"}],
                     "tissue": [{"label": "cerebral cortex"}], "disease": [{"label": "normal"}], "cell_count": 1200},
                    {"title": "b", "organism": [{"label": "Homo sapiens"}], "assay": [{"label": "10x 3' v3"}],
                     "tissue": [{"label": "hippocampus"}], "disease": [{"label": "normal"}], "cell_count": 800}]}


class Archive:
    """Answers by URL, and counts what was asked."""

    def __init__(self, pages: dict):
        self.pages = pages
        self.asked: list = []

    def __call__(self, url, headers):
        self.asked.append(url)
        for key, answer in self.pages.items():
            if key in url:
                if isinstance(answer, Exception):
                    raise answer
                status, body = answer
                return status, body if isinstance(body, str) else json.dumps(body)
        return 404, "not found"


def test_geo_series_gives_its_title_organism_and_samples():
    arch = Archive({"acc=GSE131928": (200, GEO_GSE)})
    rec = L.look_up("GSE131928", fetch=arch)
    assert rec["state"] == "found" and rec["repository"] == "GEO"
    assert rec["title"].startswith("An integrative model of cellular states")
    assert rec["organism"] == ["Homo sapiens"]                  # from the taxon id
    assert rec["facts"]["samples"] == 3 and rec["facts"]["status"].startswith("Public")
    assert "PRJNA546127" in rec["facts"]["links"] and "SRP199538" in rec["facts"]["links"]
    assert "form=text" in arch.asked[0] and rec["url"].endswith("acc=GSE131928")


def test_geo_missing_and_private():
    arch = Archive({"acc=GSE999999": (200, 'Could not find a public or private accession "GSE999999"'),
                    "acc=GSE888888": (200, 'Accession "GSE888888" is currently private and is scheduled to be '
                                           'released on Jan 01, 2027.')})
    assert L.look_up("GSE999999", fetch=arch)["state"] == "missing"
    rec = L.look_up("GSE888888", fetch=arch)
    assert rec["state"] == "private" and "Jan 01, 2027" in rec["note"]


def test_ena_records_for_projects_and_runs():
    arch = Archive({"xml/PRJNA994130": (200, ENA_PROJECT), "xml/SRR9264388": (200, ENA_RUN),
                    "xml/PRJNA000001": (404, "")})
    rec = L.look_up("PRJNA994130", fetch=arch)
    assert rec["state"] == "found" and rec["organism"] == ["Homo sapiens"]
    assert rec["title"] == "Spatial transcriptomics of human glioblastoma & its margins"
    assert rec["facts"]["center"] == "Example University" and rec["facts"]["record"] == "project"
    run = L.look_up("SRR9264388", fetch=arch)
    assert run["state"] == "found" and "NextSeq" in run["title"]
    assert L.look_up("PRJNA000001", fetch=arch)["state"] == "missing"


def test_arrayexpress_dois_and_cellxgene():
    arch = Archive({"studies/E-MTAB-8410": (200, BIOSTUDIES), "datacite.org/dois/10.5281/zenodo.7880845": (200, DATACITE),
                    "datacite.org/dois/10.1038/s41586-019-1234-5": (404, ""),
                    "handles/10.1038/s41586-019-1234-5": (200, {"responseCode": 1}),
                    "datacite.org/dois/10.5061/dryad.nope": (404, ""), "handles/10.5061/dryad.nope": (404, {"responseCode": 100}),
                    "collections/0b9d8a04-bb9d-44da-aa27-705bb65b54eb": (200, CXG)})
    ae = L.look_up("E-MTAB-8410", fetch=arch)
    assert ae["state"] == "found" and ae["organism"] == ["Mus musculus"] and ae["title"] == "Mouse kidney single-cell atlas"
    assert ae["facts"]["released"] == "2020-02-01"
    z = L.look_up("10.5281/zenodo.7880845", fetch=arch)
    assert z["state"] == "found" and z["facts"]["type"] == "Dataset" and z["url"] == "https://zenodo.org/records/7880845"
    paper = L.look_up(L.Accession("10.1038/s41586-019-1234-5", "doi"), fetch=arch)
    assert paper["state"] == "found" and "paper" in paper["note"]
    assert L.look_up(L.Accession("10.5061/dryad.nope", "data_doi"), fetch=arch)["state"] == "missing"
    cx = L.look_up(L.Accession("0b9d8a04-bb9d-44da-aa27-705bb65b54eb", "cellxgene_collection"), fetch=arch)
    assert cx["state"] == "found" and cx["facts"]["cells"] == 2000 and cx["facts"]["datasets"] == 2
    assert "hippocampus" in cx["facts"]["tissue"]


def test_an_archive_that_cannot_be_reached_is_unknown_not_missing():
    arch = Archive({"acc=GSE131928": urllib.error.URLError("no route to host")})
    rec = L.look_up("GSE131928", fetch=arch)
    assert rec["state"] == "unknown" and "could not be reached" in rec["note"]
    assert L.look_up("GSE131928", fetch=Archive({"acc=GSE131928": (503, "busy")}))["state"] == "unknown"
    # archives this cannot ask: unknown, with the page to open
    ega = L.look_up("EGAS00001004422", fetch=arch)
    assert ega["state"] == "unknown" and ega["url"] == "https://ega-archive.org/studies/EGAS00001004422"
    assert L.look_up("not an accession", fetch=arch)["note"] == "not an accession GEMINGA recognises"


CHAT = """Assistant:
1. **Neftel et al. 2019** — Smart-seq2 single-cell RNA-seq of human glioblastoma, GSE131928, 24,000 cells.
2. **Ren et al. 2023** — Visium spatial transcriptomics of human glioblastoma sections, PRJNA994130.
3. **Made-up et al. 2024** — Visium of human glioblastoma, GSE999999.
4. **Mixed up** — single-cell RNA-seq of human kidney, E-MTAB-8410.
"""


def test_leads_are_checked_against_what_the_archive_says():
    arch = Archive({"acc=GSE131928": (200, GEO_GSE), "xml/PRJNA994130": (200, ENA_PROJECT),
                    "acc=GSE999999": (200, 'Could not find a public or private accession "GSE999999"'),
                    "studies/E-MTAB-8410": (200, BIOSTUDIES)})
    leads = mm.datasets_in(CHAT)
    seen = []
    out = {v["accession"]: v for v in L.check_leads(leads, fetch=arch, workers=3,
                                                     on_result=lambda i, v: seen.append(i))}
    assert sorted(seen) == [0, 1, 2, 3]
    assert out["GSE131928"]["state"] == "found" and "glioblastoma" in out["GSE131928"]["shared_words"]
    assert out["PRJNA994130"]["state"] == "found"
    assert out["GSE999999"]["state"] == "missing" and "made it up" in out["GSE999999"]["note"]
    mixed = out["E-MTAB-8410"]
    assert mixed["state"] == "differs" and "Homo sapiens" in mixed["note"] and "Mus musculus" in mixed["note"]


def test_a_title_with_nothing_in_common_differs():
    lead = {"id": "GSE131928", "title": "Visium spatial maps of mouse liver zonation", "organism": [],
            "accessions": [{"id": "GSE131928", "kind": "geo_series"}], "said_by": ["assistant"]}
    v = L.check_lead(lead, L.look_up("GSE131928", fetch=Archive({"acc=GSE131928": (200, GEO_GSE)})))
    assert v["state"] == "differs" and "shares no word" in v["note"]
