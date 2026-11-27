"""Datasets named in a conversation (geminga.mentions): every export format chat services give,
the shapes an answer takes (tables, numbered lists, 'Key: value' bullets, headings, prose), what
must not be taken for an accession or a turn, and the round trip into the Inventory."""
from __future__ import annotations

import json
import zipfile

import geminga as g
from geminga import mentions as mm

CLAUDE_MD = """You said: Find me single-cell and spatial datasets of human glioblastoma, ideally with raw counts.

Claude: Here are some well-known options:

## Single-cell RNA-seq

1. **Neftel et al. 2019 (Cell)** — GEO: GSE131928. Smart-seq2 and 10x of 28 IDH-wildtype GBMs; ~24,000 cells.
2. **Darmanis et al. 2017** — GSE84465, Smart-seq2 of 4 patients, 3,589 cells, tumour core and periphery.
3. **Abdelfattah et al. 2022** (GSE182109): 10x Chromium scRNA-seq of 18 glioma patients, 201,986 cells.

## Spatial

| Dataset | Accession | Organism | Technology | Notes |
|---|---|---|---|---|
| Ravi et al. 2022 | https://datadryad.org/stash/dataset/doi:10.5061/dryad.h70rxwdmj | Human | Visium | GBM atlas |
| Greenwald et al. 2024 | GSE237183 | Human | Visium + CODEX | |

### GBmap
- **Resource:** CELLxGENE collection https://cellxgene.cziscience.com/collections/999f2a15-3d7e-440b-96ae-2c806799c08c
- **Cells:** ~1.1 million
- **Organism:** human
- **Assay:** scRNA-seq (integrated)

Raw reads for Neftel: the 10x data are at GSE131928 and raw FASTQs via SRA SRP201016.

You said: thanks — any mouse models?

Claude: The GL261 model has scRNA-seq in GSE141946 (mouse, 10x); see PMID: 32004492 for details.
Model: GL261 cells implanted in C57BL/6 mice, 2 mm from the midline, imaged every 5 ms.
"""


def _by(leads):
    return {lead.id: lead for lead in leads}


def test_a_pasted_claude_chat():
    chat = mm.read_chat(CLAUDE_MD)
    assert [t.role for t in chat.turns] == ["user", "assistant", "user", "assistant"]
    leads = mm.datasets_in(chat)
    by = _by(leads)
    assert list(by) == ["GSE131928", "GSE84465", "GSE182109", "10.5061/dryad.h70rxwdmj", "GSE237183",
                        "999f2a15-3d7e-440b-96ae-2c806799c08c", "GSE141946"]
    n = by["GSE131928"]
    assert n.title == "Neftel et al. 2019 (Cell)" and n.year == 2019 and n.authors == "Neftel et al."
    assert n.accession_ids() == ["GSE131928", "SRP201016"] and n.mentions == 2      # raw reads joined it
    assert n.assay == ["scRNA-seq"] and "Smart-seq2" in n.platform and n.disease == ["glioblastoma"]
    assert n.n_cells == 24000 and n.said_by == ["assistant"] and n.repository == "GEO"
    a = by["GSE182109"]
    assert a.n_cells == 201986 and a.n_samples == 18 and a.platform == ["10x Chromium"] and a.disease == ["glioma"]
    d = by["GSE84465"]
    assert d.n_samples == 4 and d.n_cells == 3589 and d.organism == []                # nothing said: nothing guessed
    ravi = by["10.5061/dryad.h70rxwdmj"]                                             # a table row, a data DOI in a URL
    assert ravi.title == "Ravi et al. 2022" and ravi.organism == ["Homo sapiens"] and ravi.assay == ["Visium"]
    assert ravi.kind == "data_doi" and ravi.repository == "DOI"
    assert by["GSE237183"].assay == ["Visium", "CODEX"]
    gbmap = by["999f2a15-3d7e-440b-96ae-2c806799c08c"]                               # 'Key: value' bullets
    assert gbmap.title == "GBmap" and gbmap.repository == "CELLxGENE" and gbmap.n_cells == 1_100_000
    assert gbmap.organism == ["Homo sapiens"] and gbmap.assay == ["scRNA-seq"]
    gl = by["GSE141946"]
    assert gl.organism == ["Mus musculus"] and gl.pmid == "32004492"
    assert gl.n_cells is None                     # "GL261 cells" is a cell line, not 261 cells
    assert gl.disease == []                       # "5 ms" is not multiple sclerosis …
    assert "Mus musculus" in gl.organism and len(gl.organism) == 1                     # … nor "2 mm" a mouse twice


def test_only_what_the_model_said_and_only_what_you_said():
    assert {lead.id for lead in mm.datasets_in(CLAUDE_MD, roles=("user",))} == set()
    assert len(mm.datasets_in(CLAUDE_MD, roles=("assistant",))) == 7
    mixed = "User: is GSE84465 any good?\n\nAssistant: Yes — GSE84465 is Smart-seq2; also try GSE131928."
    by = _by(mm.datasets_in(mixed))
    assert by["GSE84465"].said_by == ["user", "assistant"] and by["GSE84465"].mentions == 2
    assert by["GSE131928"].said_by == ["assistant"]


def test_prose_with_several_series_is_split_by_sentence():
    text = ("For glioma we could use GSE131928 from Neftel et al. 2019, which is human Smart-seq2. "
            "The mouse GL261 data are in GSE141946 (10x Chromium). Both GSE84465 and GSE138794 are human too.")
    by = _by(mm.datasets_in(text))
    assert set(by) == {"GSE131928", "GSE141946", "GSE84465", "GSE138794"}
    assert by["GSE131928"].organism == ["Homo sapiens"] and by["GSE131928"].year == 2019
    assert by["GSE141946"].organism == ["Mus musculus"] and by["GSE141946"].platform == ["10x Chromium"]
    assert by["GSE138794"].organism == ["Homo sapiens"]


def test_children_join_their_study_and_heading_accessions_count():
    text = """### GSE131928 — Neftel et al. 2019
- Organism: human
- Runs: SRR9264383, SRR9264384 (GSM3828672)
- Platform: GPL24676
"""
    leads = mm.datasets_in(text)
    assert len(leads) == 1
    lead = leads[0]
    assert lead.id == "GSE131928" and lead.title == "Neftel et al. 2019"
    assert lead.accession_ids() == ["GSE131928", "SRR9264383", "SRR9264384", "GSM3828672", "GPL24676"]
    assert lead.organism == ["Homo sapiens"]


def test_what_is_not_a_dataset():
    text = """User: what is a good review?

Assistant: See https://doi.org/10.1038/s41586-019-1234-5 and https://www.nature.com/articles/xyz, or the
bioRxiv preprint 10.1101/2023.01.01.123456. Model: a hierarchical one. A 10x increase in depth helps;
sections were 5 ms apart and 2 mm thick. PMC1234567 has the methods.
"""
    chat = mm.read_chat(text)
    assert [t.role for t in chat.turns] == ["user", "assistant"]          # "Model: …" is not a speaker
    assert mm.datasets_in(chat) == []                                      # papers and pages, no data


def test_a_data_portal_page_is_a_lead_and_a_url_carrying_an_accession_is_not_twice():
    text = ("Spatial data: https://www.10xgenomics.com/datasets/human-glioblastoma-visium-1-standard and GEO "
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194329 (Visium).")
    leads = mm.datasets_in(text)
    ids = [lead.id for lead in leads]
    assert ids == ["https://www.10xgenomics.com/datasets/human-glioblastoma-visium-1-standard", "GSE194329"] or \
        ids == ["GSE194329", "https://www.10xgenomics.com/datasets/human-glioblastoma-visium-1-standard"] or \
        set(ids) == {"https://www.10xgenomics.com/datasets/human-glioblastoma-visium-1-standard", "GSE194329"}
    by = _by(leads)
    assert by["GSE194329"].urls == ["https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194329"]
    assert by["https://www.10xgenomics.com/datasets/human-glioblastoma-visium-1-standard"].repository == "10x Genomics"


def test_claude_chatgpt_and_gemini_exports(tmp_path):
    claude = [{"uuid": "c1", "name": "GBM data", "chat_messages": [
        {"sender": "human", "text": "glioma single-cell?", "content": [{"type": "text", "text": "glioma single-cell?"}]},
        {"sender": "assistant", "text": "", "content": [{"type": "text", "text": "Try GSE131928 (human, Smart-seq2)."}]},
    ]}]
    chatgpt = [{"title": "Spatial", "current_node": "c", "mapping": {
        "a": {"message": None, "parent": None, "children": ["b"]},
        "b": {"message": {"author": {"role": "user"}, "content": {"content_type": "text", "parts": ["mouse brain Visium?"]}},
              "parent": "a", "children": ["c", "x"]},
        "x": {"message": {"author": {"role": "assistant"}, "content": {"content_type": "text", "parts": ["abandoned GSE1111111"]}},
              "parent": "b", "children": []},
        "c": {"message": {"author": {"role": "assistant"}, "metadata": {"model_slug": "gpt-x"},
                          "content": {"content_type": "text", "parts": ["E-MTAB-11114 is mouse brain Visium."]}},
              "parent": "b", "children": []},
    }}]
    gemini = [{"header": "Gemini Apps", "title": "Prompted zebrafish atlas?", "time": "2026-10-02T10:00:00Z",
               "safeHtmlItem": [{"html": "<p>The zebrafish atlas is <b>GSE112294</b> (Drop-seq).</p>"}]},
              {"header": "Gemini Apps", "title": "Prompted older one", "time": "2026-10-01T10:00:00Z",
               "safeHtmlItem": [{"html": "<ul><li>PRJNA563998 — fish</li></ul>"}]}]
    (tmp_path / "claude.json").write_text(json.dumps(claude))
    with zipfile.ZipFile(tmp_path / "chatgpt.zip", "w") as z:
        z.writestr("export/conversations.json", json.dumps(chatgpt))
        z.writestr("export/chat.html", "<html></html>")
    (tmp_path / "MyActivity.json").write_text(json.dumps(gemini))

    c = mm.read_chats(str(tmp_path / "claude.json"))
    assert c[0].format == "claude" and c[0].title == "GBM data" and [t.role for t in c[0].turns] == ["user", "assistant"]
    assert [lead.id for lead in mm.datasets_in(str(tmp_path / "claude.json"))] == ["GSE131928"]

    c = mm.read_chats(str(tmp_path / "chatgpt.zip"))
    assert c[0].format == "chatgpt" and c[0].turns[-1].model == "gpt-x"
    leads = mm.datasets_in(str(tmp_path / "chatgpt.zip"))
    assert [lead.id for lead in leads] == ["E-MTAB-11114"]                 # the branch the user left is not read
    assert leads[0].organism == ["Mus musculus"] and leads[0].tissue == ["brain"] and leads[0].chat == "Spatial"

    c = mm.read_chats(str(tmp_path / "MyActivity.json"))
    assert [x.format for x in c] == ["gemini", "gemini"] and c[0].title == "older one"     # oldest first
    by = _by(mm.datasets_in(str(tmp_path / "MyActivity.json")))
    assert set(by) == {"GSE112294", "PRJNA563998"} and by["GSE112294"].platform == ["Drop-seq"]


def test_messages_lists_and_html_pages():
    msgs = [{"role": "system", "content": "be brief"},
            {"role": "user", "content": "human lung?"},
            {"role": "assistant", "content": [{"type": "text", "text": "HCA project https://data.humancellatlas.org/explore/projects/c4077b3c-5c98-4d26-a614-246d12c2e5d7 (lung, 10x)"},
                                               {"type": "tool_use", "name": "x", "input": {}}]}]
    by = _by(mm.datasets_in(msgs))
    lead = by["c4077b3c-5c98-4d26-a614-246d12c2e5d7"]
    assert lead.repository == "Human Cell Atlas" and lead.tissue == ["lung"] and lead.said_by == ["assistant"]
    page = """<html><body><h2>Kidney datasets</h2>
    <table><tr><th>Study</th><th>Accession</th><th>Species</th><th>Cells</th></tr>
    <tr><td>Stewart 2019</td><td><a href="https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-7407">E-MTAB-7407</a></td>
        <td>human</td><td>40,268</td></tr>
    <tr><td>Park 2018</td><td>GSE107585</td><td>mouse</td><td>57,979</td></tr></table>
    <script>var GSE999999 = 1;</script></body></html>"""
    chat = mm.read_chat(page)
    assert chat.format == "html"
    by = _by(mm.datasets_in(chat))
    assert set(by) == {"E-MTAB-7407", "GSE107585"}                        # nothing from the script
    assert by["E-MTAB-7407"].title == "Stewart 2019" and by["E-MTAB-7407"].n_cells == 40268
    assert by["E-MTAB-7407"].organism == ["Homo sapiens"] and by["E-MTAB-7407"].tissue == ["kidney"]
    assert by["GSE107585"].organism == ["Mus musculus"] and by["GSE107585"].n_cells == 57979


def test_the_inventory_reads_the_sheet(tmp_path):
    leads = mm.datasets_in(CLAUDE_MD)
    path = mm.write_sheet(leads, tmp_path / "wanted.csv", extra={"topic": ["t"] * len(leads)})
    pieces = g.read_descriptions(path)
    assert [p.id for p in pieces][:2] == ["GSE131928", "GSE84465"]
    p = {x.id: x for x in pieces}
    assert p["GSE131928"].accession_ids() == ["GSE131928", "SRP201016"]
    assert p["GSE131928"].expected["n_cells"] == 24000 and p["GSE131928"].title.startswith("Neftel")
    assert p["GSE237183"].facets["organism"] == "Homo sapiens"
    assert p["GSE182109"].expected["n_samples"] == 18
    assert p["GSE131928"].row["topic"] == "t"
    t = mm.leads_table(leads)
    assert t.num_rows == len(leads) and t.column("accessions")[0].as_py() == ["GSE131928", "SRP201016"]


def test_a_large_chat_is_read_quickly():
    import time
    block = CLAUDE_MD.replace("GSE131928", "GSE{n}")
    text = "\n\n".join(block.replace("{n}", str(200000 + i)) for i in range(200))
    t = time.perf_counter()
    leads = mm.datasets_in(text)
    assert time.perf_counter() - t < 20
    assert len(leads) >= 200


GEMINI_TXT = """Gemini said: Here are a few glioma resources you can download:

**1. The Cancer Genome Atlas (TCGA) - Glioblastoma (TCGA-GBM)**
* **Data type:** Bulk RNA-seq, WES, methylation
* **Samples:** ~600 patients
* **Access:** GDC portal (https://portal.gdc.cancer.gov/projects/TCGA-GBM)

**2. CGGA**
* **Description:** Chinese Glioma Genome Atlas, bulk RNA-seq of ~2,000 Chinese glioma patients.
* **Link:** http://www.cgga.org.cn

**3. IVY GAP**
* **GEO Accession:** GSE107560 (please verify)
* **Organism:** Homo sapiens

You said: and spatial?

Gemini said: Try **Ren et al. 2023**: Visium on 16 GBM sections, deposited under PRJNA994130 and processed data on
Zenodo (https://zenodo.org/records/8238479).
"""


def test_a_gemini_answer_with_bold_headings_and_field_bullets():
    chat = mm.read_chat(GEMINI_TXT)
    assert [t.role for t in chat.turns] == ["assistant", "user", "assistant"]
    by = _by(mm.datasets_in(chat))
    assert list(by) == ["TCGA-GBM", "http://www.cgga.org.cn", "GSE107560", "PRJNA994130"]
    tcga = by["TCGA-GBM"]
    assert tcga.title == "The Cancer Genome Atlas (TCGA) - Glioblastoma" and tcga.repository == "TCGA (GDC)"
    assert tcga.assay == ["bulk RNA-seq", "WES", "methylation"] and tcga.n_samples == 600
    assert tcga.urls == ["https://portal.gdc.cancer.gov/projects/TCGA-GBM"]
    assert by["http://www.cgga.org.cn"].repository == "CGGA" and by["http://www.cgga.org.cn"].n_samples == 2000
    assert by["GSE107560"].title == "IVY GAP" and by["GSE107560"].organism == ["Homo sapiens"]
    ren = by["PRJNA994130"]
    assert ren.title == "Ren et al. 2023" and ren.accession_ids() == ["PRJNA994130", "10.5281/zenodo.8238479"]
    assert ren.assay == ["Visium"] and ren.disease == ["glioblastoma"] and ren.year == 2023


def test_a_size_column_counts_what_it_says_it_counts():
    t = ("Assistant:\n| Study | Accession | Assay | Organism | Size |\n|---|---|---|---|---|\n"
         "| Ren et al. 2023, glioblastoma sections | PRJNA994130 | Visium | human | 16 sections |\n"
         "| Neftel et al. 2019 | GSE131928 | Smart-seq2 | human | ~24,000 cells |\n")
    by = {lead.id: lead for lead in mm.datasets_in(t)}
    assert by["PRJNA994130"].n_cells is None and by["PRJNA994130"].n_samples == 16
    assert by["GSE131928"].n_cells == 24000
    # the column names are not what a dataset is about
    assert "Assay" not in by["PRJNA994130"].text() and "Visium" in by["PRJNA994130"].text()
