"""Keywords and LDA topics (geminga.topics): planted topics come back, the fit equals
scikit-learn's batch variational Bayes where scikit-learn is installed, the number of topics is
chosen sensibly, niches rank their datasets first, and conversation leads get topics and features."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from geminga import mentions as mm
from geminga import topics as T

VOCABS = [["visium", "spatial", "spot", "section", "slide", "tissue", "transcriptomics", "deconvolution"],
          ["smart-seq2", "single", "cell", "scrna-seq", "dissociation", "droplet", "barcode", "umi"],
          ["mri", "flair", "lesion", "white", "matter", "scan", "t1w", "segmentation"]]


def _planted(n=60, seed=3, noise=3):
    rng = np.random.default_rng(seed)
    docs, truth = [], []
    for i in range(n):
        t = i % len(VOCABS)
        words = list(rng.choice(VOCABS[t], 25)) + list(rng.choice(sum(VOCABS, []), noise))
        docs.append(" ".join(words))
        truth.append(t)
    return docs, truth


def _accuracy(pred, truth, k):
    return max(np.mean([p[x] == y for x, y in zip(pred, truth)]) for p in itertools.permutations(range(k)))


def test_digamma_and_the_dirichlet_expectation():
    sp = pytest.importorskip("scipy.special")
    x = np.array([1e-3, 0.01, 0.5, 1.0, 2.5, 7.0, 30.0, 1e4])
    assert np.max(np.abs(T._digamma(x) - sp.psi(x))) < 1e-10


def test_planted_topics_come_back_and_are_labelled_by_their_own_words():
    docs, truth = _planted()
    tm = T.topic_model(docs, 3, seed=0)
    assert _accuracy(tm.doc_topic.argmax(1), truth, 3) == 1.0
    topics = tm.topics(5)
    assert len(topics) == 3 and abs(sum(t.share for t in topics) - 1) < 1e-6
    for t in topics:
        own = [v for v in VOCABS if set(w for w, _ in t.words[:4]) <= set(v)]
        assert own, t.words                      # each topic's top words are one planted vocabulary
    # the same texts give the same topics
    again = T.topic_model(docs, 3, seed=0)
    assert np.allclose(again.doc_topic, tm.doc_topic) and again.perplexity == tm.perplexity


def test_the_fit_equals_scikit_learns_batch_variational_bayes():
    lda = pytest.importorskip("sklearn.decomposition").LatentDirichletAllocation
    docs, _ = _planted(n=45, seed=5, noise=6)
    tm = T.topic_model(docs, 3, seed=0)
    X = np.zeros((tm.corpus.n, len(tm.vocab)))
    for d, (ids, c) in enumerate(zip(tm.corpus.ids, tm.corpus.counts)):
        X[d, ids] = c
    sk = lda(3, learning_method="batch", max_iter=200, random_state=0).fit(X)
    assert abs(tm.perplexity - sk.perplexity(X)) / sk.perplexity(X) < 0.02
    assert _accuracy(tm.doc_topic.argmax(1), sk.transform(X).argmax(1), 3) == 1.0


def test_the_number_of_topics_is_chosen_and_tiny_corpora_get_one():
    docs, _ = _planted(n=48)
    assert T.topic_model(docs, seed=0).k == 3
    assert T.topic_model(["visium spatial", "mri flair"], seed=0).k == 1


def test_a_niche_ranks_its_datasets_first():
    docs, truth = _planted()
    tm = T.topic_model(docs, 3, seed=0)
    top = [d for d, _ in tm.rank("spatial visium slides of tissue sections")[:15]]
    assert all(truth[d] == 0 for d in top)
    top = [d for d, _ in tm.rank("FLAIR lesion segmentation")[:15]]
    assert all(truth[d] == 2 for d in top)


def test_keywords_set_each_text_apart_and_skip_filler():
    kw = T.keywords(["Visium spatial transcriptomics of glioblastoma tumour sections, dataset available on GEO",
                     "Smart-seq2 single-cell RNA-seq of glioblastoma tumours, data available",
                     "FLAIR MRI scans with white matter lesions"], 3)
    words = [[w for w, _ in row] for row in kw]
    assert "visium" in words[0] and "smart-seq2" in words[1] and "flair" in words[2]
    flat = sum(words, [])
    assert not {"dataset", "available", "data", "geo", "of"} & set(flat)
    assert T.tokenize("Tumours and tumors in GSE131928 at https://x.org/a, 24,000 cells") == ["tumor", "tumor", "cell"]


def test_two_word_terms_are_terms_not_chance_meetings():
    texts = ["spatial transcriptomics of the human brain", "spatial transcriptomics of mouse kidney",
             "white matter lesions on MRI", "white matter hyperintensities", "brain kidney lesions"]
    c = T._Corpus(texts)
    assert "spatial transcriptomics" in c.vocab and "white matter" in c.vocab
    assert "brain kidney" not in c.vocab


CHAT = """Assistant:
## Spatial
1. **Ravi et al. 2022** — Visium spatial transcriptomics of human glioblastoma sections, GSE194329.
2. **Ren et al. 2023** — Visium spatial transcriptomics of glioblastoma, 16 sections, PRJNA994130.
3. **Greenwald et al. 2024** — Visium + CODEX spatial maps of human glioblastoma, GSE237183.
## Single cell
4. **Neftel et al. 2019** — Smart-seq2 single-cell RNA-seq of human glioblastoma, GSE131928, 24,000 cells.
5. **Darmanis et al. 2017** — Smart-seq2 single-cell RNA-seq of glioblastoma, GSE84465, 3,589 cells.
6. **Abdelfattah et al. 2022** — 10x Chromium single-cell RNA-seq of human glioma, GSE182109, 201,986 cells.
## Imaging
7. **MSLUB** — FLAIR MRI scans of multiple sclerosis lesions, white matter, https://openneuro.org/datasets/ds004311
8. **ISBI 2015** — FLAIR and T1w MRI scans with MS lesion segmentation, white matter, syn5600823.
"""


def test_conversation_leads_get_topics_keywords_and_features():
    leads = mm.datasets_in(CHAT)
    assert len(leads) == 8
    d = T.describe_leads(leads, seed=0)
    assert d["n_topics"] == 3 and len(d["leads"]) == 8           # spatial, single-cell, MS imaging
    topic_of = {x["id"]: x["topic"] for x in d["leads"]}
    assert topic_of["GSE194329"] == topic_of["PRJNA994130"] == topic_of["GSE237183"]
    assert topic_of["GSE131928"] == topic_of["GSE84465"] == topic_of["GSE182109"]
    assert topic_of["syn5600823"] == topic_of["ds004311"]
    assert len({topic_of["GSE194329"], topic_of["GSE131928"], topic_of["syn5600823"]}) == 3
    spatial = d["topics"][topic_of["GSE194329"]]
    assert dict(spatial["features"]["assay"])["Visium"] > 0.5      # a topic's features: its datasets' facets
    assert all(x["keywords"] for x in d["leads"])
    assert "visium" in d["keywords"]
    assert T.describe_leads([]) == {"topics": [], "leads": [], "keywords": [], "n_topics": 0}


def test_authors_are_not_keywords():
    d = T.describe_leads(mm.datasets_in(CHAT), seed=0)
    flat = set(d["keywords"]) | {w for x in d["leads"] for w in x["keywords"]}
    assert not {"neftel", "darmanis", "ravi", "greenwald", "abdelfattah"} & flat
