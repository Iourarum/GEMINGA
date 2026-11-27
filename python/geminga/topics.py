"""Keywords and topics: what a set of datasets is about, from the words used to describe them.

Two tools that need nothing but numpy:

* **Keywords** — TF-IDF over the descriptions, with the domain's two-word terms kept whole
  ("spatial transcriptomics", "tumour microenvironment") and its filler left out ("dataset",
  "available", "et al.").
* **Topics** — Latent Dirichlet Allocation, fitted by batch variational Bayes (Blei, Ng and
  Jordan 2003; the batch form of Hoffman, Blei and Bach 2010, as scikit-learn's ``batch`` mode).
  Each description becomes a mixture of topics, each topic a distribution over words. Topics are
  shown by their most *relevant* words (Sievert and Shirley 2014, λ = 0.6): frequent in the
  topic and rarer elsewhere, so a topic is not labelled by the words every topic shares.

    tm = g.topic_model([lead.text() for lead in leads], facets=[lead.facets() ...])
    for t in tm.topics():
        print(t.label, t.share, t.features)       # its words, and the organisms/assays of its datasets
    tm.rank("spatial glioblastoma")              # the datasets closest to a niche, best first

Small corpora are the normal case here — a conversation names ten or forty datasets — so the
number of topics is chosen by topic coherence (UMass) among a few candidates, and every fit is
seeded: the same descriptions give the same topics.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

__all__ = ["tokenize", "keywords", "TopicModel", "Topic", "topic_model", "describe_leads", "STOPWORDS"]


# ---------------------------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------------------------

#: English function words, and the words every dataset description uses.
STOPWORDS = frozenset("""
a about above after again against all also although am among an and any are around as at be because been
before being below between both but by can could did do does doing down during each either else etc even
ever every few for from further had has have having he her here hers him his how however i if in into is it
its itself just less like many may me might more most much must my near neither no nor not now of off often
on once one only or other others our ours out over own per perhaps please rather same see seem several shall
she should since so some such than that the their theirs them then there these they this those though
through thus to too toward under until up upon us use used uses using very via was we well were what when
where whether which while who whom whose why will with within without would yet you your yours
dataset datasets data study studies paper papers et al available availability accession accessions access
link links found also include includes including included provide provides provided download downloads
geo sra ena ncbi ebi doi pmid url http https www com org html good great useful option options try trying
contain contains containing sample samples total approx approximately around roughly ~ e.g i.e eg ie vs
deposited processed raw file files resource resources here note notes level levels look looks need needs
like large small high low new well known best main primary related relevant recommend recommended consider
""".split())

#: British spellings and plurals folded to one form, so "tumours" and "tumor" are one word.
_FOLD = {"tumour": "tumor", "tumours": "tumor", "tumors": "tumor", "haematopoietic": "hematopoietic",
         "oesophagus": "esophagus", "oesophageal": "esophageal", "foetal": "fetal", "leukaemia": "leukemia",
         "anaemia": "anemia", "paediatric": "pediatric", "oestrogen": "estrogen", "haematological": "hematological",
         "colour": "color", "behaviour": "behavior", "glioblastomas": "glioblastoma", "gliomas": "glioma",
         "cells": "cell", "nuclei": "nucleus", "patients": "patient", "donors": "donor", "mice": "mouse",
         "sections": "section", "slides": "slide", "spots": "spot", "regions": "region", "types": "type",
         "samples": "sample", "atlases": "atlas", "lesions": "lesion", "organoids": "organoid", "models": "model",
         "lines": "line", "genes": "gene", "proteins": "protein", "tissues": "tissue", "tumorspheres": "tumorsphere"}

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+\-'’]*[a-z0-9+]|[a-z]")
_ACCESSIONISH = re.compile(r"^(?:gs[em]|gpl|[sed]r[rxps]|prj[a-z]+|sam[a-z]*|ega[sdf]|e-[a-z]{4}|cn[psxra]|cra|hra|"
                           r"stds|scp|pxd|syn|mtbls|ds|phs|pmc|tcga|doi)\d")


_BREAK = re.compile(r"[.;:!?|()\[\]\n—–]+(?:\s|$)|\s[-–—]\s")


def tokenize(text: str, breaks: bool = False) -> list:
    """Lower-case content words of a description: no function words, numbers, accession ids or
    addresses; British spellings and common plurals folded ('tumours' → 'tumor'). With
    `breaks`, a "|" marks where a sentence or a field ends, so two-word terms never span one."""
    s = str(text or "").lower()
    s = re.sub(r"(?:https?|ftp)://\S+|10\.\d{4,9}/\S+", " ", s)          # addresses and DOIs
    if breaks:
        s = _BREAK.sub(" \x00 ", s)
    out = []
    for m in re.finditer(_TOKEN.pattern + "|\x00", s):
        if m.group(0) == "\x00":
            if out and out[-1] != "|":
                out.append("|")
            continue
        w = m.group(0).strip("-'’")
        if len(w) < 2 or w in STOPWORDS or w.replace(",", "").replace(".", "").isdigit():
            continue
        if _ACCESSIONISH.match(w) or (re.fullmatch(r"[a-z]?\d[\d.,]*[a-z]?", w) and w != "10x"):
            continue
        w = _FOLD.get(w, w)
        if w in STOPWORDS:
            continue
        out.append(w)
    return out


def _with_phrases(docs: list, min_count: int = 2) -> list:
    """Two-word terms joined into one token ("spatial transcriptomics") when they recur in more
    than one text and make up at least half the uses of the rarer of their two words — a term,
    not two words that happen to meet."""
    pairs, in_docs, words = Counter(), Counter(), Counter()
    for d in docs:
        dp = [p for p in zip(d, d[1:]) if "|" not in p]
        pairs.update(dp)
        in_docs.update(set(dp))
        words.update(w for w in d if w != "|")
    keep = {p for p, c in pairs.items()
            if c >= min_count and in_docs[p] >= 2 and p[0] != p[1] and c >= 0.5 * min(words[p[0]], words[p[1]])}
    if not keep:
        return docs
    out = []
    for d in docs:
        nd, i = [], 0
        while i < len(d):
            if i + 1 < len(d) and (d[i], d[i + 1]) in keep:
                nd.append(f"{d[i]} {d[i + 1]}")
                i += 2
            else:
                nd.append(d[i])
                i += 1
        out.append(nd)
    return out


class _Corpus:
    """Documents as word ids and counts over a vocabulary."""

    def __init__(self, texts: Sequence[str], min_df: Optional[int] = None, max_df: float = 0.95,
                 max_words: int = 5000, phrases: bool = True):
        toks = [tokenize(t, breaks=True) for t in texts]
        if phrases:
            toks = _with_phrases(toks)
        toks = [[w for w in d if w != "|"] for d in toks]
        n = len(toks)
        df = Counter()
        for d in toks:
            df.update(set(d))
        if min_df is None:
            min_df = 1 if n < 20 else 2
        limit = max(1, int(math.floor(max_df * n))) if n >= 4 else n
        words = [w for w, c in df.items() if c >= min_df and c <= limit]
        words.sort(key=lambda w: (-df[w], w))
        words = words[:max_words]
        words.sort()
        self.vocab = words
        self.index = {w: i for i, w in enumerate(words)}
        self.df = np.array([df[w] for w in words], np.float64)
        self.tokens = toks
        self.ids, self.counts = [], []
        for d in toks:
            c = Counter(self.index[w] for w in d if w in self.index)
            ids = np.array(sorted(c), np.int64)
            self.ids.append(ids)
            self.counts.append(np.array([c[i] for i in ids], np.float64))
        self.n = n

    def tfidf(self) -> np.ndarray:
        """(documents × words) TF-IDF, rows L2-normalised (smooth idf, as scikit-learn)."""
        idf = np.log((1 + self.n) / (1 + self.df)) + 1.0
        m = np.zeros((self.n, len(self.vocab)))
        for d, (ids, cnt) in enumerate(zip(self.ids, self.counts)):
            if len(ids):
                m[d, ids] = cnt * idf[ids]
        norm = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norm > 0, norm, 1)


_DOMAIN: Optional[frozenset] = None


def _domain_words() -> frozenset:
    """Single words the facet vocabularies know (assays, platforms, tissues, diseases, organisms)."""
    global _DOMAIN
    if _DOMAIN is None:
        from .harmonize import Vocabulary
        v = Vocabulary()
        out = set()
        for table in ("assay", "platform", "tissue", "disease", "organism", "perturbation"):
            for label, syns in v.tables.get(table, {}).items():
                for w in list(syns) + [label.lower()]:
                    out.update(t for t in tokenize(w) if len(t) > 2)
        _DOMAIN = frozenset(out)
    return _DOMAIN


def keywords(texts: Sequence[str], k: int = 8) -> list:
    """The `k` words (or two-word terms) that set each text apart from the others, best first:
    [[(word, score), …] per text]. Words the facet vocabularies know — assays, platforms,
    tissues, diseases — weigh a quarter more, so 'Visium' outranks 'sections' when both are
    equally rare. One text alone is scored against nothing: its most frequent words."""
    c = _Corpus(list(texts))
    if not c.vocab:
        return [[] for _ in texts]
    dom = _domain_words()
    boost = np.array([1.25 if (w in dom or any(p in dom for p in w.split(" "))) else 1.0 for w in c.vocab])
    m = c.tfidf() * boost
    out = []
    for d in range(c.n):
        row = m[d]
        top = np.argsort(-row, kind="stable")[:k]
        out.append([(c.vocab[i], round(float(row[i]), 4)) for i in top if row[i] > 0])
    return out


# ---------------------------------------------------------------------------------------------
# LDA by batch variational Bayes
# ---------------------------------------------------------------------------------------------

def _digamma(x):
    """ψ(x) for positive x: recurrence up to 6, then the asymptotic series (|error| < 1e-12)."""
    x = np.array(x, np.float64, copy=True)
    r = np.zeros_like(x)
    for _ in range(6):
        small = x < 6
        if not small.any():
            break
        r[small] -= 1.0 / x[small]
        x = np.where(small, x + 1.0, x)
    f = 1.0 / (x * x)
    t = f * (-1 / 12 + f * (1 / 120 + f * (-1 / 252 + f * (1 / 240 + f * (-1 / 132)))))
    return r + np.log(x) - 0.5 / x + t


try:                                          # scipy's is faster; ours is the fallback
    from scipy.special import psi as _psi
except Exception:                             # pragma: no cover - scipy is optional
    _psi = _digamma


def _dirichlet_expectation(a):
    """E[log X] for X ~ Dirichlet(a), row-wise."""
    if a.ndim == 1:
        return _psi(a) - _psi(a.sum())
    return _psi(a) - _psi(a.sum(axis=1))[:, None]


def _e_step(ids, counts, exp_elogbeta, alpha, max_iter=100, tol=1e-3, rng=None, gamma=None):
    """Per-document variational parameters γ (documents × topics) and sufficient statistics."""
    k = exp_elogbeta.shape[0]
    n = len(ids)
    if gamma is None:
        gamma = np.ones((n, k)) if rng is None else rng.gamma(100.0, 0.01, (n, k))
    sstats = np.zeros_like(exp_elogbeta)
    for d in range(n):
        idx, cnt = ids[d], counts[d]
        if len(idx) == 0:
            gamma[d] = alpha
            continue
        g = gamma[d]
        eb = exp_elogbeta[:, idx]
        et = np.exp(_dirichlet_expectation(g))
        norm = et @ eb + 1e-100
        for _ in range(max_iter):
            last = g
            g = alpha + et * ((cnt / norm) @ eb.T)
            et = np.exp(_dirichlet_expectation(g))
            norm = et @ eb + 1e-100
            if np.mean(np.abs(g - last)) < tol:
                break
        gamma[d] = g
        sstats[:, idx] += np.outer(et, cnt / norm)
    return gamma, sstats


@dataclass
class Topic:
    """One topic: its relevant words, its share of the corpus, and its documents."""
    index: int
    words: list                          # [(word, weight)], most relevant first
    share: float                         # mean proportion over documents
    docs: list = field(default_factory=list)      # documents where it is the largest topic
    coherence: float = 0.0
    #: facet -> [(value, fraction)]: the fraction of the topic's documents, each weighted by how
    #: much of it is this topic, whose facets include the value
    features: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return ", ".join(w for w, _ in self.words[:3])

    def to_dict(self) -> dict:
        return {"index": self.index, "label": self.label, "words": [[w, round(x, 4)] for w, x in self.words],
                "share": round(self.share, 4), "docs": self.docs, "coherence": round(self.coherence, 4),
                "features": {k: [[v, round(x, 4)] for v, x in vs] for k, vs in self.features.items()}}


class TopicModel:
    """LDA over a set of descriptions (see the module's notes)."""

    def __init__(self, texts: Sequence[str], n_topics: int, *, seed: int = 0, max_iter: int = 200,
                 tol: float = 1e-4, alpha: Optional[float] = None, eta: Optional[float] = None,
                 corpus: Optional[_Corpus] = None, facets: Optional[Sequence[dict]] = None):
        self.texts = list(texts)
        self.corpus = corpus or _Corpus(self.texts)
        self.k = max(1, int(n_topics))
        self.alpha = 1.0 / self.k if alpha is None else float(alpha)
        self.eta = 1.0 / self.k if eta is None else float(eta)
        self.seed = seed
        self.facets = list(facets) if facets is not None else None
        rng = np.random.default_rng(seed)
        v = max(1, len(self.corpus.vocab))
        lam = rng.gamma(100.0, 0.01, (self.k, v))
        gamma = None
        bound, n_iter = None, 0
        for it in range(max_iter):
            exp_elogbeta = np.exp(_dirichlet_expectation(lam))
            gamma, sstats = _e_step(self.corpus.ids, self.corpus.counts, exp_elogbeta, self.alpha,
                                    rng=np.random.default_rng(seed + 1), gamma=None if gamma is None else gamma)
            lam = self.eta + sstats * exp_elogbeta
            n_iter = it + 1
            if it % 5 == 4 or it == max_iter - 1:
                b = self._perplexity(lam, gamma)
                if bound is not None and abs(bound - b) / max(b, 1e-12) < tol:
                    bound = b
                    break
                bound = b
        self.lam = lam
        self.gamma = gamma
        self.n_iter = n_iter
        self.perplexity = self._perplexity(lam, gamma)
        tot = gamma.sum(axis=1, keepdims=True)
        self.doc_topic = gamma / np.where(tot > 0, tot, 1)

    # ---- the bound and perplexity, as scikit-learn computes them ----
    def _bound(self, lam, gamma):
        ids, counts = self.corpus.ids, self.corpus.counts
        elogt = _dirichlet_expectation(gamma)
        elogb = _dirichlet_expectation(lam)
        score = 0.0
        for d in range(len(ids)):
            if len(ids[d]) == 0:
                continue
            temp = elogt[d][:, None] + elogb[:, ids[d]]
            mx = temp.max(axis=0)
            norm = np.log(np.sum(np.exp(temp - mx), axis=0)) + mx
            score += float(np.dot(counts[d], norm))
        k = self.k
        score += float(np.sum((self.alpha - gamma) * elogt))
        score += float(np.sum(_gammaln(gamma) - _gammaln(self.alpha)))
        score += float(np.sum(_gammaln(self.alpha * k) - _gammaln(gamma.sum(axis=1))))
        v = lam.shape[1]
        score += float(np.sum((self.eta - lam) * elogb))
        score += float(np.sum(_gammaln(lam) - _gammaln(self.eta)))
        score += float(np.sum(_gammaln(self.eta * v) - _gammaln(lam.sum(axis=1))))
        return score

    def _perplexity(self, lam, gamma) -> float:
        words = float(sum(c.sum() for c in self.corpus.counts))
        if words == 0:
            return float("inf")
        return float(np.exp(-self._bound(lam, gamma) / words))

    # ---- what it found ----
    @property
    def vocab(self) -> list:
        return self.corpus.vocab

    def topic_word(self) -> np.ndarray:
        """p(word | topic), (topics × words)."""
        return self.lam / self.lam.sum(axis=1, keepdims=True)

    def relevance(self, lam_weight: float = 0.6) -> np.ndarray:
        """Sievert and Shirley's relevance: λ·log p(w|k) + (1−λ)·log(p(w|k) / p(w))."""
        phi = self.topic_word()
        counts = np.zeros(len(self.vocab))
        for ids, cnt in zip(self.corpus.ids, self.corpus.counts):
            counts[ids] += cnt
        pw = counts / max(counts.sum(), 1)
        pw = np.where(pw > 0, pw, 1e-12)
        return lam_weight * np.log(phi) + (1 - lam_weight) * np.log(phi / pw)

    def coherence(self, n_words: int = 10) -> np.ndarray:
        """UMass coherence of each topic's top words over these documents (higher is better)."""
        sets = [set(ids.tolist()) for ids in self.corpus.ids]
        phi = self.topic_word()
        out = np.zeros(self.k)
        for t in range(self.k):
            top = np.argsort(-phi[t])[:n_words]
            s, pairs = 0.0, 0
            for i in range(1, len(top)):
                for j in range(i):
                    wi, wj = top[i], top[j]
                    dj = sum(1 for d in sets if wj in d)
                    dij = sum(1 for d in sets if wi in d and wj in d)
                    if dj:
                        s += math.log((dij + 1) / dj)
                        pairs += 1
            out[t] = s / pairs if pairs else 0.0
        return out

    def topics(self, n_words: int = 8) -> list:
        """The topics, largest first, each with its most relevant words and — when facets were
        given — the facet values of its documents, weighted by how much of each is the topic."""
        rel = self.relevance()
        phi = self.topic_word()
        coh = self.coherence()
        dom = self.doc_topic.argmax(axis=1) if self.corpus.n else np.array([], int)
        out = []
        for t in range(self.k):
            order = np.argsort(-rel[t], kind="stable")[:n_words]
            words = [(self.vocab[i], float(phi[t, i])) for i in order]
            feats = {}
            if self.facets:
                # how much of the topic's datasets (weighted by how much each is the topic) have it
                mass = float(self.doc_topic[:, t].sum()) or 1e-12
                for d, fac in enumerate(self.facets):
                    wgt = float(self.doc_topic[d, t])
                    for key, vals in (fac or {}).items():
                        for v in set(vals if isinstance(vals, (list, tuple)) else [vals]):
                            if v not in (None, ""):
                                feats.setdefault(key, Counter())[str(v)] += wgt
                feats = {k: [(v, x / mass) for v, x in c.most_common(5)] for k, c in feats.items()}
            out.append(Topic(t, words, float(self.doc_topic[:, t].mean()) if self.corpus.n else 0.0,
                             [int(d) for d in np.flatnonzero(dom == t)], float(coh[t]), feats))
        out.sort(key=lambda x: -x.share)
        return out

    def infer(self, text: str) -> np.ndarray:
        """The topic mixture of a new text under the fitted topics."""
        toks = tokenize(text)
        toks += [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        c = Counter(self.corpus.index[w] for w in toks if w in self.corpus.index)
        if not c:
            return np.full(self.k, 1.0 / self.k)
        ids = [np.array(sorted(c), np.int64)]
        cnt = [np.array([c[i] for i in ids[0]], np.float64)]
        gamma, _ = _e_step(ids, cnt, np.exp(_dirichlet_expectation(self.lam)), self.alpha)
        return gamma[0] / gamma[0].sum()

    def rank(self, query: str, weight: float = 0.5) -> list:
        """Documents by closeness to a niche described in words, best first: [(doc, score)].
        Half keyword overlap (TF-IDF cosine), half topic similarity (1 − Hellinger distance)."""
        m = self.corpus.tfidf()
        # the query's words in this corpus's vocabulary
        qv = np.zeros(len(self.vocab))
        toks = tokenize(query)
        toks += [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        idf = np.log((1 + self.corpus.n) / (1 + self.corpus.df)) + 1.0
        for w, c in Counter(toks).items():
            i = self.corpus.index.get(w)
            if i is not None:
                qv[i] = c * idf[i]
        nq = np.linalg.norm(qv)
        cos = m @ (qv / nq) if nq > 0 else np.zeros(self.corpus.n)
        theta = self.infer(query)
        hell = np.sqrt(0.5 * np.sum((np.sqrt(self.doc_topic) - np.sqrt(theta)) ** 2, axis=1))
        score = weight * cos + (1 - weight) * (1 - hell)
        order = np.argsort(-score, kind="stable")
        return [(int(d), round(float(score[d]), 4)) for d in order]

    def __repr__(self) -> str:
        return (f"TopicModel({self.k} topics over {self.corpus.n} texts, {len(self.vocab)} words, "
                f"perplexity {self.perplexity:.1f} after {self.n_iter} passes)")


def _gammaln(x):
    x = np.asarray(x, np.float64)
    try:
        from scipy.special import gammaln
        return gammaln(x)
    except Exception:                                   # pragma: no cover
        return np.vectorize(math.lgamma)(x)


def _fit(texts, k, seed, corpus, facets, max_iter, restarts):
    """The best of a few seeded fits (lowest perplexity): small corpora have local optima."""
    best = None
    for r in range(max(1, restarts)):
        tm = TopicModel(texts, k, seed=seed + 17 * r, corpus=corpus, facets=facets, max_iter=max_iter)
        if best is None or tm.perplexity < best.perplexity - 1e-9:
            best = tm
    return best


def _redundant(tm: TopicModel) -> float:
    """The largest cosine similarity between two topics' word distributions."""
    phi = tm.topic_word()
    unit = phi / np.linalg.norm(phi, axis=1, keepdims=True)
    sim = unit @ unit.T
    np.fill_diagonal(sim, 0)
    return float(sim.max()) if tm.k > 1 else 0.0


def topic_model(texts: Sequence[str], n_topics: Optional[int] = None, *, seed: int = 0,
                facets: Optional[Sequence[dict]] = None, candidates: Optional[Sequence[int]] = None,
                max_iter: int = 200, restarts: Optional[int] = None) -> TopicModel:
    """LDA topics over `texts`.

    Words met in one text only are left out of the topics when there are five texts or more —
    they cannot be shared, and an author's name would otherwise label a topic. Each fit is the
    best of a few seeded restarts (four for up to 200 texts). Without `n_topics`, candidates
    from 2 to about √(n/2) + 2 (at most 8) are fitted and the largest that still holds together
    is kept: every topic leads at least two texts, and no two topics repeat each other (cosine
    similarity of their words under 0.6). When not even two topics hold together, there is one.
    (On a few dozen texts, coherence and perplexity both favour fewer topics than a reader sees;
    the largest set of distinct, used topics is what splits "spatial glioma" from "single-cell
    glioma" from "MS imaging".)"""
    texts = list(texts)
    n = len(texts)
    corpus = _Corpus(texts, min_df=2 if n >= 5 else 1)
    if len(corpus.vocab) < 4:
        corpus = _Corpus(texts, min_df=1)
    if restarts is None:
        restarts = 4 if n <= 200 else 1
    if n_topics is not None:
        return _fit(texts, n_topics, seed, corpus, facets, max_iter, restarts)
    if n < 4 or len(corpus.vocab) < 4:
        return _fit(texts, 1, seed, corpus, facets, max_iter, 1)
    hi = max(2, min(8, int(round(math.sqrt(n / 2))) + 2, n // 2))
    cands = list(candidates) if candidates else list(range(2, hi + 1))
    best = None
    for k in sorted(cands):
        tm = _fit(texts, k, seed, corpus, facets, max_iter, restarts)
        led = Counter(tm.doc_topic.argmax(axis=1).tolist())
        if len(led) < k or min(led.values()) < 2 or _redundant(tm) > 0.6:
            continue
        best = tm
    return best or _fit(texts, 1, seed, corpus, facets, max_iter, 1)


def describe_leads(leads: Sequence, n_topics: Optional[int] = None, seed: int = 0, k_words: int = 6) -> dict:
    """Topics, keywords and features of datasets named in a conversation (`geminga.datasets_in`
    leads), as plain data: {"topics": [...], "leads": [{"id", "topic", "share", "keywords"}],
    "keywords": [...corpus-wide...]}."""
    leads = list(leads)
    if not leads:
        return {"topics": [], "leads": [], "keywords": [], "n_topics": 0}
    texts = [lead.text() for lead in leads]
    facets = [{"organism": lead.organism, "assay": lead.assay, "tissue": lead.tissue, "disease": lead.disease,
               "platform": lead.platform} for lead in leads]
    tm = topic_model(texts, n_topics, seed=seed, facets=facets)
    # authors' names set a dataset apart, but say nothing of what it is about: not keywords
    names = set()
    for lead in leads:
        for src in (lead.authors, lead.title, lead.context):
            for m in re.finditer(r"\b([A-Z][a-zà-ÿ'-]+)(?:\s+(?:and|&)\s+[A-Z][a-zà-ÿ'-]+)?\s+et\s+al\b", src or ""):
                names.add(m.group(1).lower())
        names.update(w.lower() for w in re.findall(r"[A-Z][a-zà-ÿ'-]{2,}", lead.authors or ""))
    kw = [[(w, sc) for w, sc in row if w not in names][:k_words] for row in keywords(texts, k_words + 4)]
    corpus_kw = Counter()
    for row in kw:
        for w, s in row:
            corpus_kw[w] += s
    topics = tm.topics()
    order = {t.index: i for i, t in enumerate(topics)}       # topics renumbered largest first
    out_leads = []
    for d, lead in enumerate(leads):
        t = int(tm.doc_topic[d].argmax())
        out_leads.append({"id": lead.id, "topic": order[t], "share": round(float(tm.doc_topic[d, t]), 4),
                          "mixture": [round(float(tm.doc_topic[d, x.index]), 4) for x in topics],
                          "keywords": [w for w, _ in kw[d]]})
    tdicts = []
    for i, t in enumerate(topics):
        d = t.to_dict()
        d["index"] = i
        d["docs"] = [leads[j].id for j in t.docs]
        tdicts.append(d)
    return {"topics": tdicts, "leads": out_leads, "keywords": [w for w, _ in corpus_kw.most_common(20)],
            "n_topics": tm.k, "perplexity": round(tm.perplexity, 3), "vocabulary": len(tm.vocab)}
