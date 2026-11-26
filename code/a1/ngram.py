"""Part 3: n-gram classifiers from scratch (standard library only).

Model A  multinomial Naive Bayes with add-k smoothing (unigram, unigram+bigram).
Model B  one bigram language model per label, add-k smoothing + linear interpolation
         with a unigram model; label = argmax  log P(label) + log P(turn | label LM).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .common import LABELS

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


def features(tokens: list[str], order: int) -> list[str]:
    """order 1 -> unigrams; order 2 -> unigrams + bigrams (with turn boundaries)."""
    feats = list(tokens)
    if order >= 2:
        padded = [BOS] + tokens + [EOS]
        feats += [f"{a} {b}" for a, b in zip(padded, padded[1:])]
    return feats


class NaiveBayes:
    def __init__(self, k: float = 1.0, order: int = 1):
        self.k, self.order = k, order

    def fit(self, docs: list[list[str]], labels: list[str]):
        self.classes = [c for c in LABELS if c in set(labels)]
        n = len(labels)
        cc = Counter(labels)
        self.log_prior = {c: math.log(cc[c] / n) for c in self.classes}
        self.counts = {c: Counter() for c in self.classes}
        for toks, y in zip(docs, labels):
            self.counts[y].update(features(toks, self.order))
        self.vocab = set().union(*self.counts.values())
        self.totals = {c: sum(self.counts[c].values()) for c in self.classes}
        return self

    def set_k(self, k: float):
        self.k = k  # counts do not depend on k, so tuning k needs no re-fit
        return self

    def scores(self, toks: list[str]) -> dict[str, float]:
        V = len(self.vocab)
        feats = [f for f in features(toks, self.order) if f in self.vocab]  # unseen features ignored
        out = {}
        for c in self.classes:
            denom = math.log(self.totals[c] + self.k * V)
            cnt = self.counts[c]
            out[c] = self.log_prior[c] + sum(math.log(cnt[f] + self.k) - denom for f in feats)
        return out

    def predict(self, docs):
        return [max(s := self.scores(d), key=s.get) for d in docs]

    def top_features(self, c: str, n: int = 15, min_count: int = 3):
        """Features with the highest log-ratio P(f|c) / P(f|not c) - for the report."""
        V = len(self.vocab)
        others = [o for o in self.classes if o != c]
        rest = Counter()
        for o in others:
            rest.update(self.counts[o])
        rest_tot = sum(self.totals[o] for o in others)
        scored = []
        for f, x in self.counts[c].items():
            if x + rest[f] < min_count:
                continue
            p = (x + self.k) / (self.totals[c] + self.k * V)
            q = (rest[f] + self.k) / (rest_tot + self.k * V)
            scored.append((math.log(p / q), f))
        return [f for _, f in sorted(scored, reverse=True)[:n]]


class BigramLM:
    """P(w | v) = lam * (c(v,w) + k) / (c(v) + k|V|)  +  (1 - lam) * P_uni(w),
    P_uni(w) = (c(w) + k) / (N + k|V|).  |V| = shared vocabulary incl. <unk>, </s>."""

    def __init__(self, vocab: set[str], k: float = 0.1, lam: float = 0.7):
        self.vocab, self.k, self.lam = vocab, k, lam
        self.V = len(vocab)
        self.uni, self.bi, self.ctx = Counter(), Counter(), Counter()

    def fit(self, docs: list[list[str]]):
        for toks in docs:
            seq = [BOS] + [t if t in self.vocab else UNK for t in toks] + [EOS]
            for v, w in zip(seq, seq[1:]):
                self.bi[(v, w)] += 1
                self.ctx[v] += 1
                self.uni[w] += 1
        self.N = sum(self.uni.values())
        return self

    def logprob(self, toks: list[str]) -> tuple[float, int]:
        seq = [BOS] + [t if t in self.vocab else UNK for t in toks] + [EOS]
        lp = 0.0
        kV = self.k * self.V
        for v, w in zip(seq, seq[1:]):
            p_uni = (self.uni[w] + self.k) / (self.N + kV)
            p_bi = (self.bi[(v, w)] + self.k) / (self.ctx[v] + kV)
            lp += math.log(self.lam * p_bi + (1 - self.lam) * p_uni)
        return lp, len(seq) - 1


def build_vocab(docs: list[list[str]], min_count: int = 1) -> set[str]:
    c = Counter(t for d in docs for t in d)
    return {w for w, n in c.items() if n >= min_count} | {UNK, EOS}


class ClassLM:
    def __init__(self, k: float = 0.1, lam: float = 0.7, min_count: int = 1):
        self.k, self.lam, self.min_count = k, lam, min_count

    def fit(self, docs, labels):
        self.classes = [c for c in LABELS if c in set(labels)]
        n = len(labels)
        cc = Counter(labels)
        self.log_prior = {c: math.log(cc[c] / n) for c in self.classes}
        # Words seen once are mapped to <unk> when min_count=2, so <unk> gets real counts.
        self.vocab = build_vocab(docs, self.min_count)
        by = defaultdict(list)
        for d, y in zip(docs, labels):
            by[y].append(d)
        self.lms = {c: BigramLM(self.vocab, self.k, self.lam).fit(by[c]) for c in self.classes}
        return self

    def set_params(self, k=None, lam=None):
        for lm in self.lms.values():
            if k is not None:
                lm.k = k
            if lam is not None:
                lm.lam = lam
        self.k = k if k is not None else self.k
        self.lam = lam if lam is not None else self.lam
        return self

    def predict(self, docs):
        out = []
        for d in docs:
            s = {c: self.log_prior[c] + self.lms[c].logprob(d)[0] for c in self.classes}
            out.append(max(s, key=s.get))
        return out

    def perplexity(self, c: str, docs) -> float:
        lp, n = 0.0, 0
        for d in docs:
            a, b = self.lms[c].logprob(d)
            lp += a
            n += b
        return math.exp(-lp / n) if n else float("nan")
