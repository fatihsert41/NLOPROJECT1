"""Evaluation metrics and agreement statistics, implemented from scratch."""
from __future__ import annotations

from collections import Counter

from .common import LABELS


def confusion(gold: list[str], pred: list[str], labels=LABELS) -> list[list[int]]:
    """rows = gold (or annotator 1), columns = predicted (or annotator 2)."""
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred):
        m[idx[g]][idx[p]] += 1
    return m


def classification_report(gold: list[str], pred: list[str], labels=LABELS) -> dict:
    assert len(gold) == len(pred) and gold, "empty or mismatched input"
    m = confusion(gold, pred, labels)
    per = {}
    for i, l in enumerate(labels):
        tp = m[i][i]
        fp = sum(m[r][i] for r in range(len(labels))) - tp
        fn = sum(m[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        per[l] = {"precision": p, "recall": r, "f1": f, "support": sum(m[i])}
    acc = sum(m[i][i] for i in range(len(labels))) / len(gold)
    macro = sum(per[l]["f1"] for l in labels) / len(labels)
    return {"accuracy": acc, "macro_f1": macro, "per_class": per, "confusion": m,
            "n": len(gold)}


def cohen_kappa(a: list[str], b: list[str], labels=LABELS) -> dict:
    """kappa = (p_o - p_e) / (1 - p_e), p_e from each annotator's own distribution."""
    n = len(a)
    assert n == len(b) and n > 0
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {"kappa": kappa, "p_o": po, "p_e": pe, "n": n}


def fleiss_kappa(items: list[list[str]], labels=LABELS) -> dict:
    """items: one list of labels per item, every item rated by the same number of raters."""
    N = len(items)
    assert N > 0
    n = len(items[0])
    assert n >= 2 and all(len(x) == n for x in items), "every item needs the same number of raters"
    counts = [[row.count(l) for l in labels] for row in items]
    p_j = [sum(c[j] for c in counts) / (N * n) for j in range(len(labels))]
    P_i = [(sum(x * x for x in c) - n) / (n * (n - 1)) for c in counts]
    P_bar = sum(P_i) / N
    P_e = sum(p * p for p in p_j)
    kappa = (P_bar - P_e) / (1 - P_e) if P_e < 1 else 1.0
    return {"kappa": kappa, "P_bar": P_bar, "P_e": P_e, "N": N, "raters": n,
            "category_proportions": dict(zip(labels, p_j))}


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) bands."""
    if k < 0:
        return "poor"
    for lim, name in [(0.2, "slight"), (0.4, "fair"), (0.6, "moderate"),
                      (0.8, "substantial"), (1.01, "almost perfect")]:
        if k <= lim:
            return name
    return "almost perfect"
