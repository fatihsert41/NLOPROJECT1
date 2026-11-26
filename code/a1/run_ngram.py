"""Part 3 experiments: tune on dev, evaluate on test, perplexity table, OOV analysis.

    python -m a1.run_ngram --data ../data --out ../results

Writes results/ngram.md, results/ngram.json, results/predictions/{A_unigram,A_unibigram,B_classlm}.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from .common import LABELS, md_table, write_json, write_text
from .dataset import load, save_predictions
from .metrics import classification_report
from .ngram import ClassLM, NaiveBayes

K_GRID = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
LAM_GRID = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
MINC_GRID = [1, 2]


def tune_nb(order, tr, dv):
    nb = NaiveBayes(order=order).fit(tr.docs, tr.labels())
    grid = []
    for k in K_GRID:
        r = classification_report(dv.labels(), nb.set_k(k).predict(dv.docs))
        grid.append((k, r["accuracy"], r["macro_f1"]))
    best_k = max(grid, key=lambda g: (g[2], g[1], -g[0]))[0]  # macro-F1, then accuracy, then smaller k
    return nb.set_k(best_k), best_k, grid


def tune_lm(tr, dv):
    grid = []
    best = None
    for mc in MINC_GRID:
        m = ClassLM(min_count=mc).fit(tr.docs, tr.labels())
        for k in K_GRID:
            for lam in LAM_GRID:
                r = classification_report(dv.labels(), m.set_params(k=k, lam=lam).predict(dv.docs))
                grid.append((mc, k, lam, r["accuracy"], r["macro_f1"]))
                key = (r["macro_f1"], r["accuracy"])
                if best is None or key > best[0]:
                    best = (key, mc, k, lam)
    _, mc, k, lam = best
    return ClassLM(k=k, lam=lam, min_count=mc).fit(tr.docs, tr.labels()), (mc, k, lam), grid


def oov_analysis(tr, te):
    special = lambda w: w.startswith("<") or w.startswith("'") or not any(ch.isalpha() for ch in w)
    train_vocab = Counter(t for d in tr.docs for t in d)
    test_tokens = [t for d in te.docs for t in d]
    oov_tokens = [t for t in test_tokens if t not in train_vocab]
    test_types = set(test_tokens)
    oov_types = {t for t in test_types if t not in train_vocab}
    # Candidate inflection pairs: unseen test word whose longest prefix (>=4 letters,
    # >= 60 % of the word) is shared with a seen training word.
    words = [w for w in train_vocab if not special(w)]
    by_prefix = {}
    for w in words:
        for L in range(4, len(w) + 1):
            by_prefix.setdefault(w[:L], []).append(w)
    cands = []
    for w in sorted(oov_types):
        if special(w) or len(w) < 5:
            continue
        for L in range(len(w) - 1, 3, -1):
            if w[:L] in by_prefix and L / len(w) >= 0.6:
                seen = sorted(by_prefix[w[:L]], key=lambda x: (-train_vocab[x], x))[:3]
                cands.append((L, w, w[:L], seen))
                break
    cands.sort(key=lambda c: (-c[0], c[1]))
    return {
        "test_tokens": len(test_tokens), "oov_tokens": len(oov_tokens),
        "oov_token_rate": len(oov_tokens) / max(1, len(test_tokens)),
        "test_types": len(test_types), "oov_types": len(oov_types),
        "oov_type_rate": len(oov_types) / max(1, len(test_types)),
        "train_vocab": len(train_vocab),
        "inflection_candidates": [{"test_word": w, "shared_stem": s, "seen_in_train": seen}
                                  for _, w, s, seen in cands[:40]],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    args = ap.parse_args(argv)
    ds = load(args.data)
    tr, dv, te = ds["train"], ds["dev"], ds["test"]
    res, md = {}, ["# n-gram models (Part 3)\n",
                   f"Turns: train {len(tr.rows)}, dev {len(dv.rows)}, test {len(te.rows)}.\n"]

    for order, name in ((1, "A_unigram"), (2, "A_unibigram")):
        nb, k, grid = tune_nb(order, tr, dv)
        pred = nb.predict(te.docs)
        rep = classification_report(te.labels(), pred)
        dev_f1 = max(g[2] for g in grid if g[0] == k)
        save_predictions(args.out, name, te, pred, {"params": {"k": k, "order": order}, "dev_macro_f1": dev_f1})
        res[name] = {"k": k, "dev_grid": grid, "test": rep,
                     "top_features": {c: nb.top_features(c) for c in nb.classes}}
        md += [f"## Model A, {'unigram' if order == 1 else 'unigram + bigram'} Naive Bayes\n",
               f"Chosen k = {k} (dev macro-F1). Test accuracy {rep['accuracy']:.4f}, macro-F1 {rep['macro_f1']:.4f}.\n",
               md_table(["k", "dev acc", "dev macro-F1"], [list(g) for g in grid]),
               "\nMost indicative features per class:\n",
               md_table(["class", "features"], [[c, ", ".join(f)] for c, f in res[name]["top_features"].items()])]

    lm, (mc, k, lam), grid = tune_lm(tr, dv)
    pred = lm.predict(te.docs)
    rep = classification_report(te.labels(), pred)
    dev_f1 = max(g[4] for g in grid if g[:3] == (mc, k, lam))
    save_predictions(args.out, "B_classlm", te, pred, {"params": {"k": k, "lambda": lam, "min_count": mc},
                                                       "dev_macro_f1": dev_f1})
    # Perplexity: rows = label model, columns = dev turns of each gold label.
    ppl = {c: {g: lm.perplexity(c, [d for d, y in zip(dv.docs, dv.labels()) if y == g])
               for g in LABELS} for c in lm.classes}
    top = sorted(grid, key=lambda g: (-g[4], -g[3]))[:15]
    res["B_classlm"] = {"k": k, "lambda": lam, "min_count": mc, "test": rep, "perplexity": ppl,
                        "dev_grid": grid}
    md += ["## Model B, class-conditional bigram LMs\n",
           f"Chosen k = {k}, interpolation weight λ (bigram) = {lam}, vocabulary min count = {mc} "
           f"(rarer words -> <unk>). Test accuracy {rep['accuracy']:.4f}, macro-F1 {rep['macro_f1']:.4f}.\n",
           "Top 15 dev settings:\n", md_table(["min count", "k", "λ", "dev acc", "dev macro-F1"], [list(g) for g in top]),
           "\n### Perplexity on dev turns (rows = label LM, columns = gold label of the dev turns)\n",
           md_table(["LM \\ dev label"] + LABELS, [[c] + [ppl[c][g] for g in LABELS] for c in lm.classes]),
           "\nA diagonal value lower than the others in its column means that label's LM fits turns "
           "of its own label best.\n"]

    oov = oov_analysis(tr, te)
    res["oov"] = oov
    md += ["## Out-of-vocabulary rate of the test set\n",
           f"Training vocabulary: {oov['train_vocab']} types. Test: {oov['test_tokens']} tokens, "
           f"{oov['test_types']} types.\n\n"
           f"**OOV token rate = {oov['oov_token_rate']:.2%}** ({oov['oov_tokens']} tokens); "
           f"OOV type rate = {oov['oov_type_rate']:.2%} ({oov['oov_types']} types).\n",
           "Candidates for 'unseen only because of a different inflection' (pick and verify 5 by hand):\n",
           md_table(["test word", "shared stem", "seen in train"],
                    [[c["test_word"], c["shared_stem"], ", ".join(c["seen_in_train"])]
                     for c in oov["inflection_candidates"][:25]])]

    write_json(Path(args.out) / "ngram.json", res)
    write_text(Path(args.out) / "ngram.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
