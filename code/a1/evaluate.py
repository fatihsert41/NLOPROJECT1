"""Part 5: compare every model on the same gold test set.

    python -m a1.evaluate --data ../data --out ../results

Reads results/predictions/*.json (written by run_ngram / run_fasttext), adds the
majority-class baseline, and writes results/evaluation.md, evaluation.json and
results/figures/models.png.  The "best model" is the one with the highest DEV macro-F1
(choosing on test would leak); it is used for the per-type table and Part 5 experiments.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .common import LABELS, md_table, write_json, write_text
from .dataset import load, load_predictions, save_predictions
from .metrics import classification_report

ORDER = ["majority_baseline", "A_unigram", "A_unibigram", "B_classlm", "C_own", "C_pretrained",
         "D_unigram", "D_bigram", "C_own_nosubword"]
NGRAM = ["A_unigram", "A_unibigram", "B_classlm"]
FASTTEXT = ["C_own", "C_pretrained", "D_unigram", "D_bigram"]


def best_of(preds, names):
    cands = [(preds[n].get("dev_macro_f1", -1), n) for n in names if n in preds]
    return max(cands)[1] if cands else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    args = ap.parse_args(argv)
    ds = load(args.data)
    tr, te = ds["train"], ds["test"]
    gold = te.labels()
    major = Counter(tr.labels()).most_common(1)[0][0]
    save_predictions(args.out, "majority_baseline", te, [major] * len(gold), {"params": {"class": major}})
    preds = load_predictions(args.out)
    for n, p in preds.items():
        if p["ids"] != te.ids:
            raise SystemExit(f"{n}: predictions are for a different test set - re-run that model.")

    reports = {n: classification_report(gold, p["pred"]) for n, p in preds.items()}
    names = [n for n in ORDER if n in reports] + sorted(set(reports) - set(ORDER))
    rows = []
    for n in names:
        r = reports[n]
        rows.append([n, preds[n].get("dev_macro_f1", "-"), r["accuracy"], r["macro_f1"]]
                    + [r["per_class"][l][m] for l in LABELS for m in ("precision", "recall", "f1")])
    header = ["model", "dev macro-F1", "test acc", "test macro-F1"] + \
             [f"{l[:3]} {m}" for l in LABELS for m in ("P", "R", "F1")]

    best = best_of(preds, NGRAM + FASTTEXT)
    best_ng, best_ft = best_of(preds, NGRAM), best_of(preds, FASTTEXT)
    by_type = defaultdict(lambda: ([], []))
    for row, p in zip(te.rows, preds[best]["pred"]):
        g, q = by_type[row["type"]]
        g.append(row["gold"])
        q.append(p)
    type_rows = [[t, len(g), classification_report(g, q)["accuracy"], classification_report(g, q)["macro_f1"]]
                 for t, (g, q) in sorted(by_type.items())]
    cm = reports[best]["confusion"]

    md = ["# Evaluation on the gold test set (Part 5)\n",
          f"Test turns: {len(gold)}; label distribution: "
          + ", ".join(f"{l} {c}" for l, c in Counter(gold).most_common())
          + f". Majority class in train: **{major}**.\n",
          "## Results table\n", md_table(header, rows),
          "\nMain table for the report (one row per variant):\n",
          md_table(["model", "test accuracy", "test macro-F1"],
                   [[n, reports[n]["accuracy"], reports[n]["macro_f1"]] for n in names]),
          f"\n**Best model (by dev macro-F1): {best}**. Best n-gram: {best_ng}. Best fastText: {best_ft}.\n",
          f"\n## Per-type macro-F1 of {best}\n",
          md_table(["dialogue type", "test turns", "accuracy", "macro-F1"], type_rows),
          f"\n## Confusion matrix of {best} (rows = gold, columns = predicted)\n",
          md_table(["gold \\ pred"] + LABELS, [[LABELS[i]] + cm[i] for i in range(3)])]
    write_text(Path(args.out) / "evaluation.md", "\n".join(md))
    write_json(Path(args.out) / "evaluation.json",
               {"reports": reports, "best": best, "best_ngram": best_ng, "best_fasttext": best_ft,
                "per_type": type_rows})
    print("\n".join(md))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        x = range(len(names))
        ax.bar([i - 0.2 for i in x], [reports[n]["accuracy"] for n in names], 0.4, label="accuracy", color="#4C72B0")
        ax.bar([i + 0.2 for i in x], [reports[n]["macro_f1"] for n in names], 0.4, label="macro-F1", color="#DD8452")
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("test score")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        (Path(args.out) / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(args.out) / "figures" / "models.png", dpi=150)
    except ImportError:
        print("matplotlib not installed; figure skipped")


if __name__ == "__main__":
    main()
