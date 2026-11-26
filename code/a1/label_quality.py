"""Part 5 label-quality experiment.

    python -m a1.label_quality --data ../data --out ../results --work D:/ceng442/ft_work \
        [--pretrained D:/ceng442/vectors/cc.tr.300.bin]

The best n-gram model and the best fastText model (by dev macro-F1, from evaluate.py) are
trained three times on the training turns: with ann1_label, with ann2_label, with gold.
Hyper-parameters stay the ones tuned on gold, so only the training labels change.
All six runs are tested on the gold test labels.  Then the test set is split into turns
where the annotators agreed and turns that needed adjudication, and the best model's
accuracy is reported on each part.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import md_table, write_json, write_text
from .dataset import load, load_predictions
from .metrics import classification_report
from .ngram import ClassLM, NaiveBayes

SOURCES = [("ann1_label", "annotator 1 only"), ("ann2_label", "annotator 2 only"), ("gold", "gold")]


def train_predict(name, params, tr, labels, dv, te, args):
    if name.startswith("A_"):
        return NaiveBayes(k=params["k"], order=params["order"]).fit(tr.docs, labels).predict(te.docs)
    if name == "B_classlm":
        return ClassLM(k=params["k"], lam=params["lambda"], min_count=params["min_count"]).fit(
            tr.docs, labels).predict(te.docs)
    if name.startswith("C_"):
        from .run_fasttext import Vectors
        from .softmax import SoftmaxRegression
        if name == "C_pretrained":
            if not args.pretrained:
                raise SystemExit("best fastText model is C_pretrained: pass --pretrained")
            needed = {w for s in (tr, te) for d in s.docs for w in d}
            vec = Vectors(args.pretrained, needed)
        else:
            vec = Vectors(str(Path(args.work) / ("own_sub.bin" if name == "C_own" else "own_nosub.bin")))
        clf = SoftmaxRegression(lr=0.5, l2=params["l2"], epochs=params["epochs"]).fit(vec.turn_matrix(tr.docs), labels)
        return clf.predict(vec.turn_matrix(te.docs))
    if name.startswith("D_"):
        from .run_fasttext import model_d
        pred, _ = model_d(Path(args.work), params["wordNgrams"], tr, dv, te, labels_tr=labels,
                          fixed={"lr": params["lr"], "epoch": params["epoch"]})
        return pred
    raise ValueError(name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--work", default="../ft_work")
    ap.add_argument("--pretrained")
    ap.add_argument("--skip-fasttext", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    with open(Path(args.out) / "evaluation.json", encoding="utf-8") as f:
        ev = json.load(f)
    preds = load_predictions(args.out)
    ds = load(args.data)
    tr, dv, te = ds["train"], ds["dev"], ds["test"]
    gold = te.labels()
    for col, _ in SOURCES:
        bad = [r for r in tr.rows if r[col] not in ("positive", "negative", "neutral")]
        if bad:
            raise SystemExit(f"{len(bad)} training turns have no {col}")

    models = [ev["best_ngram"]] + ([] if args.skip_fasttext or not ev["best_fasttext"] else [ev["best_fasttext"]])
    rows, res = [], {}
    for name in models:
        params = preds[name]["params"]
        for col, desc in SOURCES:
            labels = [r[col] for r in tr.rows]
            pred = train_predict(name, params, tr, labels, dv, te, args)
            rep = classification_report(gold, pred)
            res[f"{name}/{col}"] = rep
            rows.append([name, desc, rep["accuracy"], rep["macro_f1"]])
    agree_tr = sum(r["ann1_label"] == r["ann2_label"] for r in tr.rows) / len(tr.rows)

    best = ev["best"]
    p = preds[best]["pred"]
    parts = {"agreement": [], "adjudication": []}
    for row, g, q in zip(te.rows, gold, p):
        if row.get("gold_source") in parts:
            parts[row["gold_source"]].append((g, q))
    part_rows = []
    for k, v in parts.items():
        if v:
            r = classification_report([a for a, _ in v], [b for _, b in v])
            part_rows.append([k, len(v), r["accuracy"], r["macro_f1"]])
            res[f"{best}/test_{k}"] = r
        else:
            part_rows.append([k, 0, "-", "-"])

    md = ["# Label-quality experiment (Part 5)\n",
          f"Training turns: {len(tr.rows)}; the two annotators agree on {agree_tr:.1%} of them, "
          f"so single-annotator training labels differ from gold on the rest.\n",
          "Hyper-parameters are fixed to those tuned with gold labels; only the training labels change. "
          "All runs are scored on the gold test labels.\n",
          md_table(["model", "training labels", "test accuracy", "test macro-F1"], rows),
          f"\n## {best} on test turns with / without annotator agreement\n",
          md_table(["test subset (gold_source)", "turns", "accuracy", "macro-F1"], part_rows)]
    write_text(Path(args.out) / "label_quality.md", "\n".join(md))
    write_json(Path(args.out) / "label_quality.json", res)
    print("\n".join(md))


if __name__ == "__main__":
    main()
