"""Part 5 error analysis: export the best model's wrong test turns for HUMAN categorisation.

    python -m a1.error_analysis --data ../data --out ../results [--n 20]

Writes results/errors_to_categorise.csv with 20 wrong turns (fixed seed), each with the
previous turn as context, both annotators' labels and the gold source.  Members fill the
`category` column by hand (negation, sarcasm, teasing, short reply depending on the
previous turn, rare words, debatable gold label, ...).  Running the script again after
that writes results/error_analysis.md with counts and one example per category.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .common import load_turns, md_table, read_csv, write_csv, write_text
from .dataset import load, load_predictions

COLS = ["dialogue_id", "turn_id", "type", "previous_turn", "text", "gold", "pred",
        "ann1_label", "ann2_label", "gold_source", "category", "comment"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=442)
    args = ap.parse_args(argv)
    out = Path(args.out)
    path = out / "errors_to_categorise.csv"

    if path.exists() and any(r["category"].strip() for r in read_csv(path)):
        rows = read_csv(path)
        cats = Counter(r["category"].strip() for r in rows if r["category"].strip())
        ex = {}
        for r in rows:
            c = r["category"].strip()
            if c and c not in ex:
                ex[c] = r
        md = ["# Error analysis (Part 5)\n",
              f"{len(rows)} wrong test turns of the best model, categorised by hand.\n",
              md_table(["category", "count", "example (previous turn → turn)", "gold", "pred"],
                       [[c, n, f"{ex[c]['previous_turn'][:60]} → **{ex[c]['text'][:100]}**",
                         ex[c]["gold"], ex[c]["pred"]] for c, n in cats.most_common()])]
        write_text(out / "error_analysis.md", "\n".join(md))
        print("\n".join(md))
        return

    with open(out / "evaluation.json", encoding="utf-8") as f:
        best = json.load(f)["best"]
    pred = load_predictions(args.out)[best]["pred"]
    te = load(args.data)["test"]
    prev = {}
    for t in load_turns(args.data):
        prev[(t["dialogue_id"], t["turn_id"] + 1)] = f"{t['speaker']}: {t['text']}"
    wrong = [dict(r, pred=p) for r, p in zip(te.rows, pred) if p != r["gold"]]
    random.Random(args.seed).shuffle(wrong)
    picked = sorted(wrong[: args.n], key=lambda r: (r["dialogue_id"], r["turn_id"]))
    for r in picked:
        r["previous_turn"] = prev.get((r["dialogue_id"], r["turn_id"]), "")
        r["category"] = r["comment"] = ""
    write_csv(path, picked, COLS)
    print(f"{len(wrong)} wrong test turns for {best}; {len(picked)} written to {path}.\n"
          "Fill the `category` column by hand and run this command again.")


if __name__ == "__main__":
    main()
