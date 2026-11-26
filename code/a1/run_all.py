"""Reproduce every number in the report with one command (after the split is fixed).

    python -m a1.run_all --data ../data --ann ../annotation --out ../results \
        --pool D:/ceng442/pool_clean.txt --work D:/ceng442/ft_work \
        --pretrained D:/ceng442/vectors/cc.tr.300.bin

Runs: validate -> agreement -> run_ngram -> run_fasttext -> evaluate -> label_quality ->
error_analysis.  (assign, merge_labels and split are one-time steps; see README.)
"""
from __future__ import annotations

import argparse

from . import agreement, error_analysis, evaluate, label_quality, run_fasttext, run_ngram, validate


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--ann", default="../annotation")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--pool")
    ap.add_argument("--work", default="../ft_work")
    ap.add_argument("--pretrained")
    ap.add_argument("--threads", default="1")
    a = ap.parse_args(argv)

    common = ["--data", a.data, "--out", a.out]
    print("=== Part 1: corpus checks ===")
    validate.main(common)
    print("\n=== Part 2: agreement ===")
    agreement.main(common + ["--ann", a.ann])
    print("\n=== Part 3: n-gram models ===")
    run_ngram.main(common)
    print("\n=== Part 4: fastText ===")
    ft = common + ["--work", a.work, "--threads", a.threads]
    if a.pool:
        ft += ["--pool", a.pool]
    if a.pretrained:
        ft += ["--pretrained", a.pretrained]
    run_fasttext.main(ft)
    print("\n=== Part 5: evaluation ===")
    evaluate.main(common)
    lq = common + ["--work", a.work] + (["--pretrained", a.pretrained] if a.pretrained else [])
    label_quality.main(lq)
    error_analysis.main(common)
    print(f"\nAll results are in {a.out}/ (*.md for the report, *.json for exact values).")


if __name__ == "__main__":
    main()
