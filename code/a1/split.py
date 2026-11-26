"""Fix ONE train/dev/test split by dialogue (Part 3), ~70/10/20 of the turns.

    python -m a1.split --data ../data [--seed 442]

All turns of a dialogue go to the same part, and every dialogue type appears in both
train and test.  Each type is also kept close to 70/10/20 where the number of dialogues allows.  Among many seeded random tries the one closest to 70/10/20 overall that
satisfies the type constraint is kept, so the result is deterministic for a given seed.
The split column is written into data/turns.csv and must not be changed afterwards.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .common import DEFAULT_SEED, FULL_TURN_COLUMNS, load_dialogues, md_table, read_csv, set_seed, write_csv, write_text

TARGET = {"train": 0.7, "dev": 0.1, "test": 0.2}


def one_try(by_type, sizes, rng):
    """Random dialogue-level assignment; each type gets >=1 test and >=1 train dialogue
    (when it has at least two), the rest are drawn with probabilities 0.7/0.1/0.2."""
    assign = {}
    for ty, dids in by_type.items():
        dids = dids[:]
        rng.shuffle(dids)
        for i, d in enumerate(dids):
            if i == 0:
                assign[d] = "test" if len(dids) > 1 else "train"
            elif i == 1:
                assign[d] = "train"
            else:
                assign[d] = rng.choices(list(TARGET), weights=list(TARGET.values()))[0]
    return assign


def score(assign, sizes, dtype=None):
    """Overall distance from 70/10/20 (+ a small per-type term so no type is lopsided)."""
    tot = sum(sizes.values())
    c = Counter()
    per = defaultdict(Counter)
    for d, p in assign.items():
        c[p] += sizes[d]
        if dtype:
            per[dtype[d]][p] += sizes[d]
    s = sum(abs(c[p] / tot - TARGET[p]) for p in TARGET)
    for ty, pc in per.items():
        n = sum(pc.values())
        s += 0.1 * sum(abs(pc[p] / n - TARGET[p]) for p in TARGET) / len(per)
    return s, c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--tries", type=int, default=20000)
    ap.add_argument("--force", action="store_true", help="overwrite an existing split")
    args = ap.parse_args(argv)

    data = Path(args.data)
    turns = read_csv(data / "turns.csv")
    if any(t.get("split") for t in turns) and not args.force:
        raise SystemExit("turns.csv already has a split. It must stay fixed; use --force only if you mean it.")
    dlg = load_dialogues(data)
    sizes = Counter(t["dialogue_id"] for t in turns)
    by_type = defaultdict(list)
    for d in sorted(sizes):
        by_type[dlg[d]["type"]].append(d)

    dtype = {d: dlg[d]["type"] for d in sizes}
    rng = set_seed(args.seed)
    best, best_s = None, 9.0
    for _ in range(args.tries):
        a = one_try(by_type, sizes, rng)
        s, c = score(a, sizes, dtype)
        if c["dev"] and s < best_s:
            best, best_s = a, s
    for t in turns:
        t["split"] = best[t["dialogue_id"]]
    write_csv(data / "turns.csv", turns, FULL_TURN_COLUMNS)

    _, c = score(best, sizes)
    tot = sum(sizes.values())
    rows = []
    for ty in sorted(by_type):
        per = Counter()
        for d in by_type[ty]:
            per[best[d]] += sizes[d]
        rows.append([ty] + [per[p] for p in TARGET])
    md = (f"Seed {args.seed}. Turns: " + ", ".join(f"{p} {c[p]} ({c[p] / tot:.1%})" for p in TARGET)
          + "\n\n" + md_table(["type", "train", "dev", "test"], rows)
          + "\n" + md_table(["split", "dialogues"],
                            [[p, ", ".join(sorted(d for d, q in best.items() if q == p))] for p in TARGET]))
    write_text(Path(args.out) / "split.md", "# Train / dev / test split\n\n" + md)
    print(md)


if __name__ == "__main__":
    main()
