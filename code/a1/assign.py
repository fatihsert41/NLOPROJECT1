"""Part 2, steps 2-4: decide who labels what, and write one blank sheet per member.

    python -m a1.assign --data ../data --members M1 M2 M3 M4 --out ../annotation

Member ids must match the `collected_by` values in dialogues.csv.

* pilot  : whole dialogue(s) from the start, ~50 turns, labelled by ALL members.
* full   : another set of whole dialogues, ~100 turns, labelled by ALL members
           (not from the pilot) -> Fleiss' kappa.
* double : every other dialogue goes to exactly two members, neither of whom collected
           it.  Pairs are rotated so every member works with every other member, and
           the work is balanced by turn count.

For pilot/full dialogues, ann1/ann2 (the two labels kept in turns.csv) are taken from two
members who did not collect the dialogue, so the "nobody labels their own dialogue" rule
still holds for the double-annotated labels.

Writes  <out>/assignment.csv  and  <out>/<member>/sheet.csv  (label column empty).
Annotators label in dialogue order, see `python -m a1.annotate`.
"""
from __future__ import annotations

import argparse
import itertools
from collections import Counter, defaultdict
from pathlib import Path

from .common import DEFAULT_SEED, read_csv, set_seed, write_csv

SHEET_COLUMNS = ["task", "dialogue_id", "turn_id", "speaker", "role", "text", "label", "note"]


def pick_block(dids, sizes, target, rng, exclude=()):
    """Pick whole dialogues (random order) until about `target` turns are collected.

    The shared sets should be close to the required size; we choose the
    combination of dialogues whose first k turns reach the target, cutting the
    last dialogue so the set is exactly `target` turns (the cut part continues
    as a normal double-annotated dialogue)."""
    pool = [d for d in dids if d not in exclude]
    rng.shuffle(pool)
    chosen, total = [], 0
    for d in pool:
        if total >= target:
            break
        take = min(sizes[d], target - total)
        chosen.append((d, take))
        total += take
    return chosen


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--out", default="../annotation")
    ap.add_argument("--pilot", type=int, default=50)
    ap.add_argument("--full", type=int, default=100)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    members = args.members
    if len(members) not in (3, 4):
        raise SystemExit("A group has 3 or 4 members.")
    rng = set_seed(args.seed)
    dialogues = {d["dialogue_id"]: d for d in read_csv(Path(args.data) / "dialogues.csv")}
    turns = read_csv(Path(args.data) / "turns.csv")
    per = defaultdict(list)
    for t in turns:
        per[t["dialogue_id"]].append(t)
    for v in per.values():
        v.sort(key=lambda t: int(t["turn_id"]))
    sizes = {d: len(v) for d, v in per.items()}
    collector = {d: dialogues[d]["collected_by"] for d in per}
    unknown = set(collector.values()) - set(members)
    if unknown:
        raise SystemExit(f"collected_by values not in --members: {unknown}")

    dids = sorted(per)
    pilot = pick_block(dids, sizes, args.pilot, rng)
    full = pick_block(dids, sizes, args.full, rng, exclude={d for d, _ in pilot})

    # turn -> task
    task = {}
    for d, k in pilot:
        for t in per[d][:k]:
            task[(d, t["turn_id"])] = "pilot"
    for d, k in full:
        for t in per[d][:k]:
            task[(d, t["turn_id"])] = "full"

    # Pair assignment, per dialogue, balancing load and pair usage.
    load = Counter()
    pair_use = Counter()
    pairs = {}
    order = sorted(dids, key=lambda d: -sizes[d])
    for d in order:
        cands = [p for p in itertools.combinations(members, 2) if collector[d] not in p]
        rng.shuffle(cands)
        # Prefer pairs that have not worked together yet, then the least-loaded pair
        # (the busier member of the pair counts most).
        best = min(cands, key=lambda p: (pair_use[p] > 0, max(load[p[0]], load[p[1]]),
                                          load[p[0]] + load[p[1]], pair_use[p]))
        a, b = best
        if rng.random() < 0.5:
            a, b = b, a
        pairs[d] = (a, b)
        pair_use[best] += 1
        n_double = sum(1 for t in per[d] if (d, t["turn_id"]) not in task)
        load[a] += n_double
        load[b] += n_double

    assign_rows, sheets = [], defaultdict(list)
    for d in dids:
        a, b = pairs[d]
        for t in per[d]:
            tk = task.get((d, t["turn_id"]), "double")
            assign_rows.append({"dialogue_id": d, "turn_id": t["turn_id"], "task": tk,
                                "collected_by": collector[d], "ann1_id": a, "ann2_id": b})
            who = members if tk in ("pilot", "full") else [a, b]
            for m in who:
                sheets[m].append({**t, "task": tk, "label": "", "note": ""})

    out = Path(args.out)
    write_csv(out / "assignment.csv", assign_rows,
              ["dialogue_id", "turn_id", "task", "collected_by", "ann1_id", "ann2_id"])
    task_order = {"pilot": 0, "full": 1, "double": 2}
    for m in members:
        rows = sorted(sheets[m], key=lambda r: (task_order[r["task"]], r["dialogue_id"], int(r["turn_id"])))
        write_csv(out / m / "sheet.csv", rows, SHEET_COLUMNS)

    print(f"pilot : {sum(k for _, k in pilot)} turns from {[d for d, _ in pilot]}")
    print(f"full  : {sum(k for _, k in full)} turns from {[d for d, _ in full]}")
    print("pairs :", dict(pair_use))
    print("double-annotation load per member:", dict(load))
    missing = [p for p in itertools.combinations(members, 2) if not pair_use[p]]
    if missing:
        print("WARNING: these pairs never work together:", missing)
    for m in members:
        print(f"  {m}: {len(sheets[m])} turns -> {out / m / 'sheet.csv'}")


if __name__ == "__main__":
    main()
