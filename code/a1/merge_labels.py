"""Part 2, step 5: collect the members' sheets into turns.csv and handle adjudication.

    python -m a1.merge_labels --data ../data --ann ../annotation

1. Reads <ann>/assignment.csv and every <ann>/<member>/sheet.csv.
2. Adds ann1_id, ann1_label, ann2_id, ann2_label to data/turns.csv.
3. Where the two labels agree: gold = that label, gold_source = agreement.
4. Where they disagree: the turn is listed in <ann>/to_adjudicate.csv with its context
   and a suggested third member.  The two annotators and the third member discuss and
   write the agreed label into the `gold` column of that file (save it as
   <ann>/adjudication.csv).  Running this script again then fills gold with
   gold_source = adjudication.
5. Writes <ann>/pilot_labels.csv and <ann>/full_labels.csv (all members' labels side by
   side) for the pilot analysis and Fleiss' kappa.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from .common import (FULL_TURN_COLUMNS, LABEL_SET, read_csv, write_csv)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--ann", default="../annotation")
    args = ap.parse_args(argv)
    ann = Path(args.ann)
    data = Path(args.data)

    assignment = {(r["dialogue_id"], int(r["turn_id"])): r for r in read_csv(ann / "assignment.csv")}
    members = sorted(p.name for p in ann.iterdir() if (p / "sheet.csv").exists())
    labels = defaultdict(dict)  # member -> key -> label
    for m in members:
        for r in read_csv(ann / m / "sheet.csv"):
            lab = r["label"].strip().lower()
            if lab:
                if lab not in LABEL_SET:
                    raise SystemExit(f"{m}: invalid label {lab!r} at {r['dialogue_id']}#{r['turn_id']}")
                labels[m][(r["dialogue_id"], int(r["turn_id"]))] = lab

    adjud = {}
    adj_path = ann / "adjudication.csv"
    if adj_path.exists():
        for r in read_csv(adj_path):
            g = r.get("gold", "").strip().lower()
            if g:
                if g not in LABEL_SET:
                    raise SystemExit(f"adjudication: invalid gold {g!r}")
                adjud[(r["dialogue_id"], int(r["turn_id"]))] = g

    turns = read_csv(data / "turns.csv")
    prev_text = {}
    todo, missing = [], 0
    for t in turns:
        key = (t["dialogue_id"], int(t["turn_id"]))
        a = assignment.get(key)
        if a is None:
            raise SystemExit(f"{key} is not in assignment.csv - re-run a1.assign after adding dialogues.")
        l1 = labels[a["ann1_id"]].get(key, "")
        l2 = labels[a["ann2_id"]].get(key, "")
        t.update(ann1_id=a["ann1_id"], ann1_label=l1, ann2_id=a["ann2_id"], ann2_label=l2)
        if not l1 or not l2:
            missing += 1
            t["gold"], t["gold_source"] = "", ""
        elif l1 == l2:
            t["gold"], t["gold_source"] = l1, "agreement"
        elif key in adjud:
            t["gold"], t["gold_source"] = adjud[key], "adjudication"
        else:
            t["gold"], t["gold_source"] = "", ""
            third = [m for m in members if m not in (a["ann1_id"], a["ann2_id"])]
            third_nc = [m for m in third if m != a["collected_by"]] or third
            todo.append({"dialogue_id": key[0], "turn_id": key[1],
                         "previous_turn": prev_text.get(key[0], ""), "speaker": t["speaker"],
                         "text": t["text"], "ann1_id": a["ann1_id"], "ann1_label": l1,
                         "ann2_id": a["ann2_id"], "ann2_label": l2,
                         "third_member": third_nc[0] if third_nc else "", "gold": ""})
        prev_text[key[0]] = f"{t['speaker']}: {t['text']}"

    write_csv(data / "turns.csv", turns, FULL_TURN_COLUMNS)
    write_csv(ann / "to_adjudicate.csv", todo,
              ["dialogue_id", "turn_id", "previous_turn", "speaker", "text", "ann1_id", "ann1_label",
               "ann2_id", "ann2_label", "third_member", "gold"])

    for task in ("pilot", "full"):
        keys = [k for k, a in assignment.items() if a["task"] == task]
        text = {(t["dialogue_id"], int(t["turn_id"])): t["text"] for t in turns}
        rows = [{"dialogue_id": k[0], "turn_id": k[1], "text": text.get(k, ""),
                 **{m: labels[m].get(k, "") for m in members}} for k in sorted(keys)]
        write_csv(ann / f"{task}_labels.csv", rows, ["dialogue_id", "turn_id", "text"] + members)

    n_gold = sum(1 for t in turns if t["gold"])
    print(f"{len(turns)} turns: {n_gold} with gold, {len(todo)} waiting for adjudication, "
          f"{missing} missing a label.")
    if todo:
        print(f"Fill the gold column of {ann / 'to_adjudicate.csv'} together, save it as "
              f"{adj_path}, and run this again.")


if __name__ == "__main__":
    main()
