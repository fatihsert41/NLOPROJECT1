"""A small terminal tool for HUMAN annotation (Part 2). It never suggests a label.

    python -m a1.annotate --sheet ../annotation/M1/sheet.csv [--task pilot|full|double]

Turns are shown in dialogue order with the previous turns as context, so each turn is
judged in context.  Keys:
    p = positive   n = negative   0 = neutral
    b = back one turn    s = skip    c = add a note    q = save and quit
Progress is saved after every label; run the command again to continue.
You may also fill the `label` column in Excel/LibreOffice instead (save as CSV UTF-8).
"""
from __future__ import annotations

import argparse
import os
import textwrap

from .common import read_csv, write_csv
from .assign import SHEET_COLUMNS

KEYS = {"p": "positive", "n": "negative", "0": "neutral"}
CONTEXT = 6


def clear():
    os.system("cls" if os.name == "nt" else "clear")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", required=True)
    ap.add_argument("--task", choices=["pilot", "full", "double"])
    args = ap.parse_args(argv)

    rows = read_csv(args.sheet)
    idx = [i for i, r in enumerate(rows) if not args.task or r["task"] == args.task]
    if not idx:
        raise SystemExit("Nothing to label for this task.")
    pos = next((k for k, i in enumerate(idx) if not rows[i]["label"]), None)
    if pos is None:
        print("All turns in this selection are labelled.")
        return

    while 0 <= pos < len(idx):
        i = idx[pos]
        r = rows[i]
        done = sum(1 for j in idx if rows[j]["label"])
        clear()
        print(f"[{done}/{len(idx)} labelled]  task={r['task']}  dialogue={r['dialogue_id']}\n")
        ctx = [rows[j] for j in range(max(0, i - CONTEXT), i)
               if rows[j]["dialogue_id"] == r["dialogue_id"]]
        for c in ctx:
            lab = f"  ({c['label']})" if c["label"] else ""
            print(textwrap.fill(f"   {c['turn_id']:>3} {c['speaker']}: {c['text']}{lab}", 100,
                                subsequent_indent=" " * 10))
        print()
        print(textwrap.fill(f">> {r['turn_id']:>3} {r['speaker']} ({r['role']}): {r['text']}", 100,
                            subsequent_indent=" " * 10))
        if r["label"]:
            print(f"   current label: {r['label']}")
        key = input("\n[p]ositive  [n]egative  [0] neutral   b=back s=skip c=note q=quit > ").strip().lower()
        if key in KEYS:
            r["label"] = KEYS[key]
            write_csv(args.sheet, rows, SHEET_COLUMNS)
            pos += 1
        elif key == "b":
            pos = max(0, pos - 1)
        elif key == "s":
            pos += 1
        elif key == "c":
            r["note"] = input("note: ")
            write_csv(args.sheet, rows, SHEET_COLUMNS)
        elif key == "q":
            break
    write_csv(args.sheet, rows, SHEET_COLUMNS)
    print("Saved.")


if __name__ == "__main__":
    main()
