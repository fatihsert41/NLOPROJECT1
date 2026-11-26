"""Part 2 statistics: Cohen's kappa (per pair, overall), Fleiss' kappa, confusion matrix.

    python -m a1.agreement --data ../data --ann ../annotation --out ../results

Writes results/agreement.md and results/agreement.json.
"""
from __future__ import annotations

import argparse
import itertools
from collections import Counter, defaultdict
from pathlib import Path

from .common import LABELS, LABEL_SET, load_dialogues, md_table, read_csv, write_json, write_text
from .metrics import cohen_kappa, confusion, fleiss_kappa, interpret_kappa


def all_member_block(path: Path, title: str):
    """Pairwise Cohen + Fleiss for a file where every member labelled every turn."""
    if not path.exists():
        return f"_{path.name} not found._\n", {}
    rows = read_csv(path)
    members = [c for c in rows[0] if c not in ("dialogue_id", "turn_id", "text")] if rows else []
    rows = [r for r in rows if all(r[m] in LABEL_SET for m in members)]
    if not rows or len(members) < 2:
        return f"_{title}: no complete rows yet._\n", {}
    fk = fleiss_kappa([[r[m] for m in members] for r in rows])
    out = {"fleiss": fk, "pairs": {}}
    table = []
    for a, b in itertools.combinations(members, 2):
        ck = cohen_kappa([r[a] for r in rows], [r[b] for r in rows])
        out["pairs"][f"{a}-{b}"] = ck
        table.append([f"{a}-{b}", ck["n"], ck["p_o"], ck["kappa"], interpret_kappa(ck["kappa"])])
    unanimous = sum(1 for r in rows if len({r[m] for m in members}) == 1)
    md = (f"Turns: {len(rows)}, members: {len(members)}, unanimous: {unanimous} "
          f"({unanimous / len(rows):.1%})\n\n"
          f"**Fleiss' kappa = {fk['kappa']:.4f}** ({interpret_kappa(fk['kappa'])}); "
          f"P̄ = {fk['P_bar']:.4f}, P_e = {fk['P_e']:.4f}\n\n"
          + md_table(["pair", "n", "observed agreement", "Cohen's kappa", "band"], table))
    dist = Counter(r[m] for r in rows for m in members)
    md += "\nLabel distribution: " + ", ".join(f"{l} {dist[l]}" for l in LABELS) + "\n"
    return md, out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--ann", default="../annotation")
    ap.add_argument("--out", default="../results")
    args = ap.parse_args(argv)

    turns = read_csv(Path(args.data) / "turns.csv")
    dlg = load_dialogues(args.data)
    both = [t for t in turns if t.get("ann1_label") in LABEL_SET and t.get("ann2_label") in LABEL_SET]
    if not both:
        raise SystemExit("No double-annotated turns in turns.csv. Run a1.merge_labels first.")
    result = {}

    # Cohen per unordered pair (labels taken from whoever is ann1/ann2 for that turn).
    pair_rows = defaultdict(lambda: ([], []))
    for t in both:
        a, b = sorted([(t["ann1_id"], t["ann1_label"]), (t["ann2_id"], t["ann2_label"])])
        x, y = pair_rows[(a[0], b[0])]
        x.append(a[1])
        y.append(b[1])
    pair_table = []
    result["pairs"] = {}
    for (a, b), (x, y) in sorted(pair_rows.items()):
        ck = cohen_kappa(x, y)
        result["pairs"][f"{a}-{b}"] = ck
        pair_table.append([f"{a}-{b}", ck["n"], ck["p_o"], ck["p_e"], ck["kappa"], interpret_kappa(ck["kappa"])])
    l1 = [t["ann1_label"] for t in both]
    l2 = [t["ann2_label"] for t in both]
    overall = cohen_kappa(l1, l2)
    result["overall"] = overall
    cm = confusion(l1, l2)
    result["confusion_ann1_x_ann2"] = cm

    # Where does disagreement concentrate?
    pair_conf = Counter()
    for x, y in zip(l1, l2):
        if x != y:
            pair_conf[tuple(sorted((x, y)))] += 1
    n_dis = sum(pair_conf.values())
    by_type = defaultdict(lambda: [0, 0])
    by_len = defaultdict(lambda: [0, 0])
    for t in both:
        ty = dlg.get(t["dialogue_id"], {}).get("type", "?")
        nw = len(t["text"].split())
        bucket = "1-2 words" if nw <= 2 else "3-7 words" if nw <= 7 else "8+ words"
        for d, k in ((by_type, ty), (by_len, bucket)):
            d[k][0] += 1
            d[k][1] += t["ann1_label"] != t["ann2_label"]
    gold_src = Counter(t.get("gold_source", "") for t in turns)

    md = ["# Inter-annotator agreement (Part 2)\n",
          "## Double-annotated set\n",
          f"Turns with two labels: {len(both)}. Observed agreement p_o = {overall['p_o']:.4f}, "
          f"chance agreement p_e = {overall['p_e']:.4f}.\n",
          f"**Cohen's kappa (whole set) = {overall['kappa']:.4f}** ({interpret_kappa(overall['kappa'])})\n",
          "### Cohen's kappa per annotator pair\n",
          md_table(["pair", "n", "p_o", "p_e", "kappa", "band"], pair_table),
          "### Confusion matrix (rows = ann1, columns = ann2)\n",
          md_table(["ann1 \\ ann2"] + LABELS + ["total"],
                   [[LABELS[i]] + cm[i] + [sum(cm[i])] for i in range(3)]
                   + [["total"] + [sum(cm[i][j] for i in range(3)) for j in range(3)] + [len(both)]]),
          "### Where disagreement concentrates\n",
          md_table(["label pair", "disagreements", "share of all disagreements"],
                   [[f"{a} / {b}", c, f"{c / n_dis:.1%}"] for (a, b), c in pair_conf.most_common()])
          if n_dis else "No disagreements.\n",
          "\n" + md_table(["dialogue type", "turns", "disagreement rate"],
                          [[k, v[0], f"{v[1] / v[0]:.1%}"] for k, v in sorted(by_type.items())]),
          "\n" + md_table(["turn length", "turns", "disagreement rate"],
                          [[k, v[0], f"{v[1] / v[0]:.1%}"] for k, v in sorted(by_len.items())]),
          "\nGold label source: " + ", ".join(f"{k or 'missing'} {v}" for k, v in gold_src.items()) + "\n",
          ]
    ann = Path(args.ann)
    full_md, result["full_group"] = all_member_block(ann / "full_labels.csv", "Full-group subset")
    pilot_md, result["pilot"] = all_member_block(ann / "pilot_labels.csv", "Pilot")
    md += ["\n## Full-group subset (100 turns, all members)\n", full_md,
           "\n## Pilot (50 turns, guideline v1)\n", pilot_md]

    write_text(Path(args.out) / "agreement.md", "\n".join(md))
    write_json(Path(args.out) / "agreement.json", result)
    print("\n".join(md))


if __name__ == "__main__":
    main()
