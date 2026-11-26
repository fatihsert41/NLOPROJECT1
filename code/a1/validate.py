"""Part 1 checks: corpus size, type shares, dialogue length, consent coverage, bonus.

    python -m a1.validate --data ../data

Prints every rule of Part 1 with OK / FAIL and writes results/corpus_stats.md.
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import (DIALOGUE_TYPES, LABEL_SET, SETTINGS, md_table, read_csv,
                     write_text)

NAME_HINT = re.compile(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}(?:'[a-zçğıöşü]+)\b")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    args = ap.parse_args(argv)
    data = Path(args.data)

    dialogues = read_csv(data / "dialogues.csv")
    turns = read_csv(data / "turns.csv")
    consent_path = data / "consent_log.csv"
    consent = read_csv(consent_path) if consent_path.exists() else []

    problems, lines = [], []

    def check(ok, msg):
        lines.append(f"[{'OK' if ok else 'FAIL'}] {msg}")
        if not ok:
            problems.append(msg)

    dmap = {d["dialogue_id"]: d for d in dialogues}
    per_dlg = defaultdict(list)
    for t in turns:
        per_dlg[t["dialogue_id"]].append(t)

    check(not (set(per_dlg) - set(dmap)), f"every turn's dialogue is in dialogues.csv "
          f"(unknown: {sorted(set(per_dlg) - set(dmap))[:5]})")
    check(not (set(dmap) - set(per_dlg)), "every dialogue has turns")
    for d in dialogues:
        if d["type"] not in DIALOGUE_TYPES:
            check(False, f"{d['dialogue_id']}: unknown type {d['type']!r}")
        if d["setting"] not in SETTINGS:
            check(False, f"{d['dialogue_id']}: unknown setting {d['setting']!r}")
        if d["setting"] == "published" and not d.get("source"):
            check(False, f"{d['dialogue_id']}: published dialogue needs a source")

    # Turn ids consecutive, length 20-150, speakers consistent.
    for did, ts in per_dlg.items():
        ids = [int(t["turn_id"]) for t in ts]
        if ids != list(range(1, len(ids) + 1)):
            check(False, f"{did}: turn_id is not 1..n in order")
        if not 20 <= len(ts) <= 150:
            check(False, f"{did}: {len(ts)} turns (must be 20-150)")
        n_sp = len({t["speaker"] for t in ts})
        declared = dmap.get(did, {}).get("n_speakers")
        if declared and str(n_sp) != str(declared).strip():
            lines.append(f"[WARN] {did}: n_speakers={declared} but {n_sp} speaker codes in turns.csv")
        for t in ts:
            if not re.fullmatch(r"S\d+", t["speaker"]):
                check(False, f"{did} turn {t['turn_id']}: speaker code {t['speaker']!r} is not S1, S2, ...")
                break
        # consecutive turns by the same speaker should normally be merged
        same = sum(1 for a, b in zip(ts, ts[1:]) if a["speaker"] == b["speaker"])
        if same:
            lines.append(f"[WARN] {did}: {same} consecutive turns by the same speaker (merge in chats?)")

    # Member quotas: >=300 turns and >=5 dialogues each.
    member_turns, member_dlgs = Counter(), Counter()
    for did, ts in per_dlg.items():
        m = dmap.get(did, {}).get("collected_by", "?")
        member_turns[m] += len(ts)
        member_dlgs[m] += 1
    for m in sorted(member_turns):
        check(member_turns[m] >= 300 and member_dlgs[m] >= 5,
              f"member {m}: {member_turns[m]} turns, {member_dlgs[m]} dialogues (need >=300, >=5)")
    n_members = len(member_turns)
    check(n_members in (3, 4), f"{n_members} collectors (group size 3 or 4)")

    # Types: >=3 used, none > 50 %.
    total = len(turns)
    type_turns = Counter()
    for did, ts in per_dlg.items():
        type_turns[dmap.get(did, {}).get("type", "?")] += len(ts)
    check(len([t for t in DIALOGUE_TYPES if type_turns[t]]) >= 3, "at least 3 dialogue types used")
    for t in DIALOGUE_TYPES:
        if type_turns[t]:
            check(type_turns[t] / total <= 0.5, f"type {t}: {type_turns[t] / total:.1%} of turns (max 50%)")

    # Bonus.
    natural_spoken = sum(len(ts) for did, ts in per_dlg.items()
                         if dmap.get(did, {}).get("type") in ("face_to_face", "phone")
                         and dmap.get(did, {}).get("setting") == "natural")
    share = natural_spoken / total if total else 0
    bonus = min(10.0, 20 * share)

    # Consent: every speaker of every non-published dialogue.
    have = {(c["dialogue_id"], c["speaker"]) for c in consent
            if c.get("method") in ("form", "message") and c.get("date")}
    missing = []
    for did, ts in per_dlg.items():
        if dmap.get(did, {}).get("setting") == "published":
            continue
        for sp in sorted({t["speaker"] for t in ts}):
            if (did, sp) not in have:
                missing.append(f"{did}/{sp}")
    check(not missing, f"consent logged for every speaker (missing: {missing[:10]})")

    # Anonymisation hint: capitalised words followed by an apostrophe suffix are often names.
    hints = []
    for t in turns:
        for m in NAME_HINT.findall(t["text"]):
            hints.append((t["dialogue_id"], t["turn_id"], m))
    if hints:
        lines.append(f"[WARN] {len(hints)} possible unredacted names/places (check by hand), e.g. "
                     + ", ".join(f"{d}#{i}:{w}" for d, i, w in hints[:8]))

    # Labels (if present).
    if turns and "gold" in turns[0]:
        bad = [t for t in turns if t.get("gold") and t["gold"] not in LABEL_SET]
        check(not bad, f"gold labels are positive/negative/neutral ({len(bad)} invalid)")

    stats = md_table(["metric", "value"], [
        ["dialogues", len(dialogues)], ["turns", total], ["members", n_members],
        ["natural spoken turns", f"{natural_spoken} ({share:.1%})"],
        ["estimated bonus", f"{bonus:.1f} / 10"],
    ])
    stats += "\n" + md_table(["type", "turns", "share"],
                             [[t, type_turns[t], f"{type_turns[t] / total:.1%}" if total else "-"]
                              for t in DIALOGUE_TYPES])
    setting_turns = Counter()
    for did, ts in per_dlg.items():
        setting_turns[dmap.get(did, {}).get("setting", "?")] += len(ts)
    stats += "\n" + md_table(["setting", "turns"], [[s, setting_turns[s]] for s in SETTINGS])
    stats += "\n" + md_table(["member", "dialogues", "turns"],
                             [[m, member_dlgs[m], member_turns[m]] for m in sorted(member_turns)])
    lens = sorted(len(v) for v in per_dlg.values())
    if lens:
        stats += f"\nDialogue length: min {lens[0]}, median {lens[len(lens) // 2]}, max {lens[-1]} turns.\n"

    report = "\n".join(lines) + "\n\n" + stats
    print(report)
    write_text(Path(args.out) / "corpus_stats.md", "# Corpus statistics (Part 1)\n\n```\n"
               + "\n".join(lines) + "\n```\n\n" + stats)
    print(f"\n{len(problems)} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
