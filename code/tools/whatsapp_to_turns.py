"""Convert a WhatsApp "Export chat -> Without media" .txt file into turns.csv rows.

    python tools/whatsapp_to_turns.py chat.txt --dialogue-id D12 --role friend \
        --from-line 120 --max-turns 80 --out ../data/new_D12.csv

What it does (Part 1 rules for messaging):
* parses Android ("26.11.2026 21:15 - Ali: ...") and iPhone ("[26.11.2026 21:15:03] Ali: ...")
  exports, in Turkish or English locale, including multi-line messages;
* joins consecutive messages of the same sender into one turn, with a space;
* replaces media placeholders with [image], [sticker], [voice message];
* gives senders the codes S1, S2, ... in order of appearance;
* replaces every sender name (and first names) that appears in the text with [NAME].
  Other names, places and numbers you still have to redact BY HAND.

The text itself is copied exactly (typos, emojis). The sender -> code map is written to a
separate *_speakers_PRIVATE.txt file: keep it on your own disk, never submit it.
Only use chats in which every participant agreed in writing.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

LINE = re.compile(
    r"^‎?\[?(\d{1,2}[./]\d{1,2}[./]\d{2,4}),? (\d{1,2}:\d{2}(?::\d{2})?)(?:\s?[APap][Mm])?\]?"
    r"(?: -|)\s(.+?): (.*)$")
MEDIA = [
    (re.compile(r"<?(sticker omitted|çıkartma dahil edilmedi|Çıkartma dahil edilmedi)>?", re.I), "[sticker]"),
    (re.compile(r"<?(audio omitted|ses dahil edilmedi|Ses dahil edilmedi)>?", re.I), "[voice message]"),
    (re.compile(r"<?(image omitted|görüntü dahil edilmedi|Görüntü dahil edilmedi|GIF omitted|"
                r"video omitted|video dahil edilmedi|Medya dahil edilmedi|Media omitted)>?", re.I), "[image]"),
]


def parse(path: Path):
    msgs = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.replace("‎", "").replace(" ", " ")
        m = LINE.match(line)
        if m:
            msgs.append([m.group(3).strip(), m.group(4)])
        elif msgs and line.strip():
            msgs[-1][1] += " " + line.strip()  # continuation of a multi-line message
    return msgs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chat")
    ap.add_argument("--dialogue-id", required=True)
    ap.add_argument("--role", default="friend")
    ap.add_argument("--from-line", type=int, default=1, help="first message (1-based) of the excerpt")
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    msgs = parse(Path(args.chat))[args.from_line - 1:]
    if not msgs:
        sys.exit("No messages recognised. Is this a WhatsApp .txt export?")
    for m in msgs:
        for pat, rep in MEDIA:
            m[1] = pat.sub(rep, m[1])

    turns = []
    for sender, text in msgs:
        if turns and turns[-1][0] == sender:
            turns[-1][1] += " " + text
        else:
            turns.append([sender, text])
    turns = turns[: args.max_turns]

    codes = {}
    for s, _ in turns:
        codes.setdefault(s, f"S{len(codes) + 1}")
    names = set()
    for s in codes:
        names.add(s)
        names.update(w for w in re.split(r"\s+", s) if len(w) > 2)
    name_re = re.compile(r"(?<!\w)(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True))
                         + r")(?!\w)", re.I) if names else None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dialogue_id", "turn_id", "speaker", "role", "text"])
        for i, (s, text) in enumerate(turns, 1):
            if name_re:
                text = name_re.sub("[NAME]", text)
            w.writerow([args.dialogue_id, i, codes[s], args.role, text.strip()])
    private = out.with_name(out.stem + "_speakers_PRIVATE.txt")
    private.write_text("\n".join(f"{c}\t{s}" for s, c in codes.items()) + "\n", encoding="utf-8")
    print(f"{len(turns)} turns, {len(codes)} speakers -> {out}")
    print(f"speaker map (do NOT submit) -> {private}")
    if not 20 <= len(turns) <= 150:
        print("WARNING: a dialogue must have 20-150 turns.")
    print("Now read every line and redact remaining names/places/numbers by hand.")


if __name__ == "__main__":
    main()
