"""Per-member corpus files (group plan section 3.5) and merging them.

  add    put one corrected dialogue (the CSV from the review page) into
         turns_<name>.csv / dialogues_<name>.csv / consent_log_<name>.csv
  check  checklist of section 4 for one member's files
  zip    pack them like data.zip: data/turns.csv, data/dialogues.csv, data/consent_log.csv
  merge  (Zülal) merge every member's files into data/*.csv and run a1.validate

Examples (files go to D:\\ceng442\\teslim unless --dir is given):
  python tools/member_files.py add --name Fatih --csv D:/ceng442/drafts/D01.csv \
      --type face_to_face --setting natural --topic "akşam yemeği" --consent message --date 2026-12-02
  python tools/member_files.py add --name Fatih --csv D:/ceng442/drafts/D05.csv \
      --type interview --setting published --topic spor --source-from D:/ceng442/drafts/D05_dialogue_row.csv
  python tools/member_files.py check --name Fatih
  python tools/member_files.py zip --name Fatih          -> data_Fatih.zip
  python tools/member_files.py merge --dir D:/ceng442/teslim --out ../data
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from a1.common import CONSENT_COLUMNS, DIALOGUE_COLUMNS, DIALOGUE_TYPES, SETTINGS, TURN_COLUMNS  # noqa: E402

RANGES = {"fatih": (1, 5), "mustafa": (6, 10), "zulal": (11, 15), "zülal": (11, 15), "mehmet": (16, 20)}
MARKS = ["[laughs]", "[pause]", "[overlap]", "[unclear]", "[NAME]", "[PLACE]", "[NUMBER]",
         "[image]", "[sticker]", "[voice message]"]
DEFAULT_DIR = Path(os.environ.get("CENG442_HOME", "D:/ceng442")) / "teslim"


def ascii_name(n: str) -> str:
    return n.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict], cols: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def paths(d: Path, name: str):
    a = ascii_name(name)
    return d / f"turns_{a}.csv", d / f"dialogues_{a}.csv", d / f"consent_log_{a}.csv"


def cmd_add(a):
    tp, dp, cp = paths(Path(a.dir), a.name)
    new = read(Path(a.csv))
    if not new:
        sys.exit("empty CSV")
    did = new[0]["dialogue_id"]
    if a.type not in DIALOGUE_TYPES or a.setting not in SETTINGS:
        sys.exit(f"type must be one of {DIALOGUE_TYPES}, setting one of {SETTINGS}")
    for i, r in enumerate(new, 1):
        r["turn_id"] = str(i)
        r["text"] = re.sub(r"\s+", " ", r["text"]).strip()
    speakers = sorted({r["speaker"] for r in new}, key=lambda s: int(s[1:]) if s[1:].isdigit() else 99)
    source = a.source or ""
    if a.source_from:
        source = read(Path(a.source_from))[0]["source"]
    if a.setting == "published" and not source:
        sys.exit("published dialogues need --source or --source-from")
    turns = [r for r in read(tp) if r["dialogue_id"] != did] + new
    turns.sort(key=lambda r: (int(r["dialogue_id"][1:]), int(r["turn_id"])))
    dlg = [r for r in read(dp) if r["dialogue_id"] != did] + [{
        "dialogue_id": did, "type": a.type, "setting": a.setting, "topic": a.topic,
        "n_speakers": str(len(speakers)), "collected_by": a.name, "source": source}]
    dlg.sort(key=lambda r: int(r["dialogue_id"][1:]))
    cons = [r for r in read(cp) if r["dialogue_id"] != did]
    if a.setting != "published":
        if not (a.consent and a.date):
            sys.exit("recorded/exported dialogues need --consent form|message and --date YYYY-MM-DD")
        methods = a.consent.split(",")
        cons += [{"dialogue_id": did, "speaker": s, "method": methods[min(i, len(methods) - 1)], "date": a.date}
                 for i, s in enumerate(speakers)]
    cons.sort(key=lambda r: (int(r["dialogue_id"][1:]), r["speaker"]))
    write(tp, turns, TURN_COLUMNS)
    write(dp, dlg, DIALOGUE_COLUMNS)
    write(cp, cons, CONSENT_COLUMNS)
    print(f"{did}: {len(new)} turns, speakers {speakers} -> {tp.parent}")
    cmd_check(a)


def cmd_check(a):
    tp, dp, cp = paths(Path(a.dir), a.name)
    turns, dlg, cons = read(tp), read(dp), read(cp)
    lo, hi = RANGES.get(ascii_name(a.name).lower(), (1, 99))
    per = Counter(r["dialogue_id"] for r in turns)
    total = len(turns)
    ok = lambda c: "OK  " if c else "EKSIK"
    print(f"\n== {a.name}: {len(dlg)} diyalog, {total} tur")
    print(f"[{ok(len(dlg) >= 5)}] en az 5 diyalog")
    print(f"[{ok(total >= 300)}] en az 300 tur")
    types = Counter()
    dmap = {d["dialogue_id"]: d for d in dlg}
    for did, n in sorted(per.items()):
        d = dmap.get(did, {})
        types[d.get("type", "?")] += n
        in_range = lo <= int(did[1:]) <= hi
        print(f"[{ok(20 <= n <= 150 and in_range and did in dmap)}] {did}: {n} tur, {d.get('type', '?')}/"
              f"{d.get('setting', '?')}" + ("" if in_range else f"  (ID {lo}-{hi} aralığında değil!)")
              + ("" if did in dmap else "  (dialogues dosyasında yok!)"))
    print(f"[{ok(len(types) >= 3)}] en az 3 tür: {dict(types)}")
    have = {(c["dialogue_id"], c["speaker"]) for c in cons}
    miss = [f"{r['dialogue_id']}/{r['speaker']}" for r in turns
            if dmap.get(r["dialogue_id"], {}).get("setting") != "published"
            and (r["dialogue_id"], r["speaker"]) not in have]
    print(f"[{ok(not miss)}] onay kaydı her konuşmacı için" + (f": eksik {sorted(set(miss))}" if miss else ""))
    nat = sum(n for did, n in per.items() if dmap.get(did, {}).get("type") in ("face_to_face", "phone")
              and dmap.get(did, {}).get("setting") == "natural")
    print(f"doğal sözlü konuşma payı: {nat / max(1, total):.0%} (bonus için grup genelinde >= %50)")
    marks = {m: sum(r["text"].count(m) for r in turns) for m in MARKS}
    print("işaretler: " + ", ".join(f"{m} {c}" for m, c in marks.items() if c or m in MARKS[:4]))
    short = [r for r in turns if len(re.sub(r"\[[^\]]+\]", "", r["text"]).split()) <= 2]
    print(f"kısa tepki turları (<=2 kelime): {len(short)}")
    same = sum(1 for x, y in zip(turns, turns[1:]) if x["dialogue_id"] == y["dialogue_id"] and x["speaker"] == y["speaker"])
    if same:
        print(f"UYARI: {same} yerde aynı konuşmacı arka arkaya (birleştirilmeli mi?)")
    caps = Counter(w for r in turns for w in re.findall(r"(?<=[a-zçğıöşü,] )[A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,}", r["text"]))
    if caps:
        print("isim/yer olabilir (kontrol et): " + ", ".join(w for w, _ in caps.most_common(20)))
    for r in turns:
        if not re.fullmatch(r"[a-z_]+", r["role"] or ""):
            print(f"UYARI: rol küçük harf İngilizce olmalı: {r['dialogue_id']}#{r['turn_id']} {r['role']!r}")
            break


def cmd_zip(a):
    files = paths(Path(a.dir), a.name)
    out = Path(a.dir) / f"data_{ascii_name(a.name)}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f, name in zip(files, ["turns.csv", "dialogues.csv", "consent_log.csv"]):
            z.write(f, f"data/{name}")
    print(f"{out}  (aynı data.zip yapısı: data/turns.csv, data/dialogues.csv, data/consent_log.csv)")


def cmd_merge(a):
    d = Path(a.dir)
    T, D, C = [], [], []
    for f in sorted(d.glob("turns_*.csv")):
        T += read(f)
    for f in sorted(d.glob("dialogues_*.csv")):
        D += read(f)
    for f in sorted(d.glob("consent_log_*.csv")):
        C += read(f)
    have = {f.stem[len("turns_"):].lower() for f in d.glob("turns_*.csv")}
    for z in sorted(d.glob("data*.zip")):  # members who sent a data.zip like Zülal
        if z.stem.lower().startswith("data_") and z.stem[5:].lower() in have:
            continue  # the same member's CSV files are already read
        with zipfile.ZipFile(z) as zz:
            for name, acc in (("turns.csv", T), ("dialogues.csv", D), ("consent_log.csv", C)):
                n = next((x for x in zz.namelist() if x.endswith("/" + name) and "__MACOSX" not in x), None)
                if n:
                    acc += list(csv.DictReader(zz.read(n).decode("utf-8-sig").splitlines()))
    ids = Counter(r["dialogue_id"] for r in D)
    dup = [i for i, c in ids.items() if c > 1]
    if dup:
        sys.exit(f"dialogue_id çakışması: {dup}")
    key = lambda r: (int(r["dialogue_id"][1:]),)
    T.sort(key=lambda r: (int(r["dialogue_id"][1:]), int(r["turn_id"])))
    out = Path(a.out)
    write(out / "turns.csv", T, TURN_COLUMNS)
    write(out / "dialogues.csv", sorted(D, key=key), DIALOGUE_COLUMNS)
    write(out / "consent_log.csv", sorted(C, key=lambda r: (int(r["dialogue_id"][1:]), r["speaker"])), CONSENT_COLUMNS)
    print(f"merged {len(D)} dialogues, {len(T)} turns -> {out}")
    from a1 import validate
    validate.main(["--data", str(out), "--out", str(ROOT.parent / "results")])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("add", "check", "zip", "merge"):
        p = sub.add_parser(n)
        p.add_argument("--dir", default=str(DEFAULT_DIR))
        if n != "merge":
            p.add_argument("--name", required=True)
    p = sub.choices["add"]
    p.add_argument("--csv", required=True)
    p.add_argument("--type", required=True)
    p.add_argument("--setting", required=True)
    p.add_argument("--topic", default="")
    p.add_argument("--source", default="")
    p.add_argument("--source-from")
    p.add_argument("--consent", help="form or message (comma list per speaker S1,S2,... if they differ)")
    p.add_argument("--date", help="consent date YYYY-MM-DD")
    sub.choices["merge"].add_argument("--out", default=str(ROOT.parent / "data"))
    a = ap.parse_args(argv)
    {"add": cmd_add, "check": cmd_check, "zip": cmd_zip, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
