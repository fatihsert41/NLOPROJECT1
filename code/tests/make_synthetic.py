"""SMOKE-TEST FIXTURE ONLY - NOT CORPUS DATA, NEVER SUBMIT.

Builds a fake corpus (random template sentences) and simulated annotator sheets so that
the whole pipeline can be run end to end before the real dialogues and the real human
labels exist.  The assignment forbids generated dialogues and automatic labels in the
corpus, so this output lives in a separate folder (default tests/_synthetic/, git-ignored)
and must never be copied into data/ or annotation/.

    python tests/make_synthetic.py --out tests/_synthetic
    python tests/smoke_test.py            # runs every step on that folder
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a1.common import CONSENT_COLUMNS, DIALOGUE_COLUMNS, TURN_COLUMNS, write_csv  # noqa: E402

POS = ["güzel", "harika", "süper", "iyi", "sevdim", "bayıldım", "mükemmel", "tatlı", "keyifli", "başarılı"]
NEG = ["kötü", "berbat", "rezalet", "sıkıcı", "nefret", "kızdım", "üzgün", "yorgun", "pahalı", "bozuk"]
NEU = ["yarın", "saat", "okul", "otobüs", "kitap", "masa", "ders", "hafta", "akşam", "telefon"]
SUFFIX = ["", "", "di", "miş", "ydi", "dı", "ler", "sin", "yiz", "ce"]
FILL = ["bu", "çok", "ya", "ama", "bence", "gerçekten", "biraz", "ee", "şey", "yani", "da", "mı"]
EXTRA = ["", "", "", " [laughs]", " 😂", " :)", "!", "...", " [unclear]", "?"]
# Random pseudo-words give the toy corpus a realistic vocabulary size (fastText 0.9.x can
# fail with "Encountered NaN" on a vocabulary of only a few hundred words).
_SYL = ["ka", "le", "mi", "ro", "tu", "se", "na", "dı", "yor", "lar", "ğu", "şe", "çi", "öz", "ün", "bil", "gel", "dur"]
_R = random.Random(11)
NOISE = sorted({"".join(_R.choice(_SYL) for _ in range(_R.randint(2, 4))) for _ in range(4000)})


def sentence(rng, label):
    lex = {"positive": POS, "negative": NEG, "neutral": NEU}[label]
    words = [rng.choice(FILL if rng.random() < 0.5 else NOISE) for _ in range(rng.randint(2, 7))]
    for _ in range(rng.randint(1, 2)):
        w = rng.choice(lex) + rng.choice(SUFFIX)
        if rng.random() < 0.1:
            w = w[:-1] + w[-1] * 3  # elongation
        words.insert(rng.randrange(len(words) + 1), w)
    if label != "neutral" and rng.random() < 0.15:  # a little cross-label noise
        words.append(rng.choice(NEG if label == "positive" else POS))
    s = " ".join(words) + rng.choice(EXTRA)
    return s[0].upper() + s[1:]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "_synthetic"))
    ap.add_argument("--members", nargs="+", default=["M1", "M2", "M3", "M4"])
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)

    types = (["face_to_face"] * 3 + ["phone"] * 2 + ["interview", "messaging", "messaging"])
    dialogues, turns, consent, truth = [], [], [], {}
    n = 0
    for m in args.members:
        for j in range(6):
            n += 1
            did = f"D{n:02d}"
            ty = rng.choice(types)
            setting = "published" if ty == "interview" and rng.random() < 0.5 else (
                "natural" if ty in ("face_to_face", "phone", "messaging") else "elicited")
            k = rng.randint(2, 4)
            dialogues.append({"dialogue_id": did, "type": ty, "setting": setting, "topic": "synthetic",
                              "n_speakers": k, "collected_by": m,
                              "source": "SYNTHETIC channel, 2026-01-01" if setting == "published" else ""})
            n_turns = rng.randint(48, 62)
            last = None
            for t in range(1, n_turns + 1):
                sp = rng.choice([f"S{i}" for i in range(1, k + 1) if f"S{i}" != last])
                last = sp
                lab = rng.choices(["positive", "negative", "neutral"], [0.3, 0.25, 0.45])[0]
                truth[(did, t)] = lab
                turns.append({"dialogue_id": did, "turn_id": t, "speaker": sp, "role": "friend",
                              "text": sentence(rng, lab)})
            if setting != "published":
                for i in range(1, k + 1):
                    consent.append({"dialogue_id": did, "speaker": f"S{i}", "method": "form", "date": "2026-11-15"})
    write_csv(out / "data" / "dialogues.csv", dialogues, DIALOGUE_COLUMNS)
    write_csv(out / "data" / "turns.csv", turns, TURN_COLUMNS)
    write_csv(out / "data" / "consent_log.csv", consent, CONSENT_COLUMNS)
    with open(out / "truth_SYNTHETIC.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dialogue_id", "turn_id", "label"])
        for (d, t), l in truth.items():
            w.writerow([d, t, l])
    # Unlabelled pool for fastText.
    with open(out / "pool_SYNTHETIC.txt", "w", encoding="utf-8") as f:
        for _ in range(20000):
            f.write(sentence(rng, rng.choice(["positive", "negative", "neutral"])) + "\n")
    print(f"synthetic corpus: {len(dialogues)} dialogues, {len(turns)} turns -> {out}")


def fill_sheets(ann_dir: Path, truth_csv: Path, noise: dict[str, float], seed: int = 3):
    """Simulated annotators: copy the hidden truth with member-specific noise."""
    rng = random.Random(seed)
    truth = {}
    with open(truth_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            truth[(r["dialogue_id"], r["turn_id"])] = r["label"]
    for sheet in ann_dir.glob("*/sheet.csv"):
        m = sheet.parent.name
        with open(sheet, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            lab = truth[(r["dialogue_id"], r["turn_id"])]
            if rng.random() < noise.get(m, 0.15):
                lab = rng.choice(["positive", "negative", "neutral"])
            r["label"] = lab
        with open(sheet, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def fill_adjudication(ann_dir: Path, truth_csv: Path):
    truth = {}
    with open(truth_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            truth[(r["dialogue_id"], r["turn_id"])] = r["label"]
    with open(ann_dir / "to_adjudicate.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gold"] = truth[(r["dialogue_id"], r["turn_id"])]
    with open(ann_dir / "adjudication.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["dialogue_id", "turn_id", "gold"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
