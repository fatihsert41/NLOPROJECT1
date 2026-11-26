"""Shared helpers: CSV input/output, label set, paths.

Only the Python standard library is used here, so every later module can
import it without pulling in anything the assignment rules forbid.
"""
from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path

LABELS = ["negative", "neutral", "positive"]
LABEL_SET = set(LABELS)
DIALOGUE_TYPES = ["face_to_face", "phone", "interview", "messaging"]
SETTINGS = ["natural", "elicited", "staged", "published"]
SPLITS = ["train", "dev", "test"]

DIALOGUE_COLUMNS = ["dialogue_id", "type", "setting", "topic", "n_speakers",
                    "collected_by", "source"]
TURN_COLUMNS = ["dialogue_id", "turn_id", "speaker", "role", "text"]
ANNOTATION_COLUMNS = ["ann1_id", "ann1_label", "ann2_id", "ann2_label",
                      "gold", "gold_source"]
FULL_TURN_COLUMNS = TURN_COLUMNS + ANNOTATION_COLUMNS + ["split"]
CONSENT_COLUMNS = ["dialogue_id", "speaker", "method", "date"]

DEFAULT_SEED = 442


def read_csv(path: str | os.PathLike) -> list[dict]:
    """Read a UTF-8 CSV (a BOM written by Excel is tolerated)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def write_csv(path: str | os.PathLike, rows: list[dict], columns: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def write_json(path: str | os.PathLike, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_text(path: str | os.PathLike, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def turn_key(row: dict) -> str:
    return f"{row['dialogue_id']}#{int(row['turn_id'])}"


def load_turns(data_dir: str | os.PathLike, need_split: bool = True) -> list[dict]:
    rows = read_csv(Path(data_dir) / "turns.csv")
    for r in rows:
        r["turn_id"] = int(r["turn_id"])
    if need_split:
        missing = [r for r in rows if r.get("split") not in SPLITS]
        if missing:
            raise SystemExit(
                f"{len(missing)} turns have no split. Run `python -m a1.split` first.")
    return rows


def load_dialogues(data_dir: str | os.PathLike) -> dict[str, dict]:
    return {d["dialogue_id"]: d for d in read_csv(Path(data_dir) / "dialogues.csv")}


def by_split(turns: list[dict], label_col: str = "gold") -> dict[str, list[dict]]:
    """Group gold-labelled turns by split. Turns without a valid label are skipped."""
    out = {s: [] for s in SPLITS}
    for t in turns:
        if t.get(label_col) in LABEL_SET and t.get("split") in out:
            out[t["split"]].append(t)
    return out


def set_seed(seed: int = DEFAULT_SEED) -> random.Random:
    return random.Random(seed)


def md_table(header: list[str], rows: list[list]) -> str:
    """Render a small Markdown table (used for every results file)."""
    def fmt(x):
        if isinstance(x, float):
            return f"{x:.4f}"
        return str(x)
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt(x) for x in r) + " |")
    return "\n".join(lines) + "\n"
