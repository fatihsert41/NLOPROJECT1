"""Load the gold-labelled corpus once, tokenised, grouped by split."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .common import LABEL_SET, SPLITS, load_dialogues, load_turns, read_csv, write_json
from .tokenizer import DEFAULT, TokConfig, tokenize


@dataclass
class Split:
    rows: list[dict] = field(default_factory=list)
    docs: list[list[str]] = field(default_factory=list)

    def labels(self, col: str = "gold") -> list[str]:
        return [r[col] for r in self.rows]

    @property
    def ids(self) -> list[str]:
        return [f"{r['dialogue_id']}#{r['turn_id']}" for r in self.rows]


def load(data_dir: str, cfg: TokConfig = DEFAULT, label_col: str = "gold") -> dict[str, Split]:
    turns = load_turns(data_dir)
    dlg = load_dialogues(data_dir)
    out = {s: Split() for s in SPLITS}
    for t in turns:
        if t.get(label_col) not in LABEL_SET:
            continue
        t["type"] = dlg.get(t["dialogue_id"], {}).get("type", "?")
        out[t["split"]].rows.append(t)
        out[t["split"]].docs.append(tokenize(t["text"], cfg))
    for s in SPLITS:
        if not out[s].rows:
            raise SystemExit(f"No gold-labelled turns in the {s} split.")
    return out


def save_predictions(out_dir: str, name: str, split: Split, pred: list[str], extra: dict | None = None):
    write_json(Path(out_dir) / "predictions" / f"{name}.json",
               {"model": name, "ids": split.ids, "pred": pred, **(extra or {})})


def load_predictions(out_dir: str) -> dict[str, dict]:
    import json
    res = {}
    for p in sorted((Path(out_dir) / "predictions").glob("*.json")):
        with open(p, encoding="utf-8") as f:
            res[p.stem] = json.load(f)
    return res
