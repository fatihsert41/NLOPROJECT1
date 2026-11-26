"""Build ceng442_a1_group<NN>.zip exactly as the Deliverables section asks, after checks.

    python tools/make_submission.py --group 07

Expects, relative to the project root:
    report.pdf, guideline_v1.pdf, guideline_v2.pdf          (export from docs/)
    data/dialogues.csv, data/turns.csv, data/consent_log.csv
    code/  (copied without caches, synthetic test output, models, audio)
The consent archive (signed forms, screenshots) is built separately with --consent DIR.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from a1.common import FULL_TURN_COLUMNS, LABEL_SET, read_csv  # noqa: E402

SKIP_DIRS = {"__pycache__", "_synthetic", ".ipynb_checkpoints", "ft_work"}
SKIP_SUFFIX = {".bin", ".vec", ".gz", ".wav", ".mp3", ".m4a", ".opus", ".ogg", ".aac", ".pyc"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, help="two-digit group number, e.g. 07")
    ap.add_argument("--consent", help="folder with signed forms / screenshots -> separate zip")
    ap.add_argument("--out", default=str(ROOT))
    args = ap.parse_args(argv)

    errors = []
    for f in ["report.pdf", "guideline_v1.pdf", "guideline_v2.pdf",
              "data/dialogues.csv", "data/turns.csv", "data/consent_log.csv", "code/README.md"]:
        if not (ROOT / f).exists():
            errors.append(f"missing {f}")
    if (ROOT / "data/turns.csv").exists():
        turns = read_csv(ROOT / "data/turns.csv")
        cols = list(turns[0]) if turns else []
        miss = [c for c in FULL_TURN_COLUMNS if c not in cols]
        if miss:
            errors.append(f"turns.csv lacks columns {miss}")
        else:
            nog = sum(1 for t in turns if t["gold"] not in LABEL_SET)
            nos = sum(1 for t in turns if t["split"] not in ("train", "dev", "test"))
            if nog or nos:
                errors.append(f"turns.csv: {nog} turns without gold, {nos} without split")
    if errors:
        print("NOT READY:\n  " + "\n  ".join(errors))
        return 1

    name = Path(args.out) / f"ceng442_a1_group{args.group}.zip"
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["report.pdf", "guideline_v1.pdf", "guideline_v2.pdf",
                  "data/dialogues.csv", "data/turns.csv", "data/consent_log.csv"]:
            z.write(ROOT / f, f)
        for p in sorted((ROOT / "code").rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_dir() or SKIP_DIRS & set(rel.parts) or p.suffix.lower() in SKIP_SUFFIX \
                    or p.name.endswith("_PRIVATE.txt"):
                continue
            z.write(p, str(rel))
    print(f"wrote {name}")

    if args.consent:
        cname = Path(args.out) / f"ceng442_a1_group{args.group}_consent.zip"
        with zipfile.ZipFile(cname, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(Path(args.consent).rglob("*")):
                if p.is_file():
                    z.write(p, str(p.relative_to(args.consent)))
        print(f"wrote {cname} (submit separately; never put it in git)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
