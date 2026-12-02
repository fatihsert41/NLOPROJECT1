# Code: CENG442 Assignment 1 (Turkish dialogue sentiment)

Everything was written for this assignment with the allowed libraries only: the Python
standard library, NumPy, pandas (I/O), matplotlib, and the official fastText library (Part 4
only). The n-gram models, tokenizer, metrics, kappas and softmax regression are written from
scratch.

```
a1/common.py         CSV I/O, label set, column names
a1/tokenizer.py      Turkish tokenizer/normalizer (design notes in the docstring)
a1/validate.py       Part 1 checks: quotas, type shares, 20-150 turns, consent, bonus
a1/assign.py         Part 2: pilot (50), full-group subset (100), rotated pairs
a1/annotate.py       Part 2: terminal labelling tool for humans (never suggests labels)
a1/merge_labels.py   Part 2: ann1/ann2/gold/gold_source into turns.csv, adjudication list
a1/agreement.py      Part 2: Cohen (per pair, overall), Fleiss, confusion matrix
a1/split.py          Part 3: one dialogue-level 70/10/20 split, seed 442
a1/ngram.py          Part 3: Naive Bayes (add-k), class-conditional bigram LMs
a1/run_ngram.py      Part 3: dev tuning, test scores, perplexity table, OOV analysis
a1/softmax.py        Part 4: softmax regression in NumPy (GD + L2)
a1/run_fasttext.py   Part 4: own/pretrained vectors, Model C, Model D, neighbours
a1/evaluate.py       Part 5: results table, baseline, per-type scores, figure
a1/label_quality.py  Part 5: ann1 vs ann2 vs gold training labels; agreed vs adjudicated
a1/error_analysis.py Part 5: 20 errors for manual categorisation
a1/run_all.py        reproduces every number in the report
tools/transcribe_offline.py  offline Whisper draft + speaker guess + review page (Part 1)
tools/review_template.html   browser page to correct drafts by ear, add marks, export CSV
tools/youtube_to_turns.py    published interview: audio download, source row, draft
tools/member_files.py        per-member CSVs (add/check/zip) and group merge
tools/                       WhatsApp import, pool preparation, downloads, submission zip
tests/               synthetic smoke test (toy data, never part of the corpus)
```

## Setup

Windows: run `setup_windows.bat` in the project root. It installs everything under
`D:\ceng442` (Python 3.11, venv, pip cache, vectors, fastText work files). Then:

```bat
D:\ceng442\venv\Scripts\activate
cd code
```

Linux/macOS: `python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`

Check the installation (about 20 s, synthetic data only):

```bash
python tests/smoke_test.py
```

## One-time steps (run once, in this order; they write files that must then stay fixed)

All commands run from `code/`. Paths use `D:/ceng442`; change them if you used another root.

```bash
# Part 1: check the corpus after each new dialogue
python -m a1.validate --data ../data --out ../results

# Part 2: create annotation sheets (member ids = collected_by values)
python -m a1.assign --data ../data --members M1 M2 M3 M4 --out ../annotation
# each member labels the pilot first (guideline v1)
python -m a1.annotate --sheet ../annotation/M1/sheet.csv --task pilot
# -> after the pilot discussion: guideline v2, then the full and double tasks
python -m a1.annotate --sheet ../annotation/M1/sheet.csv
# collect the labels; this writes annotation/to_adjudicate.csv for disagreements
python -m a1.merge_labels --data ../data --ann ../annotation
# fill the gold column together, save it as annotation/adjudication.csv, then run again
python -m a1.merge_labels --data ../data --ann ../annotation

# Part 3: fix the split ONCE (the split column is written into data/turns.csv)
python -m a1.split --data ../data --out ../results

# Part 4: unlabelled pool and pretrained vectors (optional downloads)
python tools/download.py subtitles --max-lines 3000000
python tools/prepare_pool.py D:/ceng442/pool_raw --out D:/ceng442/pool_clean.txt
python tools/download.py vectors          # cc.tr.300.bin (needs ~8 GB of RAM to load)
```

## Reproduce every number in the report

```bash
python -m a1.run_all --data ../data --ann ../annotation --out ../results \
    --pool D:/ceng442/pool_clean.txt --work D:/ceng442/ft_work \
    --pretrained D:/ceng442/vectors/cc.tr.300.bin
```

Each step can also run on its own (`python -m a1.<step> --help`). Outputs:

| file | report section |
|---|---|
| results/corpus_stats.md | Part 1 tables, bonus |
| results/agreement.md | Cohen per pair and overall, Fleiss (subset and pilot), confusion matrix |
| results/split.md | split sizes per type |
| results/ngram.md | Models A and B, k/λ grids, perplexity 3×3, OOV rate and inflection candidates |
| results/fasttext.md | Models C and D, neighbours, subwords on vs off |
| results/evaluation.md | main results table, per-type macro-F1, best model's confusion matrix |
| results/label_quality.md | ann1 / ann2 / gold training labels, agreed vs adjudicated test turns |
| results/errors_to_categorise.csv → error_analysis.md | 20 errors; fill `category`, then re-run `python -m a1.error_analysis` |
| results/*.json, results/predictions/*.json | exact values and test predictions of each model |

Reproducibility: the split, error sampling and annotation assignment use seed 442. fastText
runs with `thread=1` (and `seed`, where the build supports it), so training is deterministic.
Trained vector models are cached in `--work`; pass `--retrain` to rebuild them.

Without the pretrained vectors (about 7 GB), leave out `--pretrained`. The `C_pretrained` row
is then skipped. If RAM is short, use the text vectors instead
(`tools/download.py vectors --vec`, then `--pretrained D:/ceng442/vectors/cc.tr.300.vec.gz`).
They have no subword information, so OOV words get no vector.

## Notes

- fastText 0.9.x can stop with "Encountered NaN" on very small vocabularies or with a high
  learning rate. Such grid points are recorded as `diverged` and skipped.
- `FastText.predict` fails with NumPy 2. The code calls `multilinePredict` directly.
- Labels are human only: `annotate.py` never shows a suggestion, and no model output is ever
  written into the label columns.
