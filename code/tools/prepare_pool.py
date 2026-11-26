"""Build the unlabelled pool for fastText (Part 4) from subtitle / transcript files.

    python tools/prepare_pool.py D:/ceng442/pool_raw --out D:/ceng442/pool_clean.txt [--max-lines 3000000]

Reads every .txt, .srt, .vtt (optionally .gz) file under the folder, removes subtitle
numbers, timestamps and HTML/ASS tags, drops exact duplicate lines, tokenises each line with
the same tokenizer as the classifiers, and writes one utterance per line.  Prints the size
and the sources, which the report must state.
"""
from __future__ import annotations

import argparse
import gzip
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from a1.tokenizer import tokenize  # noqa: E402

TIME = re.compile(r"^\d{1,2}:\d{2}:\d{2}[,.]\d{3}\s*-->")
TAG = re.compile(r"<[^>]{1,40}>|\{[^}]{1,40}\}")


def lines_of(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip().lstrip("\ufeff")
            if not line or line.isdigit() or TIME.match(line) or line.startswith("WEBVTT"):
                continue
            line = TAG.sub("", line).lstrip("-– ").strip()
            if line:
                yield line


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-lines", type=int, default=0, help="stop after this many output lines (0 = all)")
    ap.add_argument("--min-tokens", type=int, default=2)
    args = ap.parse_args(argv)

    files = sorted(p for p in Path(args.folder).rglob("*")
                   if p.is_file() and p.name.lower().endswith((".txt", ".srt", ".vtt", ".txt.gz", ".srt.gz", ".gz")))
    if not files:
        sys.exit("no .txt/.srt/.vtt files found")
    seen = set()
    n_lines = n_tok = 0
    per_file = Counter()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for p in files:
            for line in lines_of(p):
                h = hash(line)
                if h in seen:
                    continue
                seen.add(h)
                toks = tokenize(line)
                if len(toks) < args.min_tokens:
                    continue
                out.write(" ".join(toks) + "\n")
                n_lines += 1
                n_tok += len(toks)
                per_file[p.name] += 1
                if args.max_lines and n_lines >= args.max_lines:
                    break
            if args.max_lines and n_lines >= args.max_lines:
                break
    print(f"pool: {n_lines:,} lines, {n_tok:,} tokens from {len(per_file)} files -> {args.out}")
    for name, c in per_file.most_common(20):
        print(f"  {c:>9,}  {name}")


if __name__ == "__main__":
    main()
