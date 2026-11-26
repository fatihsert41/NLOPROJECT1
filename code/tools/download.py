"""Download helpers (run on your own computer; files go to D:\\ceng442 by default on Windows).

    python tools/download.py vectors            # cc.tr.300.bin.gz -> unpack -> cc.tr.300.bin (~7 GB)
    python tools/download.py vectors --vec      # cc.tr.300.vec.gz (~1.2 GB, text, no subwords)
    python tools/download.py subtitles --max-lines 3000000
                                                # first N lines of OPUS OpenSubtitles (Turkish)

Pretrained vectors: Grave et al. 2018, "Learning Word Vectors for 157 Languages",
https://fasttext.cc/docs/en/crawl-vectors.html  (the only pretrained model the rules allow).
Subtitles: OPUS OpenSubtitles v2018 (Lison & Tiedemann 2016), https://opus.nlpl.eu/OpenSubtitles/
If a link has moved, download the file from those pages by hand into the same folder.
"""
from __future__ import annotations

import argparse
import gzip
import os
import shutil
import sys
import urllib.request
from pathlib import Path

VEC_BIN = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.tr.300.bin.gz"
VEC_TXT = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.tr.300.vec.gz"
SUBS = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/mono/tr.txt.gz"


def default_root() -> Path:
    env = os.environ.get("CENG442_HOME")
    if env:
        return Path(env)
    return Path("D:/ceng442") if os.name == "nt" else Path.home() / "ceng442"


def fetch(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"already there: {dest}")
        return
    print(f"downloading {url}\n  -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 2**20:,.0f} / {total / 2**20:,.0f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["vectors", "subtitles"])
    ap.add_argument("--root", type=Path, default=default_root())
    ap.add_argument("--vec", action="store_true", help="text .vec instead of .bin")
    ap.add_argument("--max-lines", type=int, default=3_000_000)
    args = ap.parse_args(argv)

    if args.what == "vectors":
        url = VEC_TXT if args.vec else VEC_BIN
        gz = args.root / "vectors" / Path(url).name
        fetch(url, gz)
        if not args.vec:
            out = gz.with_suffix("")  # .bin
            if not out.exists():
                print(f"unpacking -> {out}")
                with gzip.open(gz, "rb") as fi, open(out, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 24)
            print(f"done. Use: --pretrained {out}")
        else:
            print(f"done. Use: --pretrained {gz}")
    else:
        out = args.root / "pool_raw" / "opensubtitles_tr.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"streaming the first {args.max_lines:,} lines of {SUBS}\n  -> {out}")
        n = 0
        with urllib.request.urlopen(SUBS) as r, gzip.open(r, "rt", encoding="utf-8", errors="replace") as fi, \
                open(out, "w", encoding="utf-8") as fo:
            for line in fi:
                fo.write(line)
                n += 1
                if n % 100_000 == 0:
                    print(f"\r  {n:,} lines", end="", flush=True)
                if n >= args.max_lines:
                    break
        print(f"\ndone: {n:,} lines. Next: python tools/prepare_pool.py {out.parent} --out {args.root / 'pool_clean.txt'}")


if __name__ == "__main__":
    sys.exit(main())
