"""Part 4: fastText vectors + softmax regression (Model C) and supervised fastText (Model D).

    python -m a1.run_fasttext --data ../data --out ../results \
        --pool D:/ceng442/pool_clean.txt --work D:/ceng442/ft_work \
        [--pretrained D:/ceng442/vectors/cc.tr.300.bin]

Steps
1. Unsupervised skip-gram vectors on (pool + training turns), once with subwords
   (minn=3, maxn=6) and once without (maxn=0).  Dev/test turns are NOT used.
2. Model C: turn = average of its word vectors -> softmax regression (NumPy, GD, L2);
   L2 and the stopping epoch chosen on dev.  Runs: own vectors, own vectors without
   subwords, published pretrained vectors (if --pretrained is given).
3. Model D: fastText supervised classifier, wordNgrams 1 and 2; lr and epoch tuned on dev.
4. Analysis: nearest neighbours of sentiment words, of OOV test words, subwords on vs off.

Everything runs with thread=1 and a fixed seed so the numbers are reproducible.
"""
from __future__ import annotations

import argparse
import gzip
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .common import LABELS, md_table, write_json, write_text
from .dataset import load, save_predictions
from .metrics import classification_report
from .softmax import SoftmaxRegression

SEED = 442
SENTIMENT_WORDS = ["güzel", "kötü", "harika", "berbat", "sevdim", "süper", "rezalet",
                   "mutlu", "üzgün", "iyi", "sinir", "teşekkürler", "maalesef", "bayıldım"]
L2_GRID = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
LR_GRID = [0.05, 0.1, 0.25, 0.5, 1.0]
EPOCH_GRID = [5, 10, 25, 50, 100]


def _ft():
    try:
        import fasttext
    except ImportError as e:
        raise SystemExit("fastText is not installed: pip install fasttext  (Windows: pip install fasttext-wheel)") from e
    fasttext.FastText.eprint = lambda *a, **k: None  # silence the deprecation warning
    return fasttext


class _QuietStderr:
    """Silence fastText's C++ progress output by redirecting file descriptor 2."""

    def __enter__(self):
        import sys
        sys.stderr.flush()
        self.saved = os.dup(2)
        self.null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 2)

    def __exit__(self, *exc):
        os.dup2(self.saved, 2)
        os.close(self.saved)
        os.close(self.null)


def _seeded(fn, **kw):
    """Call a fastText training function reproducibly and quietly.

    * seed= is passed when this fastText build accepts it; with thread=1 training is
      deterministic either way.
    * verbose=2: fastText 0.9.3 raises a spurious "Encountered NaN" in supervised mode
      when verbose < 2 (the loss is never computed); the progress output is hidden instead.
    """
    kw["verbose"] = 2
    with _QuietStderr():
        try:
            return fn(seed=SEED, **kw)
        except TypeError as e:
            if "seed" not in str(e):
                raise
            return fn(**kw)


# ---------------------------------------------------------------- vectors
class Vectors:
    """Uniform access to a fastText .bin model or a text .vec(.gz) file."""

    def __init__(self, path: str, needed: set[str] | None = None):
        self.path = str(path)
        if self.path.endswith(".bin"):
            self.model = _ft().load_model(self.path)
            self.words = set(self.model.get_words())
            self.subwords = self.model.f.getArgs().maxn > 0
            self.dim = self.model.get_dimension()
        else:
            self.model = None
            self.subwords = False
            self.table = {}
            opener = gzip.open if self.path.endswith(".gz") else open
            with opener(self.path, "rt", encoding="utf-8", errors="replace") as f:
                n, self.dim = map(int, f.readline().split())
                for line in f:
                    w, _, rest = line.rstrip().partition(" ")
                    if needed is None or w in needed:
                        self.table[w] = np.asarray(rest.split(), dtype=np.float32)
            self.words = set(self.table)

    def has(self, w):
        return w in self.words

    def vec(self, w):
        if self.model is not None:
            return self.model.get_word_vector(w)
        return self.table.get(w)

    def usable(self, w):
        return self.subwords or w in self.words

    def turn_matrix(self, docs):
        X = np.zeros((len(docs), self.dim), dtype=np.float32)
        for i, d in enumerate(docs):
            vs = [self.vec(w) for w in d if self.usable(w)]
            vs = [v for v in vs if v is not None]
            if vs:
                X[i] = np.mean(vs, axis=0)
        return X

    def neighbours(self, w, k=5):
        if self.model is not None:
            if not self.usable(w):
                return []
            return [(n, float(s)) for s, n in self.model.get_nearest_neighbors(w, k)]
        v = self.vec(w)
        if v is None:
            return []
        M = np.stack(list(self.table.values()))
        words = list(self.table)
        sims = M @ v / (np.linalg.norm(M, axis=1) * np.linalg.norm(v) + 1e-9)
        order = [i for i in np.argsort(-sims) if words[i] != w][:k]
        return [(words[i], float(sims[i])) for i in order]


def train_vectors(corpus: Path, out_bin: Path, subwords: bool, dim: int, epoch: int,
                  threads: int, retrain: bool) -> Vectors:
    if out_bin.exists() and not retrain:
        print(f"using cached vectors {out_bin}")
        return Vectors(str(out_bin))
    print(f"training skip-gram vectors (subwords={'on' if subwords else 'off'}) -> {out_bin}")
    m = _seeded(_ft().train_unsupervised, input=str(corpus), model="skipgram", dim=dim, epoch=epoch, minCount=2,
                                 minn=3 if subwords else 0, maxn=6 if subwords else 0,
                                 thread=threads)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    m.save_model(str(out_bin))
    return Vectors(str(out_bin))


# ---------------------------------------------------------------- Model C
def model_c(vectors: Vectors, tr, dv, te, labels_tr=None):
    Xtr, Xdv, Xte = (vectors.turn_matrix(s.docs) for s in (tr, dv, te))
    ytr = labels_tr or tr.labels()
    grid, best = [], None
    for l2 in L2_GRID:
        clf = SoftmaxRegression(lr=0.5, l2=l2, epochs=1000).fit(Xtr, ytr, Xdv, dv.labels())
        dev = classification_report(dv.labels(), clf.predict(Xdv))
        grid.append((l2, clf.best_epoch, dev["accuracy"], dev["macro_f1"]))
        if best is None or (dev["macro_f1"], dev["accuracy"]) > best[0]:
            best = ((dev["macro_f1"], dev["accuracy"]), clf, l2)
    (dev_f1, dev_acc), clf, l2 = best
    pred = clf.predict(Xte)
    return pred, {"l2": l2, "epochs": clf.best_epoch, "dev_macro_f1": dev_f1, "dev_accuracy": dev_acc,
                  "grid": grid, "turns_without_vector": int((np.abs(Xte).sum(axis=1) == 0).sum())}


# ---------------------------------------------------------------- Model D
def _write_sup(path: Path, docs, labels):
    with open(path, "w", encoding="utf-8") as f:
        for d, y in zip(docs, labels):
            f.write(f"__label__{y} {' '.join(d)}\n")


def ft_predict(model, docs):
    """Batch prediction through model.f.multilinePredict: the list form of
    FastText.predict, which avoids the NumPy-2 `copy=False` bug of the single-line form."""
    lines = [(" ".join(d) if d else "<empty>") + "\n" for d in docs]
    labels, _ = model.f.multilinePredict(lines, 1, 0.0, "strict")
    return [lab[0].replace("__label__", "") for lab in labels]


def model_d(work: Path, ngrams: int, tr, dv, te, labels_tr=None, quick=False, threads=1, fixed=None):
    ft = _ft()
    work.mkdir(parents=True, exist_ok=True)
    train_file = work / f"sup_train_{os.getpid()}.txt"
    _write_sup(train_file, tr.docs, labels_tr or tr.labels())
    lrs, eps = (LR_GRID[1::2], EPOCH_GRID[:3]) if quick else (LR_GRID, EPOCH_GRID)
    if fixed:
        lrs, eps = [fixed["lr"]], [fixed["epoch"]]
    grid, best = [], None
    for lr in lrs:
        for ep in eps:
            try:
                m = _seeded(ft.train_supervised, input=str(train_file), lr=lr, epoch=ep, wordNgrams=ngrams,
                            dim=100, minCount=1, loss="softmax", thread=threads)
            except RuntimeError as e:  # "Encountered NaN": learning rate too high for this data
                grid.append((lr, ep, "diverged", "diverged"))
                print(f"  lr={lr} epoch={ep}: {e}")
                continue
            dev = classification_report(dv.labels(), ft_predict(m, dv.docs))
            grid.append((lr, ep, dev["accuracy"], dev["macro_f1"]))
            if best is None or (dev["macro_f1"], dev["accuracy"]) > best[0]:
                best = ((dev["macro_f1"], dev["accuracy"]), m, lr, ep)
    train_file.unlink()
    if best is None:
        raise SystemExit(
            "fastText raised 'Encountered NaN' for every setting. This happens with fastText 0.9.x on "
            "very small vocabularies (e.g. toy data). With the real corpus it should not; if it does, "
            "try `pip install fasttext-wheel` (Windows) or another fastText build.")
    (f1, acc), m, lr, ep = best
    return ft_predict(m, te.docs), {"lr": lr, "epoch": ep, "wordNgrams": ngrams,
                                    "dev_macro_f1": f1, "dev_accuracy": acc, "grid": grid}


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--pool", help="cleaned unlabelled pool (tools/prepare_pool.py); optional but recommended")
    ap.add_argument("--work", default="../ft_work", help="where vector models are stored (put it on D:)")
    ap.add_argument("--pretrained", help="cc.tr.300.bin or cc.tr.300.vec(.gz)")
    ap.add_argument("--dim", type=int, default=100)
    ap.add_argument("--epoch", type=int, default=10)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--retrain", action="store_true", help="ignore cached vector models")
    ap.add_argument("--nn-words", nargs="*", help="5 sentiment words for the neighbour table")
    ap.add_argument("--oov-words", nargs="*", help="5 OOV test words for the neighbour table")
    ap.add_argument("--quick", action="store_true", help="small grids (smoke test only)")
    args = ap.parse_args(argv)

    ds = load(args.data)
    tr, dv, te = ds["train"], ds["dev"], ds["test"]
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    res, md = {}, ["# fastText models (Part 4)\n"]

    # 1. corpus for unsupervised vectors = pool + training turns only
    dim, epoch = (50, 5) if args.quick else (args.dim, args.epoch)
    corpus = work / "unsup_corpus.txt"
    n_pool = 0
    with open(corpus, "w", encoding="utf-8") as f:
        if args.pool:
            with open(args.pool, encoding="utf-8") as p:
                for line in p:
                    f.write(line)
                    n_pool += 1
        for d in tr.docs:
            f.write(" ".join(d) + "\n")
    n_tok = sum(len(l.split()) for l in open(corpus, encoding="utf-8"))
    md.append(f"Vector training corpus: {n_pool:,} pool lines + {len(tr.docs):,} training turns "
              f"= {n_tok:,} tokens. Skip-gram, dim {dim}, {epoch} epochs, minCount 2, "
              f"char n-grams 3-6 (subwords ON) / none (subwords OFF).\n")
    own = train_vectors(corpus, work / "own_sub.bin", True, dim, epoch, args.threads, args.retrain)
    nosub = train_vectors(corpus, work / "own_nosub.bin", False, dim, epoch, args.threads, args.retrain)

    # 2. Model C
    variants = [("C_own", own), ("C_own_nosubword", nosub)]
    if args.pretrained:
        needed = {w for s in (tr, dv, te) for d in s.docs for w in d}
        print(f"loading pretrained vectors {args.pretrained} (this can take a few minutes)")
        variants.append(("C_pretrained", Vectors(args.pretrained, needed)))
    rows = []
    for name, vec in variants:
        pred, info = model_c(vec, tr, dv, te)
        rep = classification_report(te.labels(), pred)
        save_predictions(args.out, name, te, pred, {"params": {k: v for k, v in info.items() if k != "grid"},
                                                    "dev_macro_f1": info["dev_macro_f1"]})
        res[name] = {**info, "test": rep}
        rows.append([name, info["l2"], info["epochs"], info["dev_macro_f1"], rep["accuracy"], rep["macro_f1"],
                     info["turns_without_vector"]])
    md += ["## Model C: averaged word vectors + softmax regression (NumPy)\n",
           md_table(["variant", "L2", "epochs", "dev macro-F1", "test acc", "test macro-F1",
                     "test turns with no known word"], rows)]
    if not args.pretrained:
        md.append("\n_Pretrained vectors not given (--pretrained); C_pretrained not run._\n")

    # 3. Model D
    rows = []
    for ng, name in ((1, "D_unigram"), (2, "D_bigram")):
        pred, info = model_d(work, ng, tr, dv, te, quick=args.quick, threads=args.threads)
        rep = classification_report(te.labels(), pred)
        save_predictions(args.out, name, te, pred, {"params": {k: v for k, v in info.items() if k != "grid"},
                                                    "dev_macro_f1": info["dev_macro_f1"]})
        res[name] = {**info, "test": rep}
        rows.append([name, info["lr"], info["epoch"], info["dev_macro_f1"], rep["accuracy"], rep["macro_f1"]])
        md += [f"\n### {name} dev grid\n",
               md_table(["lr", "epoch", "dev acc", "dev macro-F1"], [list(g) for g in info["grid"]])]
    md += ["\n## Model D: supervised fastText\n",
           md_table(["variant", "lr", "epoch", "dev macro-F1", "test acc", "test macro-F1"], rows)]

    # 4. Analysis
    nn_words = args.nn_words or [w for w in SENTIMENT_WORDS if own.has(w)][:5]
    md.append("\n## Nearest neighbours of sentiment words (own vectors)\n")
    rows = []
    for w in nn_words:
        a = ", ".join(f"{n} ({s:.2f})" for n, s in own.neighbours(w))
        b = ", ".join(f"{n} ({s:.2f})" for n, s in nosub.neighbours(w)) or "(no vector)"
        rows.append([w, a, b])
    md.append(md_table(["word", "subwords ON", "subwords OFF"], rows))
    res["nn_sentiment"] = rows

    test_counts = Counter(w for d in te.docs for w in d)
    oov = [w for w, _ in sorted(test_counts.items(), key=lambda x: (-x[1], x[0]))
           if not own.has(w) and w.isalpha() and len(w) >= 5]
    oov_words = args.oov_words or oov[:5]
    md.append("\n## Nearest neighbours of OOV test words (not in the vectors' vocabulary)\n")
    rows = [[w, ", ".join(f"{n} ({s:.2f})" for n, s in own.neighbours(w)) or "-",
             ", ".join(f"{n} ({s:.2f})" for n, s in nosub.neighbours(w)) or "(no vector: OOV)"]
            for w in oov_words]
    md.append(md_table(["OOV word", "subwords ON", "subwords OFF"], rows))
    md.append(f"\nOther OOV candidates: {', '.join(oov[5:30])}\n")
    res["nn_oov"] = rows
    a, b = res["C_own"]["test"], res["C_own_nosubword"]["test"]
    md.append("\n## Subwords on vs off (Model C)\n")
    md.append(md_table(["vectors", "test acc", "test macro-F1"],
                       [["subwords ON", a["accuracy"], a["macro_f1"]],
                        ["subwords OFF", b["accuracy"], b["macro_f1"]]]))
    oov_rate = lambda v: sum(c for w, c in test_counts.items() if not v.has(w)) / max(1, sum(test_counts.values()))
    md.append(f"\nTest tokens outside the vector vocabulary: {oov_rate(own):.2%}. With subwords these still get a "
              "vector from their character n-grams; without subwords they are skipped in the average.\n")

    write_json(Path(args.out) / "fasttext.json", res)
    write_text(Path(args.out) / "fasttext.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
