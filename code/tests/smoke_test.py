"""End-to-end smoke test of the whole pipeline on the SYNTHETIC fixture.

    cd code
    python tests/smoke_test.py [--skip-fasttext]

It only proves that the code runs; the numbers it prints mean nothing.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "tests"))
import make_synthetic  # noqa: E402


def run(*args):
    print("\n$ python", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=CODE, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fasttext", action="store_true")
    a = ap.parse_args()
    base = CODE / "tests" / "_synthetic"
    shutil.rmtree(base, ignore_errors=True)
    make_synthetic.main(["--out", str(base)])
    data, ann, res = base / "data", base / "annotation", base / "results"
    members = ["M1", "M2", "M3", "M4"]

    run("-m", "a1.validate", "--data", str(data), "--out", str(res))
    run("-m", "a1.assign", "--data", str(data), "--members", *members, "--out", str(ann))
    make_synthetic.fill_sheets(ann, base / "truth_SYNTHETIC.csv",
                               {"M1": 0.10, "M2": 0.15, "M3": 0.20, "M4": 0.12})
    run("-m", "a1.merge_labels", "--data", str(data), "--ann", str(ann))
    make_synthetic.fill_adjudication(ann, base / "truth_SYNTHETIC.csv")
    run("-m", "a1.merge_labels", "--data", str(data), "--ann", str(ann))
    run("-m", "a1.agreement", "--data", str(data), "--ann", str(ann), "--out", str(res))
    run("-m", "a1.split", "--data", str(data), "--out", str(res))
    run("-m", "a1.run_ngram", "--data", str(data), "--out", str(res))
    if not a.skip_fasttext:
        pool = base / "pool"
        pool.mkdir(exist_ok=True)
        shutil.copy(base / "pool_SYNTHETIC.txt", pool / "pool.txt")
        run("tools/prepare_pool.py", str(pool), "--out", str(base / "pool_clean.txt"))
        run("-m", "a1.run_fasttext", "--data", str(data), "--out", str(res),
            "--pool", str(base / "pool_clean.txt"), "--work", str(base / "ft_work"), "--quick")
    run("-m", "a1.evaluate", "--data", str(data), "--out", str(res))
    run("-m", "a1.label_quality", "--data", str(data), "--out", str(res),
        "--work", str(base / "ft_work"), *(["--skip-fasttext"] if a.skip_fasttext else ["--quick"]))
    run("-m", "a1.error_analysis", "--data", str(data), "--out", str(res))
    print(f"\nSMOKE TEST PASSED. Outputs in {res}")


if __name__ == "__main__":
    main()
