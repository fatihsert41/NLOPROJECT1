"""Rough speaker GUESS for a transcription draft (NumPy only, no model, no download).

Each speech chunk gets a voice signature: mean/std of 13 MFCCs plus the median pitch
(F0).  The chunks are clustered with k-means into the given number of speakers.
This works well when the voices differ clearly (e.g. a man and a woman, or a phone voice
vs a voice in the room) and poorly for similar voices or very short chunks.  It is only a
starting point: every speaker code is checked by ear in the review page.
"""
from __future__ import annotations

import numpy as np

SR = 16000


def _mel_filterbank(n_fft=512, n_mels=26, sr=SR, fmin=60, fmax=7600):
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(1, n_mels + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        for k in range(l, c):
            fb[i - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, r):
            fb[i - 1, k] = (r - k) / max(1, r - c)
    return fb


_FB = _mel_filterbank()
_DCT = np.cos(np.pi / 26 * (np.arange(26) + 0.5)[None, :] * np.arange(13)[:, None])


def _frames(x, size=400, hop=160):
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    n = 1 + (len(x) - size) // hop
    idx = np.arange(size)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def signature(x: np.ndarray) -> np.ndarray | None:
    """Voice signature of a mono 16 kHz chunk (None if almost silent)."""
    fr = _frames(x.astype(np.float64))
    energy = (fr ** 2).mean(axis=1)
    if energy.max() <= 1e-9:
        return None
    voiced = fr[energy > 0.1 * energy.max()]
    if len(voiced) < 3:
        voiced = fr
    win = voiced * np.hamming(voiced.shape[1])
    spec = np.abs(np.fft.rfft(win, 512)) ** 2
    mfcc = (np.log(spec @ _FB.T + 1e-10)) @ _DCT.T
    # Pitch by autocorrelation (70-400 Hz).
    f0s = []
    for f in win[:: max(1, len(win) // 40)]:
        f = f - f.mean()
        ac = np.correlate(f, f, "full")[len(f) - 1:]
        lo, hi = SR // 400, SR // 70
        if ac[0] <= 0 or hi >= len(ac):
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.3:
            f0s.append(SR / lag)
    f0 = np.median(f0s) if f0s else 0.0
    return np.concatenate([mfcc[:, 1:].mean(0), mfcc[:, 1:].std(0), [np.log(f0 + 1) * 8]])


def kmeans(X: np.ndarray, k: int, seed: int = 442, iters: int = 100, restarts: int = 10):
    rng = np.random.default_rng(seed)
    best = (np.inf, None)
    for _ in range(restarts):
        C = X[rng.choice(len(X), k, replace=False)]
        for _ in range(iters):
            d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
            lab = d.argmin(1)
            newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((X - C[lab]) ** 2).sum()
        if inertia < best[0]:
            best = (inertia, lab)
    return best[1]


def silhouette(X: np.ndarray, lab: np.ndarray) -> float:
    D = np.sqrt(((X[:, None, :] - X[None]) ** 2).sum(-1))
    ks = np.unique(lab)
    if len(ks) < 2:
        return -1.0
    s = []
    for i in range(len(X)):
        same = lab == lab[i]
        a = D[i, same].sum() / max(1, same.sum() - 1)
        b = min(D[i, lab == k].mean() for k in ks if k != lab[i])
        s.append((b - a) / max(a, b, 1e-9))
    return float(np.mean(s))


def guess_speakers(audio: np.ndarray, spans: list[tuple[float, float]], n: int) -> list[int]:
    """Cluster time spans (seconds) into n speakers (n <= 0: estimate n). Returns 1-based numbers,
    numbered in order of first appearance (the first voice is S1)."""
    if n == 1 or len(spans) < max(n, 2):
        return [1] * len(spans)
    feats, ok = [], []
    for s, e in spans:
        sig = signature(audio[int(s * SR): max(int(e * SR), int(s * SR) + 400)])
        ok.append(sig is not None)
        feats.append(sig if sig is not None else None)
    good = [f for f in feats if f is not None]
    if len(good) < max(n, 2):
        return [1] * len(spans)
    X = np.array(good)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    if n <= 0:  # estimate the number of speakers (2-5) by the silhouette score
        n = max(range(2, min(5, len(X) - 1) + 1), key=lambda k: silhouette(X, kmeans(X, k)))
    lab_good = iter(kmeans(X, n))
    labels, last = [], 0
    for o in ok:
        last = next(lab_good) if o else last
        labels.append(last)
    order = {}
    for l in labels:
        order.setdefault(l, len(order) + 1)
    return [order[l] for l in labels]
