"""Multinomial logistic (softmax) regression in NumPy, full-batch gradient descent + L2.

Loss = mean cross-entropy + (l2 / 2) * ||W||^2   (bias not regularised)
grad_W = X^T (P - Y) / n + l2 * W,   grad_b = mean(P - Y)
"""
from __future__ import annotations

import numpy as np

from .common import LABELS


class SoftmaxRegression:
    def __init__(self, lr: float = 0.5, l2: float = 1e-3, epochs: int = 500, seed: int = 442):
        self.lr, self.l2, self.epochs, self.seed = lr, l2, epochs, seed

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: list[str], X_dev=None, y_dev=None, eval_every: int = 25):
        """If dev data is given, the weights from the epoch with the best dev macro-F1 are kept
        (early stopping); the chosen epoch is stored in self.best_epoch."""
        from .metrics import classification_report
        self.classes = LABELS
        idx = {c: i for i, c in enumerate(self.classes)}
        n, d = X.shape
        # Standardise with training statistics.
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-8
        Xs = (X - self.mu) / self.sd
        Y = np.zeros((n, len(self.classes)))
        Y[np.arange(n), [idx[c] for c in y]] = 1
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0, 0.01, (d, len(self.classes)))
        self.b = np.zeros(len(self.classes))
        self.history = []
        best = (-1.0, None)
        for ep in range(1, self.epochs + 1):
            P = self._softmax(Xs @ self.W + self.b)
            G = P - Y
            self.W -= self.lr * (Xs.T @ G / n + self.l2 * self.W)
            self.b -= self.lr * G.mean(axis=0)
            if X_dev is not None and (ep % eval_every == 0 or ep == self.epochs):
                loss = -np.mean(np.log(P[Y == 1] + 1e-12)) + self.l2 / 2 * np.sum(self.W ** 2)
                f1 = classification_report(y_dev, self.predict(X_dev))["macro_f1"]
                self.history.append((ep, float(loss), f1))
                if f1 > best[0]:
                    best = (f1, (self.W.copy(), self.b.copy(), ep))
        if best[1] is not None:
            self.W, self.b, self.best_epoch = best[1]
        else:
            self.best_epoch = self.epochs
        return self

    def predict_proba(self, X):
        return self._softmax(((X - self.mu) / self.sd) @ self.W + self.b)

    def predict(self, X):
        return [self.classes[i] for i in self.predict_proba(X).argmax(axis=1)]
