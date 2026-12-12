"""Last-reliable-state store and decaying fallback estimate d_hat (Section 3.2)."""
import numpy as np


class FallbackEstimator:
    def __init__(self, lam, n=4):
        self.lam = lam
        self.d_last = np.zeros(n); self.t_r = 0
        self.mean = np.zeros(n); self.k = 0

    def update(self, t, d, mode_is_normal):
        if mode_is_normal:                 # only reliable cycles feed the memory
            self.d_last = d.copy(); self.t_r = t
            self.k += 1; self.mean += (d - self.mean) / self.k

    def estimate(self, t):
        decay = self.lam ** max(t - self.t_r, 0)
        return decay * self.d_last + (1 - decay) * self.mean
