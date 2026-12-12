"""M6 - Signal controller: phase + green selection under G_min/G_max, starvation guard (W_max) and GDC."""
import numpy as np


class SignalController:
    def __init__(self, cfg, use_wmax=True, n=4):
        self.c, self.n, self.use_wmax = cfg, n, use_wmax
        self.phase, self.green_left, self.clear_left = 0, 0, 0
        self.wait = np.zeros(n)        # seconds since each approach last had green
        self.gdc = np.zeros(n)         # Green Denial Counter
        self.greens = []               # durations of every green granted (for bound checks)
        self.started = False

    def _select(self, d):
        c = self.c
        score = d + c["gdc_gain"] * self.gdc
        score = score + 1e-3 * ((np.arange(self.n) - self.phase) % self.n == 1)   # rotation tie-break
        sel = int(np.argmax(score))
        why = "demand+GDC"
        if self.use_wmax and self.wait.max() > c["W_max"]:
            sel, why = int(np.argmax(self.wait)), "starvation guard (W_max)"
        return sel, why

    def _start_green(self, d):
        c = self.c
        sel, why = self._select(d)
        for i in range(self.n):
            if i != sel and d[i] >= 0.5:
                self.gdc[i] += 1
        self.gdc[sel] = 0
        g = float(np.clip(c["G_min"] + c["alpha_green"] * d[sel], c["G_min"], c["G_max"]))
        self.clear_left = 0 if (sel == self.phase and self.started) else c["yellow"]
        self.phase, self.green_left, self.started = sel, int(round(g)), True
        self.greens.append(self.green_left)
        return why

    def step(self, d_eff, dt=1):
        """One decision cycle. Returns (index being served or -1 during clearance, reason)."""
        d = np.asarray(d_eff, float)
        why = ""
        if self.green_left <= 0 and self.clear_left <= 0:
            why = self._start_green(d)
        self.wait += dt
        if self.clear_left > 0:
            self.clear_left -= 1
            return -1, why or "clearance"
        self.green_left -= 1
        self.wait[self.phase] = 0
        return self.phase, why
