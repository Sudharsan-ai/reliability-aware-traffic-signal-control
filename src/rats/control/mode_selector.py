"""M5 - Operating-mode selection with hysteresis (Table 3)."""
NORMAL, REDUCED, FALLBACK = "NORMAL", "REDUCED", "FALLBACK"


class ModeSelector:
    def __init__(self, tau_high, tau_low, M):
        self.th, self.tl, self.M = tau_high, tau_low, M
        self.mode, self.ok_streak = NORMAL, 0
        self.switches = []        # (tick, old, new, cause)

    def update(self, tick, R, rules):
        if rules["force_fallback"]:
            raw, cause = FALLBACK, "camera timeout (T_out)"
        elif R < self.tl:
            raw, cause = FALLBACK, f"R={R:.2f} < tau_low"
        elif R < self.th:
            raw, cause = REDUCED, f"R={R:.2f} < tau_high"
        else:
            raw, cause = NORMAL, "reliable"
        if raw == NORMAL and rules["no_normal"]:
            raw, cause = REDUCED, "count-anomaly hard rule"

        new = self.mode
        if raw != NORMAL:
            new = raw; self.ok_streak = 0                   # downgrade immediately
        else:
            self.ok_streak += 1
            if self.mode == NORMAL or self.ok_streak >= self.M:   # upgrade only after M good cycles
                new = NORMAL
            else:
                cause = f"hysteresis {self.ok_streak}/{self.M}"
        if new != self.mode:
            self.switches.append((tick, self.mode, new, cause))
        self.mode = new
        return self.mode, cause
