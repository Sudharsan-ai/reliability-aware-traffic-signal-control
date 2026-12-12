"""Orchestration: frame -> degrade -> YOLO -> traffic state -> reliability -> mode -> controllers -> sim -> log."""
import time
import numpy as np
import cv2

from .degradation.transforms import active_events, apply_events
from .traffic_state.density import zone_demand, APPROACHES
from .reliability.indicators import IndicatorBank
from .reliability.score import reliability_score, hard_rules
from .control.mode_selector import ModeSelector, NORMAL, REDUCED, FALLBACK
from .control.fallback import FallbackEstimator
from .control.signal_controller import SignalController
from .control.baseline_controller import BaselineController
from .logging_utils.decision_log import DecisionLog

VISUAL = ("brightness", "blur", "glare", "block", "drop")


class QueueSim:
    """Minimal single-intersection queue model. Same arrivals for both controllers."""
    def __init__(self, sat_flow, n=4):
        self.q, self.sat = np.zeros(n), sat_flow
        self.arrived = self.departed = 0.0
        self.q_sum = 0.0; self.q_secs = 0.0

    def step(self, arrivals, served, dt=1.0):
        self.q += arrivals; self.arrived += arrivals.sum()
        if served >= 0:
            dep = min(self.q[served], self.sat * dt)
            self.q[served] -= dep; self.departed += dep
        self.q_secs += self.q.sum() * dt          # vehicle-seconds spent waiting
        self.q_sum += self.q.mean()

    def metrics(self, T):
        return dict(avg_wait=self.q_secs / max(self.arrived, 1e-9),
                    avg_queue=self.q_sum / max(T, 1),
                    throughput=self.departed / max(T, 1) * 3600.0)


class Pipeline:
    def __init__(self, cfg, detector, events=None, total_ticks=240, clean_cache=None, arrival_gain=None):
        self.cfg, self.det, self.events, self.total = cfg, detector, events or [], total_ticks
        self.cache = clean_cache if clean_cache is not None else {}
        self.gain = arrival_gain if arrival_gain is not None else cfg["arrival_gain"]
        self.bank = IndicatorBank(cfg)
        self.sel = ModeSelector(cfg["tau_high"], cfg["tau_low"], cfg["M"])
        self.fb = FallbackEstimator(cfg["lambda"])
        self.ctl_p, self.ctl_b = SignalController(cfg), BaselineController(cfg)
        self.sim_p, self.sim_b = QueueSim(cfg["sat_flow"]), QueueSim(cfg["sat_flow"])
        self.log = DecisionLog()
        self.dets = []

    def _demand(self, dets, shape, surge):
        d, n = zone_demand(dets, shape, self.cfg["zones"], {int(k): v for k, v in self.cfg["pce"].items()})
        m = np.array([surge.get(a, 1.0) for a in APPROACHES])
        return d * m, n

    def step(self, tick, frame_clean, live_events=None):
        cfg = self.cfg
        active = live_events if live_events is not None else active_events(self.events, tick, self.total)
        frame, surge = apply_events(frame_clean, active)
        t = float(tick)

        # --- perception (reference = clean frame; perceived = possibly degraded frame) ---
        t0 = time.perf_counter()
        if tick not in self.cache:
            self.cache[tick] = self.det.detect(frame_clean)
        ref_dets = self.cache[tick]
        visual = any(e["type"] in VISUAL for e in active)
        if frame is None:
            dets = []
        elif not visual:
            dets = ref_dets
        else:
            dets = self.det.detect(frame)
        det_ms = (time.perf_counter() - t0) * 1000
        self.dets = dets
        shape = frame_clean.shape
        ref_d, _ = self._demand(ref_dets, shape, surge)
        d, n = self._demand(dets, shape, surge)

        # --- RATS decision layer (timed) ---
        t1 = time.perf_counter()
        s, flag, gap = self.bank.compute(t, frame, dets, d.sum())
        R = reliability_score(s, cfg["weights"]) if frame is not None else 0.0
        rules = hard_rules(gap, flag, cfg["T_out"])
        mode, cause = self.sel.update(tick, R, rules)
        self.fb.update(t, d, mode == NORMAL and frame is not None)
        d_hat = self.fb.estimate(t)
        wait_term = cfg["wait_gain"] * self.ctl_p.wait     # approach waiting time (used when vision is not trusted)
        if mode == NORMAL:
            d_eff = d
        elif mode == REDUCED:
            d_eff = R * d + (1 - R) * d_hat + wait_term
        else:
            d_eff = d_hat + wait_term
        served_p, why = self.ctl_p.step(d_eff)
        lat_ms = (time.perf_counter() - t1) * 1000

        # --- baseline decision on the same perception ---
        served_b, _ = self.ctl_b.decide(d, frame is not None)

        # --- same arrivals for both ---
        arr = self.gain * ref_d
        self.sim_p.step(arr, served_p); self.sim_b.step(arr, served_b)

        row = dict(tick=tick, valid_frame=int(frame is not None), degraded=int(any(e["type"] in VISUAL for e in active)),
                   R=round(R, 3), mode=mode, cause=cause, **{f"s_{k}": round(v, 3) for k, v in s.items()},
                   **{f"d_{a}": round(float(x), 2) for a, x in zip(APPROACHES, d)},
                   **{f"deff_{a}": round(float(x), 2) for a, x in zip(APPROACHES, d_eff)},
                   **{f"ref_{a}": round(float(x), 2) for a, x in zip(APPROACHES, ref_d)},
                   green_rats=APPROACHES[self.ctl_p.phase] if served_p >= 0 else "-",
                   green_base=APPROACHES[self.ctl_b.phase] if served_b >= 0 else "-",
                   queue_rats=round(float(self.sim_p.q.sum()), 2), queue_base=round(float(self.sim_b.q.sum()), 2),
                   valid_p=1, valid_b=int(frame is not None), latency_ms=round(lat_ms, 3), detect_ms=round(det_ms, 1))
        self.log.add(row)
        return row, frame, active


MODE_COL = {NORMAL: (60, 180, 60), REDUCED: (0, 170, 255), FALLBACK: (50, 50, 230)}


def render(pipe, row, frame_shown, active):
    """Overlay used by the live demo."""
    img = frame_shown.copy() if frame_shown is not None else np.zeros((360, 640, 3), np.uint8)
    h, w = img.shape[:2]
    if frame_shown is None:
        cv2.putText(img, "NO SIGNAL", (w // 2 - 110, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 60, 255), 3)
    for (x1, y1, x2, y2, c, k) in pipe.dets:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 1)
    for a, (zx1, zy1, zx2, zy2) in pipe.cfg["zones"].items():
        cv2.rectangle(img, (int(zx1 * w), int(zy1 * h)), (int(zx2 * w) - 1, int(zy2 * h) - 1), (255, 255, 255), 1)
        cv2.putText(img, f"{a}:{row['d_' + a]:.0f}", (int(zx1 * w) + 6, int(zy1 * h) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    col = MODE_COL[row["mode"]]
    cv2.rectangle(img, (0, h - 56), (w, h), (20, 20, 20), -1)
    cv2.putText(img, f"MODE {row['mode']}  R={row['R']:.2f}", (8, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
    cv2.rectangle(img, (260, h - 46), (260 + int(200 * row["R"]), h - 30), col, -1)
    cv2.rectangle(img, (260, h - 46), (460, h - 30), (200, 200, 200), 1)
    cv2.putText(img, f"RATS green:{row['green_rats']} q={row['queue_rats']:.1f}", (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, f"BASELINE green:{row['green_base']} q={row['queue_base']:.1f}", (300, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, "keys: d dark  b blur  g glare  o block  x disconnect  n normal  q quit", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    return img
