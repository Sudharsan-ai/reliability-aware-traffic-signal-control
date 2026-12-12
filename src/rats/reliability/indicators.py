"""Six reliability indicators, each normalised to [0,1] (1 = fully trustworthy). Table 2 of the report."""
import cv2, numpy as np
from collections import deque


def _clip(x):
    return float(np.clip(x, 0.0, 1.0))

def _iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class IndicatorBank:
    def __init__(self, cfg):
        self.c = cfg["indicators"]
        self.prev_boxes = None
        self.counts = deque(maxlen=self.c["anomaly_window"])
        self.demand_ema = None
        self.last_valid_t = 0.0

    def compute(self, t, frame, dets, demand_total):
        """frame=None -> camera unavailable. Returns (dict of s_k, anomaly_flag)."""
        c = self.c
        if frame is None:
            gap = t - self.last_valid_t
            return dict(confidence=0, stability=0, anomaly=0, quality=0, temporal=0, availability=0), False, gap
        gap = t - self.last_valid_t
        self.last_valid_t = t
        s = {}

        # 1 YOLO confidence: mean conf of boxes above min score, penalised by low-conf fraction
        confs = np.array([d[4] for d in dets]) if dets else np.array([])
        good = confs[confs >= c["min_score"]]
        if len(good):
            frac_low = float(np.mean(confs < 0.4))
            s["confidence"] = _clip((good.mean() - c["conf_lo"]) / (c["conf_hi"] - c["conf_lo"]) * (1 - 0.5 * frac_low))
        else:
            s["confidence"] = 0.4        # empty scene is ambiguous: neutral-low

        # 2 Detection stability: matched fraction of boxes vs previous cycle (IoU or centre distance)
        h, w = frame.shape[:2]; diag = (h * h + w * w) ** 0.5
        boxes = [d[:4] for d in dets]
        if self.prev_boxes is None or (not boxes and not self.prev_boxes):
            s["stability"] = 1.0 if self.prev_boxes is not None else 0.8
        else:
            used, matched = set(), 0
            for b in boxes:
                for j, p in enumerate(self.prev_boxes):
                    if j in used:
                        continue
                    dist = np.hypot((b[0] + b[2] - p[0] - p[2]) / 2, (b[1] + b[3] - p[1] - p[3]) / 2) / diag
                    if _iou(b, p) >= c["match_iou"] or dist < c["match_dist"]:
                        used.add(j); matched += 1; break
            s["stability"] = _clip(matched / max(len(boxes), len(self.prev_boxes), 1) / c["stab_ref"])
        self.prev_boxes = boxes

        # 3 Count anomaly: current count vs recent median
        n = len(dets); flag = False
        if len(self.counts) >= 3:
            med = float(np.median(self.counts))
            dev = abs(n - med) / max(med, 3.0)
            flag = dev > c["anomaly_flag"] and abs(n - med) >= c["anomaly_min_abs"]
            s["anomaly"] = _clip(1 - dev / (2 * c["anomaly_flag"]))
        else:
            s["anomaly"] = 1.0
        self.counts.append(n)

        # 4 Image quality: brightness window, Laplacian-variance sharpness, saturated (glare) pixels
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_b = float(gray.mean()); lo, hi = c["bright_ok"]
        sb = 1.0 if lo <= mean_b <= hi else (_clip(mean_b / lo) if mean_b < lo else _clip((255 - mean_b) / (255 - hi)))
        sharp = _clip(cv2.Laplacian(gray, cv2.CV_64F).var() / c["blur_ref"])
        sat = float((gray > 245).mean())
        dark = float((gray < 15).mean())          # large black area = obstruction / covered lens
        s["quality"] = _clip(min(sb, sharp) * (1 - min(1.0, sat * 6)) * (1 - min(1.0, dark * 3)))

        # 5 Temporal consistency: current demand vs its recent history
        if self.demand_ema is None:
            s["temporal"] = 1.0; self.demand_ema = demand_total
        else:
            dev = abs(demand_total - self.demand_ema) / max(self.demand_ema, 5.0)
            s["temporal"] = _clip(1 - dev)
            self.demand_ema = (1 - c["temporal_alpha"]) * self.demand_ema + c["temporal_alpha"] * demand_total

        # 6 Camera availability: frame arrived on time
        s["availability"] = 1.0
        return s, flag, gap
