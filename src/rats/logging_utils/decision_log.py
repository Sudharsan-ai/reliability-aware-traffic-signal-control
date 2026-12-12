"""M7 - Logging and evaluation. One row per decision cycle; metrics computed from the rows."""
import csv, os
import numpy as np


class DecisionLog:
    def __init__(self):
        self.rows = []

    def add(self, row):
        self.rows.append(row)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not self.rows:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0].keys()))
            w.writeheader(); w.writerows(self.rows)


def recovery_time(rows):
    """Seconds from the last degraded cycle until mode is NORMAL again (0 if never left NORMAL)."""
    deg = [r["tick"] for r in rows if r["degraded"]]
    if not deg:
        return 0.0
    end = deg[-1] + 1
    for r in rows:
        if r["tick"] >= end and r["mode"] == "NORMAL":
            return float(r["tick"] - end)
    return float(rows[-1]["tick"] - end + 1)


def summarise(rows, sim_p, sim_b, label=""):
    T = len(rows)
    lat = np.array([r["latency_ms"] for r in rows])
    out = {"scenario": label}
    for tag, sim, valid_key in (("baseline", sim_b, "valid_b"), ("rats", sim_p, "valid_p")):
        m = sim.metrics(T)
        out[f"{tag}_avg_wait_s"] = m["avg_wait"]
        out[f"{tag}_avg_queue"] = m["avg_queue"]
        out[f"{tag}_throughput_vph"] = m["throughput"]
        out[f"{tag}_continuity_pct"] = 100.0 * np.mean([r[valid_key] for r in rows])
    out["fallback_rate_pct"] = 100.0 * np.mean([r["mode"] != "NORMAL" for r in rows])
    out["recovery_s"] = recovery_time(rows)
    out["decision_latency_ms"] = float(lat.mean())
    return out
