"""Suggest tau_high / tau_low from a VALIDATION video (keep it separate from test videos).
Runs the clean video and mild degradations, then reports R(t) percentiles.
  python scripts/tune_thresholds.py --video data/validation/val.mp4"""
import argparse, numpy as np
from common import add_common_args, setup, get_frames
from rats.pipeline import Pipeline

def run(cfg, det, frames, events, cache):
    p = Pipeline(cfg, det, events, len(frames), clean_cache=cache)
    for i, f in enumerate(frames): p.step(i, f)
    return np.array([r["R"] for r in p.log.rows[10:]])      # skip warm-up

def main():
    a = add_common_args(argparse.ArgumentParser()).parse_args()
    cfg, det, mode = setup(a); frames = get_frames(a, cfg, mode); cache = {}
    full = lambda e: [dict(e, start=0.0, end=1.0)]
    clean = run(cfg, det, frames, [], cache)
    bad = np.concatenate([run(cfg, det, frames, full(e), cache) for e in (
        {"type": "brightness", "factor": 0.25}, {"type": "blur", "k": 21}, {"type": "block", "frac": 0.5})])
    th = float(np.percentile(clean, 5)); tl = float((np.percentile(bad, 95) + th) / 2)
    print(f"clean R: mean {clean.mean():.2f}, p5 {np.percentile(clean, 5):.2f} | degraded R: mean {bad.mean():.2f}, p95 {np.percentile(bad, 95):.2f}")
    print(f"suggested  tau_high = {th:.2f}   tau_low = {min(tl, th - 0.05):.2f}   (edit configs/default.yaml)")

if __name__ == "__main__":
    main()
