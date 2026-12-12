"""Run S1-S7 on identical inputs, baseline vs RATS. Writes experiments/results/{summary.csv,results.md,*.png}."""
import os, argparse, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, add_common_args, setup, get_frames
from rats.config import load_scenarios
from rats.pipeline import Pipeline
from rats.traffic_state.density import zone_demand
from rats.logging_utils.decision_log import summarise

RES = os.path.join(ROOT, "experiments", "results")
SHADE = {"NORMAL": "#c8e6c9", "REDUCED": "#ffe0b2", "FALLBACK": "#ffcdd2"}


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--quick", action="store_true", help="120 cycles instead of 240")
    ap.add_argument("--only", help="comma list, e.g. S1,S5")
    a = ap.parse_args()
    if a.quick and not a.ticks: a.ticks = 120
    cfg, det, mode = setup(a)
    scen = load_scenarios()
    names = a.only.split(",") if a.only else list(scen)
    T = cfg["ticks"]
    frames = get_frames(a, cfg, mode)
    print(f"[{mode}] {T} decision cycles per scenario, {len(names)} scenarios")

    # clean pass -> reference detections shared by every scenario + arrival-rate calibration
    cache, t0 = {}, time.time()
    pce = {int(k): v for k, v in cfg["pce"].items()}
    tot = []
    for i, f in enumerate(frames):
        cache[i] = det.detect(f)
        tot.append(zone_demand(cache[i], f.shape, cfg["zones"], pce)[0].sum())
    gain = cfg["target_utilisation"] * cfg["sat_flow"] / max(np.mean(tot), 1e-6)
    print(f"clean pass {time.time() - t0:.1f}s | mean reference demand {np.mean(tot):.1f} PCE | arrival gain {gain:.4f}")

    rows, logs = [], {}
    for nm in names:
        p = Pipeline(cfg, det, scen[nm]["events"], T, clean_cache=cache, arrival_gain=gain)
        t0 = time.time()
        for i, f in enumerate(frames):
            p.step(i, f)
        p.log.save(os.path.join(ROOT, "logs", f"{nm}.csv"))
        s = summarise(p.log.rows, p.sim_p, p.sim_b, nm); s["name"] = scen[nm]["name"]
        rows.append(s); logs[nm] = pd.DataFrame(p.log.rows)
        print(f"  {nm} {scen[nm]['name']:<24s} wait base {s['baseline_avg_wait_s']:6.1f}s  RATS {s['rats_avg_wait_s']:6.1f}s  "
              f"continuity {s['baseline_continuity_pct']:.0f}% -> {s['rats_continuity_pct']:.0f}%  fallback {s['fallback_rate_pct']:.0f}%  ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(rows).round(2)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "summary.csv"), index=False)
    with open(os.path.join(RES, "results.md"), "w") as f:
        f.write("| Scenario | Wait base (s) | Wait RATS (s) | Queue base | Queue RATS | Thr base (veh/h) | Thr RATS (veh/h) | Continuity base (%) | Continuity RATS (%) | Fallback (%) | Recovery (s) | Latency (ms) |\n|" + "---|" * 12 + "\n")
        for r in df.itertuples():
            f.write(f"| {r.scenario} {r.name} | {r.baseline_avg_wait_s} | {r.rats_avg_wait_s} | {r.baseline_avg_queue} | {r.rats_avg_queue} | "
                    f"{r.baseline_throughput_vph:.0f} | {r.rats_throughput_vph:.0f} | {r.baseline_continuity_pct:.0f} | {r.rats_continuity_pct:.0f} | "
                    f"{r.fallback_rate_pct:.0f} | {r.recovery_s:.0f} | {r.decision_latency_ms} |\n")

    # --- figure 1: waiting time / continuity per scenario ---
    fig, ax = plt.subplots(1, 2, figsize=(12, 4)); x = np.arange(len(df)); w = .38
    ax[0].bar(x - w / 2, df.baseline_avg_wait_s, w, label="Baseline (camera-dependent)", color="#9e9e9e")
    ax[0].bar(x + w / 2, df.rats_avg_wait_s, w, label="RATS (reliability-aware)", color="#1976d2")
    ax[0].set_xticks(x); ax[0].set_xticklabels(df.scenario); ax[0].set_ylabel("Average waiting time (s)"); ax[0].legend(); ax[0].set_title("Waiting time")
    ax[1].bar(x - w / 2, df.baseline_continuity_pct, w, color="#9e9e9e"); ax[1].bar(x + w / 2, df.rats_continuity_pct, w, color="#1976d2")
    ax[1].set_xticks(x); ax[1].set_xticklabels(df.scenario); ax[1].set_ylabel("Control continuity (%)"); ax[1].set_ylim(0, 105); ax[1].set_title("Control continuity")
    plt.tight_layout(); plt.savefig(os.path.join(RES, "comparison.png"), dpi=140); plt.close()

    # --- figure 2: R(t), mode shading and queues for each scenario with a fault ---
    show = [n for n in names if n != "S1"]
    fig, axes = plt.subplots(len(show), 2, figsize=(13, 2.6 * len(show)), squeeze=False)
    for r, nm in enumerate(show):
        d = logs[nm]; ax = axes[r][0]
        for m, c in SHADE.items():
            ax.fill_between(d.tick, 0, 1, where=d["mode"] == m, color=c, step="mid", alpha=.9)
        ax.plot(d.tick, d.R, color="k", lw=1.2); ax.axhline(cfg["tau_high"], ls="--", c="g", lw=.8); ax.axhline(cfg["tau_low"], ls="--", c="r", lw=.8)
        ax.set_ylim(0, 1); ax.set_ylabel(f"{nm}\nR(t)"); ax2 = axes[r][1]
        ax2.plot(d.tick, d.queue_base, c="#757575", label="Baseline"); ax2.plot(d.tick, d.queue_rats, c="#1976d2", label="RATS")
        ax2.set_ylabel("Total queue (veh)")
        if r == 0: ax.set_title("Reliability R(t) and operating mode (green/orange/red)"); ax2.set_title("Queue over time"); ax2.legend()
    axes[-1][0].set_xlabel("decision cycle"); axes[-1][1].set_xlabel("decision cycle")
    plt.tight_layout(); plt.savefig(os.path.join(RES, "timelines.png"), dpi=130); plt.close()
    print(f"\nSaved: {RES}/summary.csv, results.md, comparison.png, timelines.png")


if __name__ == "__main__":
    main()
