"""Run the RATS pipeline. Live demo with keyboard-triggered degradations, or a scripted scenario.
  python scripts/run_pipeline.py --video data/raw_videos/traffic.mp4 --show
  python scripts/run_pipeline.py --synthetic --show
  python scripts/run_pipeline.py --video x.mp4 --scenario S5        (headless, scripted)"""
import os, argparse, cv2
from common import ROOT, add_common_args, setup, get_frames
from rats.config import load_scenarios
from rats.pipeline import Pipeline, render
from rats.logging_utils.decision_log import summarise
from rats.input.video_source import SyntheticScene, frame_stream

KEYS = {ord("d"): {"type": "brightness", "factor": 0.18}, ord("b"): {"type": "blur", "k": 21},
        ord("g"): {"type": "glare", "strength": 0.9}, ord("o"): {"type": "block", "frac": 0.6},
        ord("x"): {"type": "drop"}}


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--show", action="store_true", help="live window with overlay")
    ap.add_argument("--scenario", help="scripted scenario S1..S7 (see configs/scenarios.yaml)")
    ap.add_argument("--delay", type=int, default=120, help="ms between frames in live window")
    ap.add_argument("--out", default=os.path.join(ROOT, "logs", "run_pipeline.csv"))
    ap.add_argument("--save-video", help="write the annotated output to this .mp4")
    a = ap.parse_args()
    cfg, det, mode = setup(a)
    if a.show and not a.scenario:
        cfg["ticks"] = max(cfg["ticks"], 100000)         # run until 'q'
    events = load_scenarios()[a.scenario]["events"] if a.scenario else []
    if a.show and not a.scenario:
        if mode == "synthetic":
            sc = SyntheticScene(cfg["frame_width"], int(cfg["frame_width"] * 9 / 16), cfg["seed"])
            stream = (sc.next() for _ in range(cfg["ticks"]))
        else:
            src = int(a.video) if str(a.video).isdigit() else a.video
            stream = frame_stream(src, cfg["stride"], cfg["frame_width"])
        total = cfg["ticks"]
    else:
        stream = iter(get_frames(a, cfg, mode)); total = cfg["ticks"]

    pipe = Pipeline(cfg, det, events, total)
    live, writer = {}, None
    for tick in range(total):
        frame = next(stream)
        active = list(live.values()) if (a.show and not a.scenario) else None
        row, shown, act = pipe.step(tick, frame, active)
        if a.show or a.save_video:
            img = render(pipe, row, shown, act)
            if a.save_video and writer is None:
                writer = cv2.VideoWriter(a.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 8, (img.shape[1], img.shape[0]))
            if writer is not None: writer.write(img)
            if a.show:
                cv2.imshow("RATS - reliability-aware traffic signal control", img)
                k = cv2.waitKey(a.delay) & 0xFF
                if k == ord("q"): break
                if k == ord("n"): live.clear()
                elif k in KEYS:
                    e = dict(KEYS[k]); live[e["type"]] = e if e["type"] not in live else live.pop(e["type"]) and e
        if tick % 20 == 0:
            print(f"t={tick:4d}  mode={row['mode']:8s} R={row['R']:.2f}  RATS green={row['green_rats']}  base green={row['green_base']}")
    if writer: writer.release()
    pipe.log.save(a.out)
    s = summarise(pipe.log.rows, pipe.sim_p, pipe.sim_b, a.scenario or "live")
    print("\nSummary:"); [print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}") for k, v in s.items()]
    print(f"\nPer-cycle log: {a.out}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
