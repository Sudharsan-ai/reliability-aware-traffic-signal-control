# RATS - Reliability-Aware Adaptive Traffic Signal Control

Working prototype of the Review-1 report: a lightweight reliability layer between YOLO detection and the
signal controller, with NORMAL / REDUCED / FALLBACK modes. It compares the proposed controller against a
camera-dependent baseline on identical inputs.

## Setup (once)
```
pip install -r requirements.txt
```
Put your video in `data/raw_videos/` (a fixed top-down or elevated junction view works best) and your YOLO
weights in `models/yolov8n.pt` (or pass `--weights`).

## Run
| What | Command |
|---|---|
| **Live demo (best for the review)** | `python scripts/run_pipeline.py --video data/raw_videos/traffic.mp4 --show` |
| Live demo, no video / no YOLO needed | `python scripts/run_pipeline.py --synthetic --show` |
| Scripted fault, headless | `python scripts/run_pipeline.py --video X.mp4 --scenario S5` |
| Save annotated video | add `--save-video out.mp4` |
| **All scenarios S1-S7, baseline vs RATS** | `python scripts/run_scenarios.py --video data/raw_videos/traffic.mp4` |
| Quick version (120 cycles) | add `--quick` |
| Suggest thresholds on validation video | `python scripts/tune_thresholds.py --video data/validation/val.mp4` |
| Tests | `python -m pytest tests` |

Live keys in the window: `d` darken, `b` blur, `g` glare, `o` obstruct, `x` disconnect (press again to toggle off),
`n` clear all, `q` quit. Watch the mode bar change colour (green NORMAL, orange REDUCED, red FALLBACK).

Outputs: `experiments/results/{summary.csv, results.md, comparison.png, timelines.png}` and per-cycle logs in `logs/`.

## How it maps to the report
| Report | Code |
|---|---|
| M1 Input | `input/video_source.py` |
| M2 YOLO detection | `detection/yolo_detector.py` |
| M3 PCE density per approach | `traffic_state/density.py` |
| M4 six indicators, R(t), hard rules | `reliability/indicators.py`, `reliability/score.py` |
| M5 modes + hysteresis | `control/mode_selector.py` |
| Fallback estimate (lambda decay) | `control/fallback.py` |
| M6 phase/green, G_min/G_max, W_max, GDC | `control/signal_controller.py` |
| Baseline comparator | `control/baseline_controller.py` |
| S1-S7 degradations | `degradation/transforms.py`, `configs/scenarios.yaml` |
| M7 logging + metrics | `logging_utils/decision_log.py` |

## Prototype simplifications (say these if asked)
- **Approaches** = four zones (2x2 grid) of one camera view, edit `zones` in `configs/default.yaml` to match your video.
- **Traffic simulation** is a small built-in queue model (not SUMO): arrivals are proportional to the demand
  YOLO sees on the *clean* video, identical for both controllers; one processed frame = one 1-second decision cycle.
  Absolute waiting times are therefore illustrative; the baseline-vs-RATS comparison is what matters.
- **Baseline** = same signal logic fed raw detections, no reliability check, no W_max guard (keeps GDC). With no frame it gets zero demand and the cycle counts as an invalid decision.
- **S6 surge** is injected as a demand multiplier on both the perceived and the true demand.
- Thresholds (`tau_high`, `tau_low`, weights, `blur_ref`, ...) are starting values; tune on a validation video.
- `--synthetic` is a coloured-rectangle junction with a colour-based detector, only a safety net for a demo without video.
- Not a certified traffic controller.
