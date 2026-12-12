"""Shared helpers for the run scripts."""
import os, sys, argparse
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from rats.config import load_config
from rats.input.video_source import SyntheticScene, load_frames, frame_stream


def add_common_args(p):
    p.add_argument("--video", help="video file path, or a webcam index such as 0")
    p.add_argument("--synthetic", action="store_true", help="use the built-in synthetic junction (no video/YOLO needed)")
    p.add_argument("--weights", help="YOLO weights (default from configs/default.yaml)")
    p.add_argument("--ticks", type=int, help="decision cycles per run")
    p.add_argument("--stride", type=int, help="use every n-th video frame")
    p.add_argument("--config", help="alternative default.yaml")
    return p


def setup(args):
    cfg = load_config(args.config)
    if args.ticks: cfg["ticks"] = args.ticks
    if args.stride: cfg["stride"] = args.stride
    if args.weights: cfg["detector"]["weights"] = args.weights
    if args.synthetic or not args.video:
        from rats.detection.yolo_detector import ColourDetector
        det, mode = ColourDetector(), "synthetic"
    else:
        from rats.detection.yolo_detector import YoloDetector
        d = cfg["detector"]
        w = d["weights"] if os.path.isabs(d["weights"]) else os.path.join(ROOT, d["weights"])
        det, mode = YoloDetector(w, d["imgsz"], d["min_conf"], d["classes"]), "yolo"
    return cfg, det, mode


def get_frames(args, cfg, mode):
    if mode == "synthetic":
        return SyntheticScene(cfg["frame_width"], int(cfg["frame_width"] * 9 / 16), cfg["seed"]).frames(cfg["ticks"])
    src = int(args.video) if str(args.video).isdigit() else args.video
    return load_frames(src, cfg["ticks"], cfg["stride"], cfg["frame_width"])
