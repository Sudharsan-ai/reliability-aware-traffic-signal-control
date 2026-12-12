import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from rats.config import load_config, load_scenarios
from rats.input.video_source import SyntheticScene
from rats.detection.yolo_detector import ColourDetector
from rats.pipeline import Pipeline

def test_camera_disconnection_enters_fallback_and_recovers():
    cfg = load_config(); frames = SyntheticScene(seed=1).frames(100)
    p = Pipeline(cfg, ColourDetector(), load_scenarios()["S5"]["events"], 100)
    for i, f in enumerate(frames): p.step(i, f)
    modes = [r["mode"] for r in p.log.rows]
    assert "FALLBACK" in modes and modes[-1] == "NORMAL"
    assert all(r["valid_p"] == 1 for r in p.log.rows)
