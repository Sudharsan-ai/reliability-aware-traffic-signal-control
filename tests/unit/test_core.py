import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from rats.config import load_config
from rats.reliability.score import reliability_score, hard_rules
from rats.control.mode_selector import ModeSelector, NORMAL, REDUCED, FALLBACK
from rats.control.fallback import FallbackEstimator
from rats.control.signal_controller import SignalController

cfg = load_config()

def test_weights_sum_to_one():
    assert abs(sum(cfg["weights"].values()) - 1) < 1e-9

def test_score_range():
    s = {k: 1.0 for k in cfg["weights"]}
    assert abs(reliability_score(s, cfg["weights"]) - 1) < 1e-9

def test_modes_and_hysteresis():
    m = ModeSelector(0.8, 0.4, 3); ok = hard_rules(0, False, 3)
    assert m.update(0, 0.9, ok)[0] == NORMAL
    assert m.update(1, 0.6, ok)[0] == REDUCED
    assert m.update(2, 0.2, ok)[0] == FALLBACK
    assert m.update(3, 0.9, ok)[0] == FALLBACK      # 1/3
    assert m.update(4, 0.9, ok)[0] == FALLBACK      # 2/3
    assert m.update(5, 0.9, ok)[0] == NORMAL        # 3/3

def test_hard_rules():
    m = ModeSelector(0.8, 0.4, 1)
    assert m.update(0, 0.99, hard_rules(5, False, 3))[0] == FALLBACK   # camera timeout
    m2 = ModeSelector(0.8, 0.4, 1)
    assert m2.update(0, 0.99, hard_rules(0, True, 3))[0] == REDUCED    # anomaly blocks NORMAL

def test_fallback_decays_to_mean():
    f = FallbackEstimator(0.9); f.update(0, np.array([10., 0, 0, 0]), True); f.update(1, np.array([10., 0, 0, 0]), True)
    assert abs(f.estimate(1)[0] - 10) < 1e-9
    assert f.estimate(200)[0] < 10.0 + 1e-9 and abs(f.estimate(200)[0] - f.mean[0]) < 1e-3

def test_green_bounds_and_starvation():
    c = SignalController(cfg)
    d = np.array([50., 0, 0, 0])                       # heavy demand only on approach 0
    served = [c.step(d)[0] for _ in range(400)]
    assert all(cfg["G_min"] <= g <= cfg["G_max"] for g in c.greens)
    assert set(served) - {-1} != {0}, "other approaches must eventually be served (GDC / W_max)"
