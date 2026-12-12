"""Camera-dependent comparator: same signal logic, but fed the raw current detections with no
reliability check (and no W_max guard; it keeps only the baseline GDC rule). When the frame is missing it
has no input, so demand is zero and the decision is not a valid adaptive one."""
from .signal_controller import SignalController


class BaselineController(SignalController):
    def __init__(self, cfg):
        super().__init__(cfg, use_wmax=False)

    def decide(self, d_current, frame_ok):
        return self.step(d_current if frame_ok else d_current * 0)
