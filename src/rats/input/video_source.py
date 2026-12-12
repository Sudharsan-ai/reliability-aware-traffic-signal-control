"""M1 - Input. Video file / webcam / synthetic traffic scene. Each item = one decision cycle."""
import cv2, numpy as np


def _resize(frame, width):
    h, w = frame.shape[:2]
    return frame if w == width else cv2.resize(frame, (width, int(h * width / w)))


def load_frames(source, ticks, stride, width):
    """Read `ticks` frames (every `stride`-th), looping the video if it is short."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")
    frames, i = [], 0
    while len(frames) < ticks:
        ok, f = cap.read()
        if not ok:
            if i == 0:
                raise IOError("Video has no frames")
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); i = 0
            continue
        if i % stride == 0:
            frames.append(_resize(f, width))
        i += 1
    cap.release()
    return frames


class SyntheticScene:
    """Top-down 4-approach junction with coloured 'vehicles'. Lets the demo run with no video.
    Demand in each approach varies over time so adaptive control has something to do."""
    CLASS_SIZE = {3: (14, 24), 2: (22, 40), 7: (28, 64)}   # cls -> (w, h) of a vehicle
    COLORS = [(40, 60, 220), (30, 170, 40), (200, 90, 20), (30, 190, 230), (170, 40, 160)]

    def __init__(self, width=640, height=360, seed=7, warmup=60):
        self.w, self.h = width, height
        self.rng = np.random.default_rng(seed)
        self.veh = []   # dict(zone, x, y, vx, vy, w, h, color)
        self.t = 0
        for _ in range(warmup):      # junction is not empty at start
            self.next()

    def _spawn(self, z):
        cls = self.rng.choice([3, 2, 2, 2, 7], p=[.12, .5, .15, .13, .10])
        vw, vh = self.CLASS_SIZE[int(cls)]
        hw, hh = self.w // 2, self.h // 2
        sp = self.rng.uniform(7, 12)
        col = self.COLORS[self.rng.integers(len(self.COLORS))]
        # N: down the left lane of the top-left cell, E: leftwards (top-right), S: up, W: rightwards
        if z == 0:  x, y, vx, vy, w, h = hw * .5, 0, 0, sp, vw, vh
        elif z == 1: x, y, vx, vy, w, h = self.w, hh * .5, -sp, 0, vh, vw
        elif z == 2: x, y, vx, vy, w, h = hw * 1.5, self.h, 0, -sp, vw, vh
        else:       x, y, vx, vy, w, h = 0, hh * 1.5, sp, 0, vh, vw
        self.veh.append(dict(z=z, x=float(x), y=float(y), vx=vx, vy=vy, w=w, h=h, c=col))

    def next(self):
        t = self.t; self.t += 1
        # time-varying demand per approach
        p = [0.10 + 0.09 * np.sin(t / 40.0 + k * 1.6) + 0.09 for k in range(4)]
        for z in range(4):
            if self.rng.random() < p[z]:
                self._spawn(z)
        img = np.full((self.h, self.w, 3), 95, np.uint8)
        noise = self.rng.integers(-6, 7, img.shape, dtype=np.int16)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        cv2.line(img, (self.w // 2, 0), (self.w // 2, self.h), (150, 150, 150), 2)
        cv2.line(img, (0, self.h // 2), (self.w, self.h // 2), (150, 150, 150), 2)
        keep = []
        for v in self.veh:
            v["x"] += v["vx"]; v["y"] += v["vy"]
            if -80 < v["x"] < self.w + 80 and -80 < v["y"] < self.h + 80:
                keep.append(v)
                x1, y1 = int(v["x"] - v["w"] / 2), int(v["y"] - v["h"] / 2)
                cv2.rectangle(img, (x1, y1), (x1 + int(v["w"]), y1 + int(v["h"])), v["c"], -1)
        self.veh = keep
        return img

    def frames(self, ticks):
        return [self.next() for _ in range(ticks)]


def frame_stream(source, stride, width, loop=True):
    """Lazy frame generator for live demos (video file loops; webcam index also works)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            if not loop:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0); i = 0
            continue
        if i % stride == 0:
            yield _resize(f, width)
        i += 1
    cap.release()
