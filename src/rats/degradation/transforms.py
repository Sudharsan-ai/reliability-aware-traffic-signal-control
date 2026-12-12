"""Controlled camera degradations (Table 4). `drop` returns None = no valid frame."""
import cv2, numpy as np


def brightness(f, factor=0.3):
    return np.clip(f.astype(np.float32) * factor, 0, 255).astype(np.uint8)

def blur(f, k=15):
    k = k | 1
    return cv2.GaussianBlur(f, (k, k), 0)

def glare(f, strength=0.8):
    h, w = f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    out = f.astype(np.float32)
    for cx, cy, r in [(w * .30, h * .35, w * .22), (w * .72, h * .60, w * .18)]:
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2)))[..., None]
        out = out + 255 * strength * g
    return np.clip(out, 0, 255).astype(np.uint8)

def block(f, frac=0.5):
    out = f.copy(); h, w = f.shape[:2]
    out[:, : int(w * frac)] = 0       # obstruction covers the left part of the view
    return out

APPLY = {"brightness": brightness, "blur": blur, "glare": glare, "block": block}


def active_events(events, tick, total):
    p = tick / max(total - 1, 1)
    return [e for e in events if e["start"] <= p <= e["end"]]


def apply_events(frame, active):
    """Returns (frame or None, surge dict). Visual events change pixels; `surge` is demand injection."""
    surge = {}
    for e in active:
        t = e["type"]
        if t == "drop":
            return None, surge
    for e in active:
        t = e["type"]
        if t == "surge":
            surge[e["approach"]] = e["factor"]
        elif t in APPLY:
            args = {k: v for k, v in e.items() if k not in ("type", "start", "end")}
            frame = APPLY[t](frame, **args)
    return frame, surge
