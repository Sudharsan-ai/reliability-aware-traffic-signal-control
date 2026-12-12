"""M3 - Traffic-state estimation: PCE-weighted demand per approach."""
import numpy as np

APPROACHES = ["N", "E", "S", "W"]


def zone_demand(dets, frame_shape, zones, pce):
    """d_i = sum of PCE factors of boxes whose centre lies in zone i. Returns (demand[4], counts[4])."""
    h, w = frame_shape[:2]
    d, n = np.zeros(len(APPROACHES)), np.zeros(len(APPROACHES), int)
    for (x1, y1, x2, y2, conf, cls) in dets:
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        for i, a in enumerate(APPROACHES):
            zx1, zy1, zx2, zy2 = zones[a]
            if zx1 <= cx < zx2 and zy1 <= cy < zy2:
                d[i] += pce.get(int(cls), 1.0); n[i] += 1
                break
    return d, n
