"""M2 - Vehicle detection. YoloDetector (real) and ColourDetector (fallback for the synthetic scene)."""
import os, cv2, numpy as np

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class YoloDetector:
    def __init__(self, weights="models/yolov8n.pt", imgsz=640, min_conf=0.20, classes=(2, 3, 5, 7)):
        from ultralytics import YOLO          # imported lazily so --synthetic needs no torch
        if not os.path.exists(weights):
            print(f"[YOLO] {weights} not found - using '{os.path.basename(weights)}' (auto-download if needed)")
            weights = os.path.basename(weights)
        self.model = YOLO(weights)
        self.imgsz, self.min_conf, self.classes = imgsz, min_conf, list(classes)

    def detect(self, frame):
        """Returns list of (x1, y1, x2, y2, conf, cls)."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.min_conf,
                               classes=self.classes, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy, conf, cls = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
        return [(*map(float, b), float(c), int(k)) for b, c, k in zip(xyxy, conf, cls)]


class ColourDetector:
    """Segments the saturated rectangles of SyntheticScene. Confidence ~ colour saturation x brightness,
    so darkness, blur, glare and blocking genuinely lower confidence / recall, like a real detector."""
    def detect(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        s, v = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
        mask = ((s > 90) & (v > 45)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 150:
                continue
            roi_s, roi_v = s[y:y + h, x:x + w], v[y:y + h, x:x + w]
            conf = float(np.clip((roi_s.mean() / 255) * (roi_v.mean() / 255) * 1.6, 0.05, 0.95))
            area = w * h
            cls = 3 if area < 450 else (2 if area < 1400 else 7)
            out.append((float(x), float(y), float(x + w), float(y + h), conf, cls))
        return out
