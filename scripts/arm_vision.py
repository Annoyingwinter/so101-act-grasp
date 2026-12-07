"""检测器：ArUco 标记 + YOLOv8n(ONNX) 物体检测。

两者都只做"这一帧里目标在哪"，返回归一化坐标，交给控制台的视觉伺服闭环去对准。
ArUco 用 OpenCV 自带模块（毫秒级）；YOLO 走 cv2.dnn，不装 torch。
"""

from __future__ import annotations

import ast

import cv2
import numpy as np

COCO80 = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


class ArucoFinder:
    """DICT_4X4_50 标记检测；返回 id 与中心点（归一化 0-1）。"""

    def __init__(self, dict_id: int = cv2.aruco.DICT_4X4_50):
        self.dict = cv2.aruco.getPredefinedDictionary(dict_id)
        self.params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.dict, self.params)

    def detect(self, frame_bgr):
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        h, w = gray.shape[:2]
        out = []
        if ids is None:
            return out
        for c, mid in zip(corners, ids.flatten()):
            pts = c.reshape(4, 2)
            cx = float(pts[:, 0].mean()) / w
            cy = float(pts[:, 1].mean()) / h
            side = float(np.linalg.norm(pts[0] - pts[1]))
            out.append({"id": int(mid), "u": round(cx, 4), "v": round(cy, 4),
                        "side_px": round(side, 1),
                        "km": round(0.04 * 640.0 / max(side, 1e-3), 3)})
        return out


class YoloV8:
    """YOLOv8/v11 的 ONNX 推理（输入 640，输出 (1,84,8400)）。"""

    def __init__(self, model_path: str, imgsz: int = 640, conf: float = 0.25, iou: float = 0.45):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.names = COCO80
        self._warm = False

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top = (self.imgsz - nh) // 2
        left = (self.imgsz - nw) // 2
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def detect(self, frame_bgr, conf: float | None = None):
        conf = self.conf if conf is None else conf
        img, r, left, top = self._letterbox(frame_bgr)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (self.imgsz, self.imgsz),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        pred = self.net.forward()
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] < pred.shape[1]:      # (84, 8400) -> (8400, 84)
            pred = pred.T
        scores = pred[:, 4:]
        cls = scores.argmax(1)
        score = scores[np.arange(len(scores)), cls]
        keep = score >= conf
        if not keep.any():
            return []
        xywh = pred[keep, :4]
        cls, score = cls[keep], score[keep]
        cx, cy, bw, bh = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
        x1, y1 = cx - bw / 2, cy - bh / 2
        boxes = np.stack([x1, y1, bw, bh], axis=1).astype(np.float32)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), conf, self.iou)
        h, w = frame_bgr.shape[:2]
        out = []
        for i in np.array(idx).flatten():
            bx, by, bw_, bh_ = boxes[i]
            # letterbox 坐标 -> 原图
            xa = (bx - left) / r
            ya = (by - top) / r
            xb = (bx + bw_ - left) / r
            yb = (by + bh_ - top) / r
            xa, xb = max(0, xa), min(w - 1, xb)
            ya, yb = max(0, ya), min(h - 1, yb)
            out.append({
                "cls": self.names[int(cls[i])],
                "conf": round(float(score[i]), 3),
                "box": [int(xa), int(ya), int(xb), int(yb)],
                "u": round(float((xa + xb) / 2 / w), 4),
                "v": round(float((ya + yb) / 2 / h), 4),
                "size": round(float(max(xb - xa, yb - ya)) / w, 3),
            })
        out.sort(key=lambda d: -d["conf"])
        return out


def classes_in(text: str) -> list[str]:
    """'cup|bottle' 或 '["cup","bottle"]' 都接受。"""
    t = text.strip()
    if t.startswith("["):
        try:
            return [str(x) for x in ast.literal_eval(t)]
        except Exception:
            return []
    return [p.strip() for p in t.split("|") if p.strip()]
