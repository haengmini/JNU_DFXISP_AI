"""Minimal Pillow preprocessing and YOLOv8n numpy postprocessing (matches board DPU app)."""
import numpy as np
from PIL import Image

CLASSES = ["person", "car", "bicycle"]

DEMO_IMAGES = [
    "PASCAL_test/images/2014_000888.jpg",
    "PASCAL_test/images/2014_001610.jpg",
    "PASCAL_test/images/2014_002785.jpg",
    "LOD_test/images/DSC01845.jpg",
    "LOD_test/images/DSC02077.jpg",
    "LOD_test/images/DSC02790.jpg",
]


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def resize_rgb(img: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))


def preprocess(img: np.ndarray, size: int = 640) -> np.ndarray:
    return resize_rgb(img, size).astype(np.float32) / 255.0


def iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (a + b - inter + 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = iou_xyxy(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=np.int64)


def multiclass_nms(boxes: np.ndarray, scores: np.ndarray, conf_thr: float, iou_thr: float,
                   max_det: int = 300, topk: int = 300) -> list:
    dets = []
    for c in range(scores.shape[1]):
        m = scores[:, c] > conf_thr
        if not m.any():
            continue
        b, s = boxes[m], scores[m, c]
        if len(s) > topk:
            idx = np.argpartition(-s, topk)[:topk]
            b, s = b[idx], s[idx]
        for k in nms(b, s, iou_thr):
            dets.append((*b[k].tolist(), float(s[k]), c))
    dets.sort(key=lambda d: -d[4])
    return dets[:max_det]


def yolov8_postprocess(outs: dict, img_size: int = 640, nc: int = 3,
                       conf_thr: float = 0.25, iou_thr: float = 0.45) -> list:
    box_lv, cls_lv = {}, {}
    for name, arr in outs.items():
        a = arr[0]
        if "cv2" in name:
            box_lv[a.shape[0]] = a
        elif "cv3" in name:
            cls_lv[a.shape[0]] = a
    assert box_lv.keys() == cls_lv.keys(), (box_lv.keys(), cls_lv.keys())

    all_boxes, all_scores = [], []
    reg = np.arange(16, dtype=np.float32)
    for h in sorted(box_lv, reverse=True):
        stride = img_size / h
        b = box_lv[h].reshape(-1, 4, 16)
        b = b - b.max(-1, keepdims=True)
        p = np.exp(b)
        p /= p.sum(-1, keepdims=True)
        dist = (p * reg).sum(-1)
        gy, gx = np.mgrid[0:h, 0:h]
        cx = gx.reshape(-1).astype(np.float32) + 0.5
        cy = gy.reshape(-1).astype(np.float32) + 0.5
        xyxy = np.stack([(cx - dist[:, 0]) * stride, (cy - dist[:, 1]) * stride,
                         (cx + dist[:, 2]) * stride, (cy + dist[:, 3]) * stride], 1)
        all_boxes.append(xyxy)
        logits = cls_lv[h].reshape(-1, nc)
        all_scores.append(1.0 / (1.0 + np.exp(-logits)))
    boxes = np.concatenate(all_boxes)
    scores = np.concatenate(all_scores)
    return multiclass_nms(boxes, scores, conf_thr, iou_thr)
