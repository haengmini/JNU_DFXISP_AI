#!/usr/bin/env python3
"""Host-side FP32 (SiLU/Hardswish) and INT8 detection verification on 6 fixed demo images."""
import argparse
import json
import time
from pathlib import Path

import torch

import detector_utils as detector
from quant import RawHead, build_quantizer, input_tensor


def validate_silu_head(model: RawHead, weights_path: Path, dataset_root: Path) -> None:
    from ultralytics import YOLO

    checkpoint = YOLO(str(weights_path)).model.float().eval()
    detector_head = checkpoint.model[-1]
    captured = {}

    def capture(key):
        def save_output(_module, _inputs, output):
            captured[key] = output
        return save_output

    hooks = [
        branch[i].register_forward_hook(capture(2 * i + j))
        for j, branch in enumerate((detector_head.cv2, detector_head.cv3))
        for i in range(detector_head.nl)
    ]
    maximum = 0.0
    with torch.no_grad():
        for rel in detector.DEMO_IMAGES:
            data = input_tensor(detector.load_rgb(str(dataset_root / rel)))
            checkpoint(data)
            maximum = max(
                maximum,
                *(float((value - captured[i]).abs().max()) for i, value in enumerate(model(data))),
            )
    for hook in hooks:
        hook.remove()
    print(f"[OK] FP32_HEAD_EQ images={len(detector.DEMO_IMAGES)} max_abs={maximum:.8g}")
    assert maximum <= 1e-5, f"Head mismatch: {maximum}"


def run_detect(model, name: str, dataset_root: Path, out_dir: Path) -> int:
    target = out_dir / name
    target.mkdir(parents=True, exist_ok=True)
    images = {}
    total_dets = 0
    t0 = time.monotonic()
    with torch.no_grad():
        for rel in detector.DEMO_IMAGES:
            path = dataset_root / rel
            rgb = detector.load_rgb(str(path))
            h, w = rgb.shape[:2]
            raw = model(input_tensor(rgb))
            outs = {f"cv{2 + i % 2}_{i // 2}": x.numpy().transpose(0, 2, 3, 1) for i, x in enumerate(raw)}
            boxes = detector.yolov8_postprocess(outs, 640, len(detector.CLASSES), 0.25, 0.45)
            total_dets += len(boxes)
            images[path.name] = {
                "width": w,
                "height": h,
                "detections": [
                    [
                        float(x1 * w / 640),
                        float(y1 * h / 640),
                        float(x2 * w / 640),
                        float(y2 * h / 640),
                        float(score),
                        int(cls),
                    ]
                    for x1, y1, x2, y2, score, cls in boxes
                ],
            }
    elapsed = time.monotonic() - t0
    (target / "detections.json").write_text(
        json.dumps(
            {
                "classes": detector.CLASSES,
                "conf": 0.25,
                "iou": 0.45,
                "timing": {"wall_s": elapsed},
                "images": images,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[OK] HOST_DETECT mode={name} images={len(detector.DEMO_IMAGES)} total_dets={total_dets} wall_s={elapsed:.2f}")
    return total_dets


def main() -> None:
    parser = argparse.ArgumentParser(description="Run host FP32 and INT8 detections on 6 demo images.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--quant-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    state_path = Path(args.state)
    dataset_root = Path(args.dataset)
    out_dir = Path(args.out_dir)

    silu = RawHead(state_path=state_path, hardswish=False).eval()
    validate_silu_head(silu, Path(args.weights), dataset_root)
    run_detect(silu, "silu_fp32", dataset_root, out_dir)
    run_detect(RawHead(state_path=state_path, hardswish=True).eval(), "hardswish_fp32", dataset_root, out_dir)
    q_model = build_quantizer("test", state_path, Path(args.quant_dir)).quant_model.eval()
    run_detect(q_model, "hardswish_int8", dataset_root, out_dir)


if __name__ == "__main__":
    main()
