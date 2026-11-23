#!/usr/bin/env python3
"""Pre-training equivalence check and CPU demo fine-tuning (Hardswish) for YOLOv8n."""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("COMET_MODE", "disabled")
os.environ.setdefault("CLEARML_OFFLINE_MODE", "1")

import torch
import torch.nn as nn


def hswish_swap(module: nn.Module) -> int:
    swapped = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SiLU):
            setattr(module, name, nn.Hardswish(inplace=True))
            swapped += 1
        else:
            swapped += hswish_swap(child)
    return swapped


def find_identity_acts(module: nn.Module) -> list:
    return [
        name for name, layer in module.named_modules()
        if name.endswith(".act") and isinstance(layer, nn.Identity)
    ]


def restore_identity_acts(module: nn.Module, paths: list) -> None:
    for path in paths:
        parent, _, attr = path.rpartition(".")
        setattr(module.get_submodule(parent), attr, nn.Identity())


def run_equivalence_check(weights_path: Path) -> tuple:
    import ultralytics
    from ultralytics.nn.tasks import DetectionModel, attempt_load_one_weight

    ck_raw = torch.load(str(weights_path), map_location="cpu")
    ck_ver = ck_raw.get("version", "unknown")
    weights, ckpt = attempt_load_one_weight(str(weights_path))
    orig = ckpt["model"].float().eval()
    orig_keys = len(orig.state_dict())
    id_acts = find_identity_acts(orig)

    # Rebuild via DetectionModel (same path as DetectionTrainer.get_model)
    rebuilt = DetectionModel(cfg=orig.yaml, nc=orig.nc, verbose=False)
    restore_identity_acts(rebuilt, id_acts)
    rebuilt.load(weights)
    rebuilt = rebuilt.float().eval()
    rebuilt_keys = len(rebuilt.state_dict())

    if orig_keys != 355 or rebuilt_keys != 355:
        raise RuntimeError(f"State dict key mismatch: orig={orig_keys}, rebuilt={rebuilt_keys} (expected 355)")
    if list(orig.state_dict().keys()) != list(rebuilt.state_dict().keys()):
        raise RuntimeError("State dict key names differ between checkpoint and rebuilt DetectionModel")

    torch.manual_seed(0)
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        o1 = orig(x)[1]
        o2 = rebuilt(x)[1]
        max_abs = max(float((a - b).abs().max()) for a, b in zip(o1, o2))

    if max_abs > 1e-5:
        raise RuntimeError(f"FP32 head output mismatch: max_abs={max_abs:.6g} (> 1e-5)")

    # Verify SiLU -> Hardswish swap
    swapped = hswish_swap(rebuilt)
    silu_left = sum(isinstance(m, nn.SiLU) for m in rebuilt.modules())
    hs_convs = sum(
        isinstance(getattr(m, "act", None), nn.Hardswish)
        for m in rebuilt.modules()
        if hasattr(m, "conv")
    )
    if silu_left != 0 or hs_convs < 56:
        raise RuntimeError(f"Hardswish swap check failed: silu_left={silu_left}, hs_convs={hs_convs}")

    print(
        f"[OK] EQUIV_CHECK_PASS ultralytics={ultralytics.__version__} ckpt_version={ck_ver} "
        f"keys={rebuilt_keys}/355 identity_acts={id_acts} max_abs={max_abs:.3g} "
        f"swapped={swapped} hs_convs={hs_convs}"
    )
    return rebuilt, id_acts


def run_train(args) -> None:
    from ultralytics import YOLO
    from ultralytics.nn.modules.conv import Conv
    from ultralytics.utils import SETTINGS

    # Disable network telemetry/sync
    SETTINGS.update({"sync": False})

    rebuilt_hswish, id_acts = run_equivalence_check(Path(args.weights))

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    Conv.default_act = nn.Hardswish()

    # Pass swapped Hardswish model via temporary checkpoint (same pattern as train_v2.py)
    tmp_ckpt = out_dir / "init_hswish.pt"
    torch.save({"model": rebuilt_hswish, "train_args": {}, "epoch": -1}, tmp_ckpt)

    model = YOLO(str(tmp_ckpt))
    if any(isinstance(m, nn.SiLU) for m in model.model.modules()):
        raise RuntimeError("SiLU remained after reload from init_hswish.pt")

    t0 = time.monotonic()
    model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        seed=args.seed,
        deterministic=False,  # torch 1.13.1 CPU deterministic warning avoided; seed still fixed
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        pretrained=True,
        optimizer="SGD",
        lr0=0.002,
        lrf=0.1,
        warmup_epochs=1,
        close_mosaic=1,
        workers=0,
        device="cpu",
        amp=False,
        plots=False,
        val=True,
        patience=0,
        cache=False,
        save_period=-1,
        verbose=True,
    )
    elapsed = time.monotonic() - t0

    last_pt = out_dir / "weights/last.pt"
    if not last_pt.is_file():
        raise RuntimeError(f"Missing output checkpoint: {last_pt}")
    ck = torch.load(str(last_pt), map_location="cpu")
    m = ck["model"]
    silu = sum(isinstance(x, nn.SiLU) for x in m.modules())
    hs = sum(isinstance(getattr(x, "act", None), nn.Hardswish) for x in m.modules() if hasattr(x, "conv"))
    keys = len(m.state_dict())
    if silu != 0 or hs < 56 or keys != 355:
        raise RuntimeError(f"Post-train check failed: silu={silu}, hs={hs}, keys={keys}")
    print(
        f"[OK] TRAIN_DONE epochs={args.epochs} batch={args.batch} elapsed_s={elapsed:.2f} "
        f"sec_per_epoch={elapsed/args.epochs:.2f} keys={keys} silu={silu} hs_convs={hs} last={last_pt}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8n pre-training equivalence check and CPU demo training.")
    parser.add_argument("--mode", choices=("check", "train"), required=True)
    parser.add_argument("--weights", required=True, help="Path to starting yolov8n.pt")
    parser.add_argument("--data", default="", help="Path to prepared demo_data/data.yaml (required for train)")
    parser.add_argument("--out", default="", help="Output run directory (e.g., work/train_demo)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "check":
        run_equivalence_check(Path(args.weights))
    else:
        if not args.data or not args.out:
            parser.error("--data and --out are required for --mode train")
        run_train(args)


if __name__ == "__main__":
    main()
