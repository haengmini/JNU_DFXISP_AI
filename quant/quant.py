#!/usr/bin/env python3
"""Vitis AI PTQ calibration and xmodel export for YOLOv8n RawHead (Hardswish)."""
import argparse
from pathlib import Path

import torch
from torch import nn

import detector_utils as detector


class RawHead(nn.Module):
    """Return the three box/class head pairs (6 tensors) before DFL and decoding."""

    def __init__(self, state_path: Path, hardswish: bool = True):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv
        from ultralytics.nn.tasks import DetectionModel

        checkpoint = torch.load(str(state_path), map_location="cpu")
        state = checkpoint["state_dict"]
        net = DetectionModel("yolov8n.yaml", nc=checkpoint["nc"], verbose=False)
        head = net.model[-1]
        prefix = f"model.{head.i}.cv3"
        channels = [state[f"{prefix}.{i}.0.conv.weight"].shape[1] for i in range(head.nl)]
        hidden = state[f"{prefix}.0.0.conv.weight"].shape[0]
        head.cv3 = nn.ModuleList(
            nn.Sequential(
                Conv(c, hidden, 3),
                Conv(hidden, hidden, 3),
                nn.Conv2d(hidden, head.nc, 1),
            )
            for c in channels
        )
        for path in checkpoint["identity_activations"]:
            parent, _, name = path.rpartition(".")
            setattr(net.get_submodule(parent), name, nn.Identity())
        for layer in net.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eps, layer.momentum = 1e-3, 0.03
            if hardswish:
                for name, child in layer.named_children():
                    if isinstance(child, nn.SiLU):
                        setattr(layer, name, nn.Hardswish(inplace=False))
        net.load_state_dict(state, strict=True)
        self.net = net.eval()
        head.export = True

    def forward(self, x):
        saved = []
        for layer in self.net.model[:-1]:
            if isinstance(layer.f, list):
                x = [x if index == -1 else saved[index] for index in layer.f]
            elif layer.f != -1:
                x = saved[layer.f]
            x = layer(x)
            saved.append(x if layer.i in self.net.save else None)
        head = self.net.model[-1]
        return tuple(
            value
            for i, index in enumerate(head.f)
            for value in (head.cv2[i](saved[index]), head.cv3[i](saved[index]))
        )


def input_tensor(rgb):
    return torch.from_numpy(detector.preprocess(rgb, 640)).permute(2, 0, 1)[None].contiguous()


def build_quantizer(mode: str, state_path: Path, out_dir: Path):
    from pytorch_nndct.apis import torch_quantizer

    model = RawHead(state_path=state_path, hardswish=True).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    return torch_quantizer(
        mode,
        model,
        (torch.zeros((1, 3, 640, 640)),),
        output_dir=str(out_dir),
        device=torch.device("cpu"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vitis AI PTQ calibration or xmodel export.")
    parser.add_argument("stage", choices=("calib", "test"))
    parser.add_argument("--state", required=True, help="Path to converted state_dict .pt")
    parser.add_argument("--calib-list", required=True, help="Path to calib_list.txt (128 entries)")
    parser.add_argument("--dataset", required=True, help="Dataset root containing LOD_test/ and PASCAL_test/")
    parser.add_argument("--out-dir", required=True, help="Quantizer output directory")
    args = parser.parse_args()

    state_path = Path(args.state)
    out_dir = Path(args.out_dir)
    dataset_root = Path(args.dataset)

    q = build_quantizer(args.stage, state_path, out_dir)
    model = q.quant_model.eval()
    with torch.no_grad():
        if args.stage == "calib":
            entries = [ln.strip() for ln in Path(args.calib_list).read_text().splitlines() if ln.strip()]
            assert len(entries) == len(set(entries)) == 128, f"Expected 128 unique calib entries, got {len(entries)}"
            for idx, entry in enumerate(entries, start=1):
                model(input_tensor(detector.load_rgb(str(dataset_root / entry))))
                if idx % 16 == 0:
                    print(f"CALIB {idx}/{len(entries)}", flush=True)
            q.export_quant_config()
            print(f"[OK] CALIB_DONE {len(entries)}")
        else:
            sample = dataset_root / detector.DEMO_IMAGES[0]
            model(input_tensor(detector.load_rgb(str(sample))))
            q.export_xmodel(output_dir=str(out_dir), deploy_check=False)
            print(f"[OK] EXPORT_DONE batch=1 xmodel={out_dir / 'RawHead_int.xmodel'}")


if __name__ == "__main__":
    main()
