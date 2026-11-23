#!/usr/bin/env python3
"""Extract state_dict and preserved Identity activations from a YOLOv8n checkpoint."""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert YOLOv8n .pt checkpoint to portable state_dict.")
    parser.add_argument("--weights", required=True, help="Input .pt checkpoint path")
    parser.add_argument("--out", required=True, help="Output state .pt path")
    args = parser.parse_args()

    model = YOLO(str(args.weights)).model.float().eval()
    state = {k: v.float() for k, v in model.state_dict().items()}
    names = [model.names[i] for i in range(len(model.names))]
    assert names == ["person", "car", "bicycle"], names
    assert len(state) == 355, f"Expected 355 state_dict keys, got {len(state)}"
    identity_activations = [
        name for name, layer in model.named_modules()
        if name.endswith(".act") and isinstance(layer, torch.nn.Identity)
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": state,
            "names": model.names,
            "nc": len(names),
            "identity_activations": identity_activations,
        },
        out_path,
    )
    print(f"[OK] STATE_DONE keys={len(state)} names={names} identity_activations={identity_activations}")


if __name__ == "__main__":
    main()
