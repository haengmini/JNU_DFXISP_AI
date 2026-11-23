#!/usr/bin/env python3
"""Inspect compiled xmodel fingerprint, subgraph counts, and Hardswish activations."""
import argparse
import json
from collections import Counter
from pathlib import Path

import xir


def describe_tensor(tensor):
    return {
        "name": tensor.name,
        "shape": list(tensor.dims),
        "dtype": str(tensor.dtype),
        "fix_point": tensor.get_attr("fix_point") if tensor.has_attr("fix_point") else None,
    }


def op_kind(op):
    kind = op.get_type().lower()
    return kind[:-4] if kind.endswith("-fix") else kind


def count_hardswish(ops):
    cnt = 0
    for op in ops:
        kind = op_kind(op)
        if kind in ("mul", "eltwise") and (
            kind == "mul" or "mul" in str(op.get_attr("type") if op.has_attr("type") else "").lower()
        ):
            types = set()
            for src in op.get_input_ops().values():
                for producer in src:
                    cur = producer
                    while cur.get_type() in ("fix", "identity"):
                        parents = [b for items in cur.get_input_ops().values() for b in items]
                        if len(parents) != 1:
                            break
                        cur = parents[0]
                    types.add(op_kind(cur))
            if "hard-sigmoid" in types:
                cnt += 1
    return cnt


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify compiled xmodel fingerprint and subgraph structure.")
    parser.add_argument("--xmodel", required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--out", required=True, help="Output JSON summary path")
    args = parser.parse_args()

    xmodel_path = Path(args.xmodel)
    expected_fp = json.loads(Path(args.arch).read_text())["fingerprint"]
    graph = xir.Graph.deserialize(str(xmodel_path))
    children = graph.get_root_subgraph().toposort_child_subgraph()

    dev_counts = Counter()
    dpus = []
    subgraphs = []
    for sg in children:
        dev = sg.get_attr("device") if sg.has_attr("device") else "NONE"
        fp = sg.get_attr("dpu_fingerprint") if sg.has_attr("dpu_fingerprint") else None
        fp_hex = hex(fp) if isinstance(fp, int) else fp
        dev_counts[dev] += 1
        ops = list(sg.get_ops())
        hs = count_hardswish(ops) if dev == "DPU" else 0
        info = {
            "name": sg.get_name(),
            "device": dev,
            "fingerprint": fp_hex,
            "hardswish_paths": hs,
            "inputs": sorted(map(describe_tensor, sg.get_input_tensors()), key=lambda t: t["name"]),
            "outputs": sorted(map(describe_tensor, sg.get_output_tensors()), key=lambda t: t["name"]),
        }
        subgraphs.append(info)
        if dev == "DPU":
            dpus.append(info)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "xmodel": str(xmodel_path),
        "bytes": xmodel_path.stat().st_size,
        "expected_fingerprint": expected_fp,
        "device_counts": dict(dev_counts),
        "subgraphs": subgraphs,
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    fps = [d["fingerprint"] for d in dpus]
    hs_list = [d["hardswish_paths"] for d in dpus]
    ok = (
        len(dpus) == 1
        and dev_counts.get("CPU", 0) == 6
        and dev_counts.get("USER", 0) == 1
        and all(f == expected_fp for f in fps)
    )
    status = "[OK]" if ok else "[FAIL]"
    print(
        f"{status} XMODEL_CHECK name={xmodel_path.name} bytes={xmodel_path.stat().st_size} "
        f"DPU={dev_counts.get('DPU',0)} CPU={dev_counts.get('CPU',0)} USER={dev_counts.get('USER',0)} "
        f"fingerprint={fps[0] if fps else 'NONE'} expected={expected_fp} hardswish={hs_list}"
    )
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
