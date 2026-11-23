#!/usr/bin/env python3
"""Prepare 640x640 stretched demo training (20) and validation (6) dataset under work/demo_data."""
import argparse
import hashlib
import shutil
from pathlib import Path

from PIL import Image


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def process_split(list_file: Path, dataset_root: Path, out_root: Path, split: str, size: int) -> list:
    img_out = out_root / "images" / split
    lbl_out = out_root / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    entries = [ln.strip() for ln in list_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = []
    for rel in entries:
        src_img = dataset_root / rel
        if not src_img.is_file():
            raise FileNotFoundError(f"Missing image: {src_img}")
        rel_lbl = rel.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        src_lbl = dataset_root / rel_lbl
        if not src_lbl.is_file() or not src_lbl.read_text(encoding="utf-8").strip():
            raise FileNotFoundError(f"Missing or empty label: {src_lbl}")

        prefix = rel.split("/")[0]
        dst_stem = f"{prefix}_{src_img.stem}"
        dst_img = img_out / f"{dst_stem}.jpg"
        dst_lbl = lbl_out / f"{dst_stem}.txt"

        with Image.open(src_img) as im:
            resized = im.convert("RGB").resize((size, size), Image.BILINEAR)
            resized.save(dst_img, format="JPEG", quality=95)
        shutil.copy2(src_lbl, dst_lbl)
        records.append((f"images/{split}/{dst_img.name}", sha256_file(dst_img)))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 640x640 stretched demo dataset (20 train + 6 val).")
    parser.add_argument("--dataset", required=True, help="Root directory containing LOD_test/ and PASCAL_test/")
    parser.add_argument("--train-list", required=True, help="Path to train_list.txt")
    parser.add_argument("--val-list", required=True, help="Path to val_list.txt")
    parser.add_argument("--out", required=True, help="Output directory (e.g., work/demo_data)")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    dataset_root = Path(args.dataset).resolve()
    out_root = Path(args.out).resolve()
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    train_recs = process_split(Path(args.train_list), dataset_root, out_root, "train", args.imgsz)
    val_recs = process_split(Path(args.val_list), dataset_root, out_root, "val", args.imgsz)

    yaml_text = (
        f"path: {out_root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: person\n"
        "  1: car\n"
        "  2: bicycle\n"
    )
    (out_root / "data.yaml").write_text(yaml_text, encoding="utf-8")
    manifest = "\n".join(f"{digest}  {rel}" for rel, digest in train_recs + val_recs) + "\n"
    (out_root / "manifest.sha256").write_text(manifest, encoding="utf-8")
    print(f"[OK] PREPARE_DONE train={len(train_recs)} val={len(val_recs)} total={len(train_recs)+len(val_recs)} imgsz={args.imgsz} out={out_root}")


if __name__ == "__main__":
    main()
