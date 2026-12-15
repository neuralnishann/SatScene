"""Audit exact and perceptual duplicates across dataset splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.fft import dct


def exact_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def perceptual_hash(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as source:
            image = source.convert("L").resize((32, 32), Image.Resampling.BILINEAR)
    except (OSError, ValueError):
        return np.zeros((64,), dtype=np.uint8)
    dct_coefficients = dct(dct(np.asarray(image, dtype=np.float32), axis=0), axis=1)
    low = dct_coefficients[:8, :8].reshape(-1)
    median = np.median(low[1:])
    return (low > median).astype(np.uint8)


def hamming_distance(left: np.ndarray, right: np.ndarray) -> int:
    return int(np.count_nonzero(left != right))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/Remote Sensing Data.v2i.yolov8")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--phash-distance", type=int, default=8)
    parser.add_argument("--output", default="runs/comparison/dataset_audit/duplicate_audit.json")
    args = parser.parse_args()

    root = Path(args.root)
    entries = {}
    for split in args.splits:
        split_dir = root / split
        entries[split] = sorted(
            path
            for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
            for path in split_dir.rglob(pattern)
        )

    exact = {}
    for split, paths in entries.items():
        for path in paths:
            exact.setdefault(exact_digest(path), []).append((split, path.relative_to(root).as_posix()))

    hash_by_path = {}
    for split, paths in entries.items():
        for path in paths:
            rel = path.relative_to(root).as_posix()
            hash_by_path[rel] = perceptual_hash(path)

    exact_duplicates = [locations for locations in exact.values() if len(locations) > 1]
    cross_split_perceptual = []
    all_entries = [(split, path) for split, paths in entries.items() for path in paths]
    for index, (left_split, left_path) in enumerate(all_entries):
        left_rel = left_path.relative_to(root).as_posix()
        for right_split, right_path in all_entries[index + 1:]:
            if left_split == right_split:
                continue
            right_rel = right_path.relative_to(root).as_posix()
            distance = hamming_distance(hash_by_path[left_rel], hash_by_path[right_rel])
            if distance <= args.phash_distance:
                cross_split_perceptual.append({
                    "left": left_rel,
                    "right": right_rel,
                    "hamming_distance": distance,
                })

    report = {
        "root": str(root),
        "split_image_counts": {split: len(paths) for split, paths in entries.items()},
        "exact_duplicate_groups_cross_or_within_split": exact_duplicates,
        "cross_split_perceptual_duplicates": cross_split_perceptual,
        "threshold_hamming_distance": args.phash_distance,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote duplicate audit: {output}")
    print(f"Exact groups: {len(exact_duplicates)}")
    print(f"Cross-split perceptual matches: {len(cross_split_perceptual)}")


if __name__ == "__main__":
    main()
