"""Tiled geospatial classification CLI: turn a GeoTIFF AOI into thematic layers.

Runs sliding-window inference over a GeoTIFF with one registered run and
writes, into ``--output-dir``:

* ``<stem>_classes.tif``     — thematic class raster (uint8 + colormap),
* ``<stem>_confidence.tif``  — calibrated confidence raster (float32),
* ``<stem>_tiles.csv``       — per-tile table with geographic centers,
* ``<stem>_preview.png``     — quick-look PNG with the class palette.

The thematic and confidence rasters keep the source CRS and transform, so
they drop straight into QGIS/ArcGIS as overlays.

Example:
    python -m satscene.tiles --image aoi.tif --run convnextv2_tiny \
        --tile-size 224 --stride 112 --output-dir runs/tiles_aoi
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .engine import DEFAULT_LOW_CONFIDENCE, ScenePredictor
from .geo import classify_raster, render_preview_png


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Classify a GeoTIFF area of interest with tiled inference",
    )
    parser.add_argument("--image", required=True, help="input GeoTIFF (RGB, >=3 bands)")
    parser.add_argument("--run", required=True, help="run name under runs/, or a checkpoint path")
    parser.add_argument("--output-dir", required=True, help="directory for the thematic products")
    parser.add_argument("--tile-size", type=int, default=224, help="window size in pixels")
    parser.add_argument("--stride", type=int, default=None,
                        help="window step in pixels (default: tile size, non-overlapping)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=DEFAULT_LOW_CONFIDENCE,
                        help="calibrated confidence below this is flagged in the CSV")
    parser.add_argument("--no-preview", action="store_true", help="skip the PNG quick-look")
    args = parser.parse_args(argv)

    predictor = ScenePredictor(args.run, low_confidence=args.threshold)
    print(f"Run {predictor.record['name']} ({predictor.record['model_name']}) on {predictor.device}")

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} tiles classified")

    summary = classify_raster(
        args.image,
        predictor,
        tile_size=args.tile_size,
        stride=args.stride,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        progress=progress,
    )
    print(f"CRS {summary['crs']} · raster {summary['width']}x{summary['height']} · "
          f"{summary['tiles']} tiles of {summary['tile_size']}px (stride {summary['stride']})")
    for name, path in summary["outputs"].items():
        print(f"  {name}: {path}")
    if not args.no_preview and "classes" in summary["outputs"]:
        preview = Path(args.output_dir) / f"{Path(args.image).stem}_preview.png"
        render_preview_png(summary, preview)
        print(f"  preview: {preview}")
    print("Per-class tile counts:")
    for name, count in sorted(summary["per_class"].items(), key=lambda item: -item[1]):
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
