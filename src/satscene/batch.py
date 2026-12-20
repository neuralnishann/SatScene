"""Batch classification CLI: classify many images and persist the session.

Classifies a directory, a glob, or a single image with one registered run,
writes a CSV report, and optionally records every decision in a ``.satproj``
project file. When images live in class-named folders (like the supplied
dataset), passing ``--use-folder-labels`` grades the batch against those
folder names.

Examples:
    python -m satscene.batch --images data/valid/images --run convnextv2_tiny \
        --output runs/batch_valid.csv --project workbench.satproj
    python -m satscene.batch --images "data/test/images/*.jpg" --run swinv2_tiny_window8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .engine import DEFAULT_LOW_CONFIDENCE, ScenePredictor, reports_to_csv
from .project import SceneProject, collect_image_paths


def _folder_label(image_path: str, class_names: list[str]) -> str | None:
    parent = Path(image_path).parent.name
    return parent if parent in class_names else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Classify many images with a registered run and persist the session",
    )
    parser.add_argument("--images", required=True, help="image directory, glob pattern, or file")
    parser.add_argument("--run", required=True, help="run name under runs/, or a checkpoint path")
    parser.add_argument("--output", default=None, help="CSV report path (default: runs/batch_<run>.csv)")
    parser.add_argument("--project", default=None, help=".satproj file to record predictions into")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=DEFAULT_LOW_CONFIDENCE,
                        help="calibrated confidence below this is flagged for review")
    parser.add_argument("--no-calibration", action="store_true",
                        help="skip the run's validation-fitted temperature")
    parser.add_argument("--use-folder-labels", action="store_true",
                        help="grade predictions against class-named parent folders")
    parser.add_argument("--limit", type=int, default=None, help="classify at most N images")
    parser.add_argument("--flat", action="store_true", help="do not search directories recursively")
    args = parser.parse_args(argv)

    paths = collect_image_paths(args.images, recursive=not args.flat)
    if not paths:
        raise SystemExit(f"No images found for: {args.images}")
    if args.limit:
        paths = paths[: args.limit]

    predictor = ScenePredictor(
        args.run,
        low_confidence=args.threshold,
        use_calibration=not args.no_calibration,
    )
    print(f"Run {predictor.record['name']} ({predictor.record['model_name']}, "
          f"input {predictor.record['img_size']}px) on {predictor.device}")

    def progress(done: int, total: int) -> None:
        if done % (10 * args.batch_size) < args.batch_size or done == total:
            print(f"  {done}/{total} images classified")

    reports = predictor.predict_batch(
        [str(path) for path in paths],
        batch_size=args.batch_size,
        progress=progress,
    )

    label_of = None
    if args.use_folder_labels:
        label_of = lambda image_path: _folder_label(image_path, predictor.class_names)  # noqa: E731

    output = args.output or f"runs/batch_{predictor.record['name']}.csv"
    summary = reports_to_csv(reports, output, true_class_of=label_of)
    print(f"Wrote {summary['rows']} predictions to {summary['output']}")
    if summary["accuracy"] is not None:
        print(f"Folder-label accuracy: {summary['correct']}/{summary['labeled']} "
              f"= {summary['accuracy']:.3f}")
    print(f"Low-confidence (< {args.threshold:.2f}): {summary['low_confidence']} images")

    if args.project:
        project_path = Path(args.project)
        with SceneProject(project_path, create=not project_path.is_file()) as project:
            for report in reports:
                image_id = project.record_image(report["image"], source=f"batch:{args.run}")
                project.record_prediction(image_id, report)
            print(f"Recorded session in {project_path} ({project.info()['counts']['predictions']} "
                  "predictions total)")


if __name__ == "__main__":
    main()
