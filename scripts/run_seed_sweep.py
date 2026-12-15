"""Run repeated-seed training experiments and aggregate validation results."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--output-base", default="runs/seed_sweep")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        base = yaml.safe_load(fh)
    model_name = base["model"]["name"].replace("/", "_")
    output_base = Path(args.output_base) / model_name
    output_base.mkdir(parents=True, exist_ok=True)

    rows = []
    with tempfile.TemporaryDirectory(prefix="satscene-seed-") as temp_dir:
        for seed in args.seeds:
            cfg = json.loads(json.dumps(base))
            cfg["seed"] = seed
            run_dir = output_base / f"seed_{seed}"
            cfg["output"]["dir"] = str(run_dir)
            config_path = Path(temp_dir) / f"seed_{seed}.yaml"
            with config_path.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg, fh, sort_keys=False)

            print(f"\n=== seed {seed} ===", flush=True)
            subprocess.run(
                [sys.executable, "-m", "satscene.train", "--config", str(config_path)],
                check=True,
            )

            history_path = run_dir / "training" / "history.json"
            history = json.loads(history_path.read_text(encoding="utf-8"))
            rows.append({
                "seed": seed,
                "best_epoch": history["best_epoch"],
                "best_val_acc": history["best_val_acc"],
                "best_val_macro_f1": history["best_score"],
                "epochs_completed": history["epochs_completed"],
            })

    def mean_std(field):
        values = [row[field] for row in rows]
        mean = statistics.fmean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        return {"mean": mean, "std": std}

    summary = {
        "rows": rows,
        "summary": {
            "best_val_acc": mean_std("best_val_acc"),
            "best_val_macro_f1": mean_std("best_val_macro_f1"),
        },
    }
    summary_path = output_base / "seed_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote seed summary: {summary_path}")


if __name__ == "__main__":
    main()
