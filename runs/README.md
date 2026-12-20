# Training and evaluation runs

Each model run is kept in its own directory. Run-level configuration and the selected
checkpoint stay at the root; generated artifacts are grouped by their role:

```text
runs/
├── <model-run>/
│   ├── config.json                 # comparison-run configuration
│   ├── best_model.pth              # local checkpoint; ignored by Git
│   ├── training/
│   │   └── history.json            # train and per-epoch validation metrics
│   ├── validation/
│   │   ├── metrics.json
│   │   ├── predictions.csv
│   │   ├── diagnostics.png         # validation confusion/per-class/calibration view
│   │   ├── risk_coverage.png       # confidence-threshold rejection curve
│   │   ├── confusion.png           # emitted by package-pipeline evaluation
│   │   ├── confusion_counts.csv
│   │   ├── confusion_normalized.csv
│   │   └── per_class_metrics.csv
│   └── test/                       # only some archived runs have this folder
│       ├── metrics.json
│       ├── predictions.csv
│       └── confusion.png
├── comparison/
│   ├── dataset_audit/              # label-quality audit of the supplied splits
│   ├── validation/metrics.csv      # aggregate validation model comparison
│   └── test_diagnostics/           # aggregate test comparison, per-model test
│       ├── metrics.csv             #   metrics/predictions, McNemar pairs, and
│       ├── mcnemar_exploratory.json#   confusion heatmaps
│       └── <model-run>/ …
└── figures/                        # cross-model figure exports
```

The current three-model comparison folders are `convnextv2_tiny/`,
`swinv2_tiny_window8/`, and `dinov2_vit_small/`.
They used seed 42, batch size 16, a 25-epoch budget (the ConvNeXtV2 run stopped
early at epoch 11 under early-stopping patience 4), per-backbone optimizer rates
recorded in each run's `config.json`, train-only flips/rot90 augmentation, and
best-checkpoint selection by validation macro-F1. The supplied 700/200
train/validation splits were used. These are one-run-per-model results, not
repeated-seed estimates.

| Run folder | Model | Input | Best epoch | Validation accuracy | Macro-F1 | Balanced accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `convnextv2_tiny/` | ConvNeXtV2-Tiny (`convnextv2_tiny.fcmae_ft_in1k`) | 224 | 7 (of 11) | 80.0% (160/200) | 0.7990 | 0.8183 |
| `swinv2_tiny_window8/` | SwinV2-Tiny (`swinv2_tiny_window8_256.ms_in1k`) | 256 | 18 (of 25) | 78.5% (157/200) | 0.7809 | 0.7817 |
| `dinov2_vit_small/` | DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) | 224 | 7 (of 25) | 78.0% (156/200) | 0.7725 | 0.7907 |

Only the highest-validation-macro-F1 run for each backbone is retained here.
Earlier or incomplete variants are removed rather than mixed into the comparison.
The test split is reserved for final evaluation and is not used to select runs.
The validation table and test diagnostics contain results for these same three
selected runs.

Application-generated data is separate from the model comparison: `studio/`,
`workbench/`, `detector/`, `geo.duckdb*`, and `demo_aoi_mosaic.tif` are local
runtime outputs. They remain in the workspace but are ignored by Git.

The aggregate validation table is in
[`comparison/validation/metrics.csv`](comparison/validation/metrics.csv); the aggregate
held-out test table and paired McNemar comparisons are in
[`comparison/test_diagnostics/`](comparison/test_diagnostics/).
The shared `figures/` folder contains publication and comparison images. Only PNG files
in that folder are intended for GitHub; PDF/SVG exports remain local.
The shared plot style uses opaque, colorblind-friendly RGB colors for model series;
heatmaps retain a blue intensity scale to encode cell counts or row-normalized recall.

The checkpoints are approximately 83–107 MiB each and are ignored by Git. A fresh
clone needs the matching checkpoints and dataset to run inference or reproduce the
metrics. Prediction paths are relative to the dataset root.

## Model-specific configurations

The package trainer and applications require an explicit configuration. The
per-backbone presets are in [`../configs/comparison/`](../configs/comparison/); each
defines its own model, learning rates, and output directory. The presets are
forward-looking trainer settings and may differ from the recorded runs' metadata.

The older unseeded ConvNeXt-Tiny notebook history is preserved separately under
[`../results/legacy/`](../results/legacy/). Do not combine it with the three-model
comparison.
