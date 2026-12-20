# Historical results archive

This directory is reserved for historical experiments that are not part of the current
three-model comparison. The archived ConvNeXt-Tiny run is organized by artifact type:

```text
legacy/convnext_tiny/
└── training/
    ├── history.json
    └── figures/
        ├── class_distribution.png
        └── training_curves.png
```

The log is a manual transcription of saved cell outputs from the original
`notebooks/GIS_project_original.ipynb` Colab/GPU run. It records an older
`convnext_tiny.fb_in22k_ft_in1k` experiment with batch size 32 and 224-pixel input.
It was unseeded, and training metrics were measured with augmentation enabled. The
figures are regenerated with `python -m scripts.figures.make_figures`.

Current model-comparison runs are under [`../runs/`](../runs/), with each run split into
`training/`, `validation/`, and `test/` artifacts. These historical and current runs
must not be combined into a single ranking.
