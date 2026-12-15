# Project scripts

All generated charts use the shared solid, colorblind-friendly RGB palette in
`src/satscene/plot_style.py`. PNG exports are opaque RGB images; PDF and SVG outputs
retain the same colors.

## Data

- `download_data.sh` downloads the dataset used by the project.
- `audit_split_duplicates.py` reports exact and perceptual-hash matches across
  train, validation, and test splits.
- `run_seed_sweep.py` repeats training across seeds and writes an aggregate
  `seed_summary.json`.

Run the data audit and seed sweep from the repository root as modules:

```sh
python -m scripts.audit_split_duplicates
python -m scripts.run_seed_sweep --config configs/comparison/convnextv2_tiny.yaml
```

## Figures and evaluation

- `figures/make_paper_figures.py` regenerates the publication comparisons as PNG,
  PDF, and SVG under `runs/figures`, writes aggregate test metrics to
  `runs/comparison/test/metrics.csv`, and refreshes the manuscript-ready PDF copies in
  `paper/figures`.
- `figures/plot_training_history.py` plots the history JSON from a single training
  run, for example `runs/convnextv2_tiny/training/history.json`.
- `figures/plot_run_evaluation.py` creates the comparison SVG dashboard under
  `runs/figures`.
- `figures/make_figures.py` recreates historical figures from
  `results/legacy/convnext_tiny/training/history.json`.

Run Python scripts from the repository root so their relative input and output
paths resolve consistently.

Generate the paper comparison figures with:

```sh
python -m scripts.figures.make_paper_figures
```
