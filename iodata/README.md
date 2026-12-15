# Sample input and output

This folder demonstrates SatScene's image, geospatial, and evaluation-output formats.
The original sample image is from the supplied 100-image test split; its YOLO
annotation assigns it the label Desert. A second input is a Moscow-area satellite
GeoTIFF fetched from Esri World Imagery for demonstration.

## Included files

- `sample_input/`: the original test image and annotation, plus
  `moscow_satellite_demo.tif`, an 1100 × 618, three-band EPSG:4326 Moscow-area
  mosaic. Imagery attribution and download/AOI metadata are embedded in the GeoTIFF.
- `sample_output/prediction.csv`: the image's prediction row. It records Desert as
  the predicted class, matching the true label, at 99.61% confidence.
- `sample_output/metrics_test.json`: aggregate metrics for a 100-image test evaluation:
  86.0% accuracy (86/100; 95% Wilson CI 77.9–91.5%), macro-F1 0.783, balanced
  accuracy 0.777, and top-3 accuracy 95.0%.
- `sample_output/confusion_test.png`: confusion matrices, per-class F1 scores, and a
  reliability diagram for that evaluation.
- `sample_output/moscow_scene_classes.tif`: georeferenced class-ID output from
  `convnextv2_tiny` for the Moscow mosaic.
- `sample_output/moscow_tile_predictions.csv`: per-tile predictions and geographic
  coordinates from the same AOI analysis. The 15 tiles were classified as Agriculture
  (6), Forest (1), and Grassland (8); these are model predictions, not ground truth.

The Moscow imagery was fetched on 2026-12-01 at zoom 11 for requested AOI
`37.40, 55.62, 37.85, 55.88`; all 16 source tiles were fetched successfully.
Attribution: Imagery © Esri, Maxar, Earthstar Geographics (evaluation use).

The evaluation files do not record the model or checkpoint identity. Do not attribute
these test metrics to one of the three archived comparison checkpoints without
independent provenance. The comparison results in [`../runs/README.md`](../runs/README.md)
are validation-only. The supplied test split has already been evaluated and is no
longer a blind final assessment.

The complete image dataset is not included; it remains under `data/` when downloaded
locally. To generate evaluation outputs for a checkpoint, run:

```bash
python -m satscene.evaluate --config configs/comparison/convnextv2_tiny.yaml --split test \
  --checkpoint /path/to/best_model.pth
```

Evaluation writes metrics, predictions, and diagnostic outputs to the configured
run directory. This command does not reproduce the archived files unless the same
checkpoint and evaluation setup are supplied.
