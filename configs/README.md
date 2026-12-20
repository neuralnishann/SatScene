# Training configurations

- `comparison/` keeps one CLI preset per backbone: ConvNeXtV2-Tiny, SwinV2-Tiny,
  and DINOv2 ViT-S/14. Select the YAML for the model you intend to train.
- The comparison presets assign explicit backbone and classifier-head learning rates:

  | Backbone | Backbone LR | Head LR | Warm-up | Early stopping |
  | --- | ---: | ---: | ---: | ---: |
  | ConvNeXtV2-Tiny | `1e-4` | `1e-4` | 3 epochs | patience 4 |
  | SwinV2-Tiny | `1e-4` | `1e-4` | 3 epochs | patience 4 |
  | DINOv2 ViT-S/14 | `1e-5` | `3e-4` | 1 epoch | none |

  The recorded SwinV2 comparison run used `3e-4`/`3e-4` with weight decay `1e-4`
  and no warm-up; the preset here carries a planned revision (lower rate, higher
  weight decay, warm-up, early stopping) that has not been executed as a recorded
  run. The [DINOv2 paper](https://arxiv.org/abs/2304.07193)
  reports `1e-3` for self-supervised pretraining at batch size 2048; that is not a
  directly transferable supervised fine-tuning rate for this 700-image dataset. The
  recorded runs define one run per backbone, with no extra DINOv2 learning-rate,
  loss, or optimizer-recipe variants beyond the settings in each run's `config.json`.

- Key placement matters and is enforced: `warmup_epochs`, `warmup_start_factor`,
  and `min_lr` belong under `optim:`, while `early_stopping_patience` and
  `early_stopping_min_delta` belong under `train:`. The loader
  (`satscene.config.load_config`) rejects unknown or misplaced keys instead of
  silently ignoring them.

Run a comparison preset from the repository root, for example:

```bash
python -m satscene.train --config configs/comparison/convnextv2_tiny.yaml
```

Replace the config path with `swinv2_tiny_window8.yaml` or
`dinov2_vit_small_patch14.yaml` to train the other backbones.
The `--config` argument is required for training, evaluation, and application
commands. The tools do not select a model or configuration implicitly.

The local dataset must be available at the configured `data.root`, or that path must be
updated.

These are presets for the package trainer, not exact reproduction manifests for the
recorded runs. The archived runs' recorded metadata remains in
`runs/<model-run>/config.json`; training code, dependency versions, hardware, and
randomness can also affect results.
