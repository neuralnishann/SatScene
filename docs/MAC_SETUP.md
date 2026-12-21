# SatScene on macOS

The full SatScene Studio can run in a browser or inside a native macOS or Windows
desktop window. The native Studio launcher embeds the existing FastAPI interface in
the platform web view, so Dashboard, Model Lab, Analysis, Detection, and the Satellite
Imagery Analyst open in one desktop window without launching Safari or Chrome. The separate
`satscene.desktop` command remains a compact native Cocoa image-classification tool.
On Apple Silicon, PyTorch can use MPS and the optional local Qwen model runs through
MLX. Intel Macs use CPU inference. First-time model downloads require internet access.

## Download the macOS installer

Download the latest [SatScene Studio DMG](https://github.com/neuralnishann/SatScene/releases/latest)
for your Mac's processor (**arm64** for Apple Silicon or **x86_64** for Intel), open it,
and double-click the single **Install SatScene Studio.app** icon. The graphical installer
sets up a private Python 3.12 environment and installs the application packages, then
creates and opens `~/Applications/SatScene Studio.app`. It uses an existing Python
runtime when available or downloads one if needed. Administrator access is not required;
an internet connection is required. Apple Silicon installs MLX; Intel Macs skip MLX.
The installer downloads the three Model Lab classifier checkpoints from the pinned
`Zayn/SatScene` Hugging Face revision and validates their checksums, metadata, and
loadability. On Apple Silicon it also downloads and verifies the Qwen2.5-VL model
(about 5.6 GB); the Qwen runtime is checked during setup, and the model itself loads
into memory the first time the local AI agent is used. Keep the Mac connected to the
internet and allow at least 7 GB of free disk space for the first install. Each step
shows live progress and a green success indicator; a failed download or verification
stops installation and is shown in the activity log. Intel Macs install the classifiers
but skip Qwen because MLX is Apple-Silicon-only. The installer animates the SatScene
globe while setup runs.

The DMG is currently unsigned and not notarized. If Gatekeeper blocks the installer or
app, Control-click it, select **Open**, and confirm. To build the disk image locally,
run `bash scripts/build_macos_dmg.sh` on macOS; it builds for the current Mac's
architecture. Publishing a GitHub release builds and attaches separate Apple Silicon
and Intel DMGs.

## 1. Install Python and project dependencies

Install Python 3.11, then run these commands from the project folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e '.[studio,studio-desktop,workbench,detection,local-ai]'
```

Keep the `.venv` environment active when running SatScene. The `studio-macos` extra
is retained as a compatibility alias; `studio-desktop` installs pywebview for the
native macOS or Windows window. The `local-ai` extra installs MLX / MLX-VLM on
supported Apple Silicon environments.

## 2. Download the dataset

Configure Kaggle credentials in `~/.kaggle/kaggle.json` or set `KAGGLE_USERNAME` and
`KAGGLE_KEY`, then download the dataset:

```bash
bash scripts/download_data.sh
```

The expected root is `data/Remote Sensing Data.v2i.yolov8`, containing `data.yaml` and
`train`, `valid`, and `test` directories with `images/` and `labels/` subdirectories.
If the extracted directory has another name, change `data.root` in the configuration
you use to point to the directory containing `data.yaml`.

## 3. Final three-model comparison

The archived comparison used the supplied 700/200 train/validation split, seed 42,
10 epochs, batch size 16, AdamW with learning rate `3e-4` and weight decay `1e-4`,
train-only horizontal and vertical flips and 90-degree rotations (each probability
0.5), and best-checkpoint selection by validation macro-F1. The 100-image test split
was not used for this comparison. These are single-run validation results, not
repeated-seed estimates:

| Model | Input size | Best epoch | Validation accuracy | Macro-F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| ConvNeXtV2-Tiny (`convnextv2_tiny.fcmae_ft_in1k`) | 224 | 9 | 80.0% (160/200) | 0.7881 | 0.7876 |
| SwinV2-Tiny (`swinv2_tiny_window8_256.ms_in1k`) | 256 | 10 | 79.5% (159/200) | 0.7817 | 0.7770 |
| DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) | 224 | 10 | 38.0% (76/200) | 0.3049 | 0.3441 |

Detailed metrics and diagnostics are in [`../runs/README.md`](../runs/README.md). The
three trained checkpoints are present in this workspace and their model metadata
matches their run configurations. Each is ignored by Git due to its size, so a fresh
clone may not contain them. Their paths are:

```text
runs/convnextv2_tiny/best_model.pth
runs/swinv2_tiny_window8/best_model.pth
runs/dinov2_vit_small/best_model.pth
```

The repository has one configuration per comparison backbone in
`configs/comparison/`. Pass the selected model's YAML explicitly; the training and
application commands do not assume a default configuration.

## 4. Train a model from its configuration

```bash
python -m satscene.train --config configs/comparison/convnextv2_tiny.yaml
```

Use `swinv2_tiny_window8.yaml` or `dinov2_vit_small_patch14.yaml` to train the other
backbones. Each YAML supplies its own optimizer rates and output directory. Training
needs the local dataset and may download pretrained weights on first use. CPU training
can take a long time.

## 5. Launch an application with a checkpoint

For the strongest result in the saved comparison, launch the available ConvNeXtV2-Tiny
checkpoint:

```bash
python -m satscene.app --config configs/comparison/convnextv2_tiny.yaml \
  --checkpoint runs/convnextv2_tiny/best_model.pth
```

To use SwinV2-Tiny or DINOv2, replace the path with the corresponding checkpoint from
Section 3. The browser opens at `http://127.0.0.1:7860`. Upload an image and select
**Analyze image** to see ranked predictions, confidence, and suggested follow-up.
**Clear all** resets the image and report. Pass `--port 7861` to use another port;
`--share` creates a public Gradio link. Press Control-C in Terminal to stop the app.

To use the native macOS app with the same checkpoint, run:

```bash
python -m satscene.desktop --config configs/comparison/convnextv2_tiny.yaml \
  --checkpoint runs/convnextv2_tiny/best_model.pth
```

Change the checkpoint path to use either of the other comparison models. The desktop
app accepts an image by file picker or drag and drop. Both interfaces load model
architecture and image size from checkpoint metadata.

### Full interactive Studio in a native macOS window

To open the complete SatScene Studio as a Mac desktop application window, run from
the repository root with the project virtual environment active:

```bash
satscene-studio-desktop
```

The same launcher is available as a Python module:

```bash
python -m satscene.studio_desktop
```

The native window embeds Studio's existing frontend using macOS WebKit. It includes
the Dashboard, Model Lab, Analysis / AOI mapping, date comparison, Detection,
Satellite Imagery Analyst, and Agent Context workspaces. The FastAPI backend runs
locally in the same process environment and binds only to `127.0.0.1`; by default it
chooses an available port and shuts down when the desktop window closes. Nothing is
published to the network and no external browser window is opened.

The desktop window also provides native File, Edit, View, and Help menus, plus a
Preferences panel for appearance and Studio scratch storage. Map views have visible
zoom controls; `⌘+` / `⌘−` zoom and `⌘0` restores the map's starting zoom. `⌘K`
opens the command palette, `⌘,` opens Preferences, and `Esc` closes the active dialog.
The Windows desktop build uses the same menus, controls, and shortcuts with `Ctrl`
instead of `⌘`.

Optional controls:

```bash
satscene-studio-desktop --port 8000 --width 1500 --height 1000
satscene-studio-desktop --debug
```

Use `--debug` only when inspecting the embedded WebKit view. This command-line launcher is a native window shell around the existing web frontend.
The downloadable `.app` installer is documented above.

To compare all three saved models on one uploaded image in the browser app, run:

```bash
python -m satscene.app --config configs/comparison/convnextv2_tiny.yaml \
  --compare-checkpoints \
  runs/convnextv2_tiny/best_model.pth \
  runs/swinv2_tiny_window8/best_model.pth \
  runs/dinov2_vit_small/best_model.pth
```

Upload an image once to see each model's confidence-ranked predictions side by side.
The app loads all three checkpoints and analyzes the image with each model in turn.
Use `--compare-checkpoints` with exactly three checkpoint paths; it cannot be combined
with `--checkpoint`.

To compare the same three models in the native macOS desktop app, run:

```bash
python -m satscene.desktop --config configs/comparison/convnextv2_tiny.yaml \
  --compare-checkpoints \
  runs/convnextv2_tiny/best_model.pth \
  runs/swinv2_tiny_window8/best_model.pth \
  runs/dinov2_vit_small/best_model.pth
```

Choose or drag in one image and the three models automatically show their top
predictions, confidence, and ranked alternatives side by side. Inference runs in the
background so the desktop UI remains responsive. The existing `--checkpoint` option
continues to launch a single model, which still requires selecting **Analyze image**.

## 6. Evaluate a held-out test split

Only evaluate after model selection is finished:

```bash
python -m satscene.evaluate --config configs/comparison/convnextv2_tiny.yaml --split test \
  --checkpoints \
  runs/convnextv2_tiny/best_model.pth \
  runs/swinv2_tiny_window8/best_model.pth \
  runs/dinov2_vit_small/best_model.pth
```

This evaluates the same held-out split with all three checkpoints in one run. Each model's `metrics.json`, `predictions.csv`, and `confusion.png` are saved under
`runs/<model>/test/`; validation evaluation writes the equivalent files under
`runs/<model>/validation/`. For a single checkpoint, `--output-dir` can still be used
to choose the run directory. Keep test results separate from model selection.
The existing files in `iodata/sample_output/` record 86% accuracy, macro-F1 0.783, and
balanced accuracy 0.777 on 100 test images. They do not record the model/checkpoint
identity and are not test metrics for the archived three-model comparison. The test
split has already been evaluated, so it is not a blind final assessment.

## Troubleshooting

- **Checkpoint not found:** use one of the exact paths listed in Section 3 and confirm
  the `.pth` file is present. The default command without `--checkpoint` looks for the
  separate `runs/convnext_tiny/best_model.pth` and will fail until that model is trained.
- **No labeled images found:** check `data.root`, split folder names, and YOLO label
  text files beside the images under each split's `labels/` directory.
- **MPS unavailable:** PyTorch falls back to CPU. Check with
  `python -c 'import torch; print(torch.backends.mps.is_available())'`.
- **Port 7860 is occupied:** pass `--port 7861` to the browser app.
- **Kaggle download fails:** verify the credentials and dataset access.

The supplied images are non-georeferenced JPEGs. SatScene classifies image content; it
does not read coordinates or run NDVI, DEM, or other GIS analyses.
