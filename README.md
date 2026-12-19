<div align="center">

<h1>Satellite Imagery Classification using Deep Learning</h1>
<br>
<h1>SatScene: Seeing Scenes from Above via Pretrained Deep Learning for Satellite Scene Recognition</h1>

**S M Gazzali Arafat Nishan**<br>
*Faculty of Computer Science, National Reserach University of Higher School of Economics, HSE University, Moscow, Russia*

<br>

[<img alt="Package version 0.1.0" src="https://img.shields.io/badge/version-0.1.0-blue">](pyproject.toml)
[<img alt="MIT license" src="https://img.shields.io/badge/license-MIT-brightgreen">](LICENSE)
[<img alt="Python 3.10 or later" src="https://img.shields.io/badge/python-%3E%3D3.10-yellow">](pyproject.toml)
[<img alt="1,000 images and 14 classes" src="https://img.shields.io/badge/dataset-1%2C000%20images%20%7C%2014%20classes-purple">](#2-dataset-and-label-construction)
[<img alt="Three pretrained model backbones" src="https://img.shields.io/badge/models-3%20backbones-blueviolet">](#32-model-comparison)
[<img alt="RGB image classification" src="https://img.shields.io/badge/input-RGB%20images-orange">](#1-project-scope)
[<img alt="Pytest test suite" src="https://img.shields.io/badge/tests-pytest%20suite-success">](#85-run-the-applications-and-tests)
[<img alt="Citation metadata" src="https://img.shields.io/badge/citation-CFF-informational">](CITATION.cff)
[<img alt="Quick start" src="https://img.shields.io/badge/quick%20start-install%20%26%20run-007ec6">](#85-run-the-applications-and-tests)
[<img alt="Experimental results" src="https://img.shields.io/badge/results-model%20comparison-6f42c1">](#5-results)
[<img alt="Algorithms and methods" src="https://img.shields.io/badge/methods-algorithms%20%26%20math-0052cc">](#34-algorithm-pseudocode-and-implementation-correspondence)
[<img alt="Project documentation" src="https://img.shields.io/badge/docs-guides%20%26%20setup-008672">](#project-documentation)
[<img alt="Dataset source and provenance" src="https://img.shields.io/badge/data-source%20%26%20provenance-8a2be2">](resources/README.md)
[<img alt="Archived model runs" src="https://img.shields.io/badge/runs-metrics%20%26%20diagnostics-brown">](runs/README.md)

</div>

## Abstract

SatScene is research software for image-level scene classification in overhead RGB
imagery. It converts object-detection annotations into image-level targets, fine-tunes
pretrained classifiers, evaluates selected checkpoints, and exposes ranked predictions
through a shared inference engine, local analyst applications, and command-line tools.
The newer FastAPI-backed SatScene Studio adds an HTTP API and single-page interface,
with DuckDB persistence for geospatial sessions and analyst review; the Streamlit
Workbench remains available as a separate interface. We compare ConvNeXtV2-Tiny,
SwinV2-Tiny, and DINOv2 ViT-S/14 on a 1,000-image, 14-class dataset. ConvNeXtV2-Tiny
achieves 80.0% validation accuracy
and 0.799 macro-F1 in its recorded run, with the three backbones finishing within
78–80% validation accuracy under per-run optimizer settings. Each backbone was
trained once with one seed;
these results do not establish a stable ranking or geographic generalization. The
repository provides the code, configurations, metrics, and documentation needed to
inspect the project-scale workflow. Exact reproduction additionally requires the
matching dataset, checkpoints, and software environment, which are not fully archived.

**Keywords —** remote sensing; satellite imagery; scene classification; transfer
learning; ConvNeXt; Swin Transformer; DINOv2; decision support

**Dataset provenance:** [source and export details](resources/README.md) ·
**Software citation:** [CITATION.cff](CITATION.cff)

## Contents

- [1. Project scope](#1-project-scope)
- [2. Dataset and label construction](#2-dataset-and-label-construction)
- [3. Methods](#3-methods)
- [3.4 Algorithm pseudocode and implementation correspondence](#34-algorithm-pseudocode-and-implementation-correspondence)
- [4. Experimental protocol](#4-experimental-protocol)
- [5. Results](#5-results)
- [6. Discussion](#6-discussion)
- [7. Limitations](#7-limitations)
- [8. Reproducibility and use](#8-reproducibility-and-use)
- [8.5 Run the applications and tests](#85-run-the-applications-and-tests)
- [9. Software and archive contents](#9-software-and-archive-contents)
- [References and licenses](#references-and-licenses)

## 1. Project scope

SatScene studies image-level land-use scene classification using a small remote-sensing
dataset. The complete workflow is: obtain and inspect the supplied data; derive
single-image targets from YOLO annotations; prepare RGB inputs; fine-tune and select
models using validation data; evaluate selected checkpoints; and expose image-level
predictions through local decision-support interfaces. The repository has two training
workflows: the notebook's three-backbone scientific comparison and the configurable
package trainer. Their settings and checkpoints are separate and should not be confused.

The supplied images are ordinary JPEGs without coordinates, a coordinate reference
system, geotransforms, or multispectral bands, so the benchmark experiments analyze
image appearance only and cannot evaluate geographic generalization. Separately, the
Workbench and Studio can classify georeferenced GeoTIFFs or fetched RGB imagery and
export mapped results. They do not calculate NDVI, read elevation data, or execute
their advisory follow-up suggestions.

### Project contributions and scope

This repository's contribution is an integrated, inspectable workflow rather than a
new neural-network architecture or a new satellite dataset:

1. It documents the conversion from object-level YOLO labels to one image-level target,
   including the tie and missing-label rules.
2. It provides one comparable fine-tuning protocol for three pretrained backbones,
   plus a distinct configurable package trainer.
3. It records validation and test metrics, class-level diagnostics, and implementation
   references, while stating the limits of one-seed evaluation on proxy labels.
4. It connects trained classifiers to a shared inference engine, browser applications,
   command-line tools, geospatial workflows, and auditable analyst review. Suggestions
   and AI-generated narratives are advisory, not automated GIS actions.

The results are a project-scale baseline, not a claim of state-of-the-art performance.
The benchmark dataset and pretrained weights are third-party resources; this project
does not claim ownership of them.

### 1.1 End-to-end project pipeline

SatScene separates model development from inference and analyst workflows. The
research path trains image-level classifiers from proxy labels, while the detector
is trained separately on the original YOLO bounding-box annotations. At runtime,
the shared inference engine feeds the CLI, Streamlit Workbench, and FastAPI Studio.
The Satellite Imagery Analyst combines selected imagery with available model outputs
and session context to produce advisory, human-reviewable explanations.

```text
                         DATA AND MODEL DEVELOPMENT
                         ==========================

YOLO dataset export
(images + object bounding boxes + class IDs)
       |
       +-----------------------------------+
       |                                   |
       v                                   v
IMAGE-LEVEL CLASSIFICATION             OBJECT DETECTION
       |                                   |
dominant-object proxy label           original YOLO boxes/classes
       |                                   |
train / validation / test splits      YOLO detector training
       |                                   |
       v                                   v
ConvNeXtV2-Tiny                       detector checkpoint
SwinV2-Tiny                           (runs/detector/)
DINOv2 ViT-S/14
       |
validation-selected checkpoints
+ evaluation / calibration artifacts
       |
       +-------------------------------+
                                       |
                                       v
                              RUNTIME MODEL REGISTRY
                              =====================
                         explicit run or auto-selection
                                       |
                                       v
                              SHARED INFERENCE ENGINE
                         resize / normalize / predict
                         raw + calibrated class scores
                         top-3 classes + review flag
                                       |
              +------------------------+------------------------+
              |                        |                        |
              v                        v                        v
         CLI / batch             STREAMLIT WORKBENCH        FASTAPI STUDIO
                                -------------------        --------------
                                batch classification       single-page web UI
                                GeoTIFF tiling / AOI       image classification
                                map products               YOLO detection
                                date comparison            AOI / date comparison
                                .satproj review            DuckDB sessions
                                analyst corrections        GeoJSON / review
                                                           |
                                                           v
                                             SATELLITE IMAGERY ANALYST
                                             ========================
                                             selected image or AOI tile
                                                       |
                                  +--------------------+-------------------+
                                  |                    |                   |
                                  v                    v                   v
                             image pixels        classifier output    YOLO output
                                                  top-k / scores       boxes / labels
                                  |                    |                   |
                                  +--------------------+-------------------+
                                                       |
                                             active session context
                                       class mix / confidence / flags /
                                            change and run metadata
                                                       |
                                                       v
                                             LOCAL QWEN2.5-VL-7B
                                               via MLX on Apple
                                                       |
                                                       v
                                             grounded natural-language
                                             explanation and caveats
                                                       |
                                                       v
                                             analyst review / decision
                                             (no automatic label edits
                                               or GIS modifications)

DEPLOYMENT
----------
Native Apple Silicon: Studio + local MLX/Qwen vision-language assistant.
Docker Compose: CPU Studio API; MLX/Qwen is not included in the container.
```

**Analyst evidence flow:** The user attaches an image or selects a classified image
or AOI tile. Studio resolves the managed image reference on the server and supplies
the image to Qwen. When available, classifier scores, YOLO candidate regions, and
aggregate session statistics are added as separate context. Session-level statistics
are not assumed to describe an individual attached image. Qwen's response is advisory:
visual observations, model predictions, and uncertainty should remain distinguishable,
and an analyst must verify important conclusions.

**Important distinction:** The image-level classifier is trained using dominant-object
proxy labels derived from YOLO annotations. The separate detector predicts annotated
regions. Neither output is verified ground truth, and detector boxes should not be
interpreted as a complete inventory of real-world objects.

### Docker Studio quick start

Start Docker Desktop or the Docker Engine, then run this from the repository root:

```bash
APP_UID="$(id -u)" docker compose up --build
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Compose binds the port to
localhost only, so other machines cannot access it by default. Press `Ctrl+C` to
stop the foreground service, or use `docker compose down` from another terminal.
Studio is intended for trusted local use and does not authenticate individual
users; do not publish the port to a network or expose it through a remote proxy.
The image runs as a non-root user; `APP_UID` lets it write to the host-mounted
`runs/` directory. The `data/` mount is read-only. The container filesystem is
read-only except for `/tmp` and the `runs/` mount.
The container serves CPU-based Studio; put at least one classifier checkpoint
under `runs/` before using model inference. The default Linux image does not
include MLX/Qwen chat or the optional YOLO detection dependency.

The base image is pinned by digest and Python dependencies are hash-locked in
`requirements-docker.lock`. Regenerate the dependency lock after editing
`requirements-docker.in` or `pyproject.toml`:

```bash
uv pip compile pyproject.toml requirements-docker.in --extra studio \
  --python-version 3.12 --universal --generate-hashes --torch-backend cpu \
  --output-file requirements-docker.lock
```

The three classifier checkpoints are stored under
`runs/convnextv2_tiny/`, `runs/swinv2_tiny_window8/`, and
`runs/dinov2_vit_small/`. The detector checkpoint is a separate
`runs/detector/scene/weights/best.pt` YOLO model; it predicts object boxes and is
not a fourth scene-classification backbone. The current local
`models/qwen2.5-vl-7b-instruct-4bit/` directory contains the optional Qwen
vision-language assistant, not a classifier. Model weights and the dataset are
local assets and are not baked into the Docker image or published in Git.

The UI-agnostic registry and prediction engine power the CLI, Streamlit Workbench,
and FastAPI Studio. Studio persists AOI sessions, tile predictions, and review
corrections in `runs/geo.duckdb`; the Workbench's optional `.satproj` SQLite file
is a separate project/session format. The Docker image runs the Studio service with
CPU PyTorch and the `studio` extra. It mounts `data/` and `runs/` from the host but
does not mount `models/`; the MLX assistant is macOS/Apple-Silicon-only and does
not run in the Linux container. Detection in the container also requires the
optional `detection` extra and the detector checkpoint.

The research manuscript and its publication-specific files are kept locally in
`paper/` and are intentionally excluded from GitHub. This README and the project
documentation are the public-facing project description.

The comparison notebook derives labels with the maintained YOLO parser and reports the
resulting class distributions. Each model has one saved run, so the results do not measure
variation across seeds. Checkpoints were selected on validation data and then evaluated
on the test split. Those test results are now reported below; the split has been used and
must not be reused for model selection. The experimental dataset remains image-only;
geospatial classification and review are additional product capabilities, not results
measured by the three-model comparison.

## 2. Dataset and label construction

The source is the [Remote Sensing Satellite Images dataset on Kaggle](https://www.kaggle.com/datasets/umeradnaan/remote-sensing-satellite-images),
distributed in a [Roboflow YOLOv8 export](https://universe.roboflow.com/image-captioning-for-remote-sensingdata-0zids/remote-sensing-data/dataset/2).
The export contains 1,000 images in supplied train, validation, and test splits
(700/200/100) and 14 classes:

> Agriculture · Airport · Beach · City · Desert · Forest · Grassland · Highway · Lake ·
> Mountain · Parking · Port · Railway · River

The export annotations are object detections rather than scene labels [20]. For each image,
the implementation chooses the most frequent class ID in its YOLO annotation file;
ties go to the class appearing first. Images with missing or empty annotation files are
skipped. This provides a single-label classification target, but the dominant detected
object is only a proxy for the overall scene.

The training split is imbalanced: the recorded distribution ranges from 118 City images
to 17 River images (6.9:1). The dataset is not included in Git. Roboflow export metadata
reports CC BY 4.0, but the provenance and license of the underlying imagery have not
been independently verified. Check source records and permissions before reuse or
redistribution at the [dataset export](https://universe.roboflow.com/image-captioning-for-remote-sensingdata-0zids/remote-sensing-data/dataset/2).
Dataset provenance is also recorded in
[`resources/dataset_source.txt`](resources/dataset_source.txt).

An automatic audit of the supplied labels found multiple object classes in 101
training, 27 validation, and 6 test images. The most frequent class count tied in
94, 26, and 6 images, respectively, so the first-annotation tie rule determines
many image-level targets. No image was skipped for a missing or empty label file.
A SHA-256 check found no byte-identical image files shared across the splits; it
does not rule out resized, recompressed, or geographically adjacent near-duplicates.
No manual scene-label audit has been conducted.

## 3. Methods

### 3.1 Image preparation

Images are read as RGB, resized to the model's configured square input size, and
normalized using ImageNet channel statistics. Training augmentation applies horizontal
flip, vertical flip, and random 90-degree rotation, each with probability 0.5. Validation
and evaluation use resize and normalization without random augmentation.

### 3.2 Model comparison

The comparison notebook uses the same supervised image-classification task and
fine-tuning recipe for three pretrained `timm` backbones. A fresh classification head
maps each backbone's image features to the project's 14 scene classes; the optimizer
updates the head and the pretrained backbone.

| Model | Architecture and what it contributes here | `timm` model identifier | Input |
| --- | --- | --- | ---: |
| **ConvNeXtV2-Tiny** | Hierarchical convolutional stages combine local texture with progressively larger spatial features. ConvNeXtV2 adds Global Response Normalization (GRN) to ConvNeXt blocks [2]. | `convnextv2_tiny.fcmae_ft_in1k` | 224 × 224 |
| **SwinV2-Tiny** | Hierarchical vision Transformer with local-window attention, shifted windows, and patch merging [4]. | `swinv2_tiny_window8_256.ms_in1k` | 256 × 256 |
| **DINOv2 ViT-S/14** | Global self-attention over 14 × 14-pixel patch tokens, initialized from self-supervised DINOv2 features (`lvd142m`; [6]). | `vit_small_patch14_dinov2.lvd142m` | 224 × 224 |

The DINOv2 pretrained configuration declares a 518-pixel input. The comparison
notebook constructs this model with a 224-pixel input. In the inspected `timm` 1.0.30
installation, the DINOv2 checkpoint filter resamples the learned positional embeddings
to the resulting 16 × 16 patch grid. The archived run configuration does not record
the `timm` version, so this inspection cannot establish which precise loader version
was used for that run. The input-resolution change was not evaluated as a separate
factor, so its effect on the DINOv2 result is unknown.

The recorded comparison gives each backbone its own optimizer settings rather than one
common learning rate; no systematic per-model sweep was performed. Each run used
seed 42 and a 25-epoch budget, and its exact settings are archived in the run's
`config.json`:

| Run | Backbone LR | Head LR | Weight decay | Warm-up | Early stopping | Beyond the shared flips/rot90 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| ConvNeXtV2-Tiny | `1e-4` | `1e-4` | `1e-3` | 3 epochs | patience 4 (stopped at epoch 11) | color jitter 0.3, blur 0.2 |
| SwinV2-Tiny | `3e-4` | `3e-4` | `1e-4` | 0 | none (25 epochs) | — |
| DINOv2 ViT-S/14 | `1e-5` | `3e-4` | `0.05` | 1 epoch | none (25 epochs) | rot90 p=0.75, color jitter 0.5, blur 0.2, class-weighted loss |

All three runs share the task, splits, batch size 16, and best-checkpoint selection by
validation macro-F1. The DINOv2 learning-rate split matters: an earlier run of the same
backbone with one uniform `3e-4` rate reached only 38.0% validation accuracy, which is
why per-backbone rates are now recorded with each run. The notebook also includes
expanded dataset diagnostics, validation saliency panels, and a test-split report.

#### Architecture overview

**ConvNeXtV2-Tiny [2]** — hierarchical convolutional stages with GRN in the
ConvNeXtV2 blocks. The architecture builds on ConvNeXt [1].

**Swin Transformer V2-Tiny [4]** — hierarchical shifted-window attention, with
patch merging between stages; its shifted-window design follows Swin Transformer [3].

**DINOv2 ViT-S/14 [6]** — global self-attention over patch tokens, initialized
from self-supervised DINOv2 features. The Transformer patch-token formulation is
introduced in ViT [5].

#### Comparison training pipeline

```text
YOLO export + image files
  → one image label: most frequent annotated class (ties: first class encountered)
  → train/validation loaders; RGB resize + ImageNet normalization
  → train-only random horizontal/vertical flips and 90° rotations (p = 0.5 each)
  → pretrained backbone + new 14-class head
  → cross-entropy fine-tuning (AdamW, per-run rates; see the table above)
  → validation after each epoch; cosine learning-rate schedule
  → save the checkpoint with the highest validation macro-F1
  → compare accuracy, macro-F1, balanced accuracy, top-3 accuracy,
    calibration, and per-class errors
```

The recorded run configurations specify seed 42, batch size 16, and a 25-epoch
budget; the ConvNeXtV2-Tiny run stopped early at epoch 11 under patience 4. Each run
uses validation macro-F1 only to select the best checkpoint.
The input is 224 × 224 for ConvNeXtV2 and DINOv2, and 256 × 256 for SwinV2. The
augmentation and ImageNet-normalization pipeline is shared; only resize dimensions vary. Training uses
the 700-image train split and model selection uses the 200-image validation split. The
100-image test split was not used to select these comparison checkpoints and has since
been evaluated for each saved checkpoint. See
[`src/satscene/data.py`](src/satscene/data.py) for transforms and loaders and
[`notebooks/GIS_project_original.ipynb`](notebooks/GIS_project_original.ipynb) for the
comparison training code. The notebook reports 700 labeled training images, 200 labeled
validation images, and no skipped images for those splits. The saved configurations and
epoch histories document one run per model; repeat seeds before claiming a dependable
ranking.

ConvNeXtV2 extends the modernized ConvNet design of ConvNeXt [1,2], using local
convolutions and hierarchical feature maps. SwinV2 [3,4] uses shifted-window attention
to communicate spatial context with fewer pairwise interactions than global attention
at high token counts. ViT introduced the patch-token Transformer formulation [5], and
DINOv2 supplies self-supervised visual representations [6]. These are different
inductive biases for aerial scenes, not guarantees of performance: the results below
measure these exact pretrained checkpoints under this small-data fine-tuning setup.

### 3.3 Mathematical formulation

All three comparison systems implement an image-to-class mapping. Given normalized
image $\mathbf{x}$, pretrained backbone $f_{\boldsymbol{\theta}}$, and a 14-class
linear head, the model produces logits $\mathbf{z}$ and class probabilities $\mathbf{p}$:

$$
\mathbf{h}=f_{\boldsymbol{\theta}}(\mathbf{x}),\qquad
\mathbf{z}=\mathbf{W}\mathbf{h}+\mathbf{b}\in\mathbb{R}^{14},
$$

$$
p_c=\frac{\exp(z_c)}{\sum_{j=0}^{13}\exp(z_j)},\qquad
\hat{y}=\arg\max_{c\in\{0,\ldots,13\}}p_c.
$$

For a batch of `B` labeled images, fine-tuning minimizes multiclass cross-entropy:

$$
\mathcal{L}_{\mathrm{CE}}
=-\frac{1}{B}\sum_{i=1}^{B}\log p_{i,y_i}
=\frac{1}{B}\sum_{i=1}^{B}\left[-z_{i,y_i}
+\log\!\left(\sum_{c=0}^{13}\exp(z_{i,c})\right)\right].
$$

The comparison uses AdamW [7] with the per-run learning rates and weight decay
recorded in each run's `config.json`, and cosine annealing [8] over the epoch budget.
The per-epoch learning rate follows

$$
\eta_t=\eta_{\min}+\frac{\eta_0-\eta_{\min}}{2}
\left[1+\cos\!\left(\frac{\pi(t-1)}{T_{\max}}\right)\right],\qquad
t=1,\ldots,E,\quad T_{\max}=E,\quad \eta_{\min}=0,
$$

where $E$ is the run's epoch budget; recorded warm-up epochs precede the cosine decay.
Thus each run starts epoch 1 at $\eta_0$ and advances the scheduler after each
epoch. The checkpoint rule is
$t^\star=\arg\max_{t\in\{1,\ldots,E\}}\mathrm{F1}_{\rm macro}
(\mathcal{D}_{\rm val};\theta_t)$; ties retain the earlier checkpoint because
the implementation saves only on a strict improvement. This is model selection
on validation data, not an unbiased estimate of generalization.

The architectures have different feature interaction costs. ConvNeXtV2 uses local
convolutions in four hierarchical stages (Tiny depths `3, 3, 9, 3`) and global
channel response normalization. SwinV2 uses self-attention within windows of $M\times M$
tokens [3,4], alternates shifted windows, and merges patches between stages. At a stage
with $N$ tokens and feature width $d$, window attention has pairwise-attention cost
approximately $\mathcal{O}(NM^2d)$, while global attention has $\mathcal{O}(N^2d)$.
DINOv2 ViT-S/14 [6] uses global attention over patch tokens: a $224\times224$
input gives $(224/14)^2=256$ patch tokens, plus one class token, for sequence
length $N=257$. Its attention interaction term scales as $\mathcal{O}(N^2d)$ per
block. These costs describe attention
interactions, not full end-to-end FLOPs; projections, MLPs, convolution, and feature
width also contribute. Full block equations, metric definitions, and derivations are
in [Mathematical foundations](docs/MATHEMATICAL_METHODS.md).

For class $c$, precision is $\mathrm{TP}_c/(\mathrm{TP}_c+\mathrm{FP}_c)$, recall is
$\mathrm{TP}_c/(\mathrm{TP}_c+\mathrm{FN}_c)$, and
$\mathrm{F1}_c=2\,\mathrm{precision}_c\,\mathrm{recall}_c/(\mathrm{precision}_c+\mathrm{recall}_c)$.
Macro-F1 is the unweighted mean of the 14 class F1 scores; balanced accuracy is the
mean class recall. The accuracy interval uses the Wilson score method [11,12]. For example,
the latest saved validation reports give ConvNeXtV2-Tiny $160/200=0.800$ accuracy
(95% Wilson CI $[0.739,0.850]$), macro-F1 $0.7990$, and balanced accuracy $0.8183$;
SwinV2-Tiny $157/200=0.785$ accuracy (CI $[0.723,0.836]$), macro-F1 $0.7809$, and
balanced accuracy $0.7817$; and DINOv2 ViT-S/14 $156/200=0.780$ accuracy
(CI $[0.718,0.832]$), macro-F1 $0.7725$, and balanced accuracy $0.7907$. ConvNeXtV2
leads SwinV2 by three validation images ($0.015$ accuracy) and $0.018$ macro-F1, and
DINOv2 trails the leader by $0.027$ macro-F1 while recording the second-highest
balanced accuracy. These single-run results do not establish a stable ranking. Values are from
the per-model reports in [`runs/convnextv2_tiny/validation/metrics.json`](runs/convnextv2_tiny/validation/metrics.json),
[`runs/swinv2_tiny_window8/validation/metrics.json`](runs/swinv2_tiny_window8/validation/metrics.json),
and [`runs/dinov2_vit_small/validation/metrics.json`](runs/dinov2_vit_small/validation/metrics.json).

### 3.4 Algorithm pseudocode and implementation correspondence

These five algorithms summarize the research and runtime procedures shown in the
paper. Algorithm 2 describes the archived notebook comparison; the command-line
trainer is a related but separate configurable implementation. Each algorithm was
checked against its source implementation as listed in the code-correspondence table below.
The pseudocode is set in display mathematics so subscripts, superscripts, fractions,
summations, and square roots render in GitHub's math view. The complete algorithms
are also described in [`docs/MATHEMATICAL_METHODS.md`](docs/MATHEMATICAL_METHODS.md).

#### Algorithm 1 — Convert object annotations to image labels

$$
\begin{aligned}
\textbf{Input:}\quad
  &\mathcal{X}_s,\ \text{same-stem YOLO labels},\
    \mathcal{C}=\{0,\ldots,13\}.\\
\textbf{Output:}\quad
  &\mathcal{D}_s,\ \mathcal{S}_s.\\
\textbf{1.}\quad
  &\mathcal{D}_s\gets\varnothing,\quad\mathcal{S}_s\gets\varnothing.\\
\textbf{2.}\quad
  &\textbf{for }x_i\in\mathrm{sort}_{\rm lex}(\mathcal{X}_s)\textbf{ do}\\
\textbf{3.}\quad
  &\quad a_i\gets(a_{i1},\ldots,a_{iJ_i})
    \quad\text{from the matching label file}.\\
\textbf{4.}\quad
  &\quad\textbf{if the file is absent or }J_i=0\textbf{ then}\\
\textbf{5.}\quad
  &\qquad\mathcal{S}_s\gets\mathcal{S}_s\cup\{x_i\};
    \quad\textbf{continue}.\\
\textbf{6.}\quad
  &\quad n_{ic}\gets\sum_{j=1}^{J_i}\mathbb{1}[a_{ij}=c],
    \quad\forall c\in\mathcal{C}.\\
\textbf{7.}\quad
  &\quad m_i\gets\max_{c\in\mathcal{C}}n_{ic}.\\
\textbf{8.}\quad
  &\quad j_i^\star\gets
    \min\{j\in\{1,\ldots,J_i\}:n_{i,a_{ij}}=m_i\}.\\
\textbf{9.}\quad
  &\quad y_i\gets a_{i,j_i^\star},\quad
    \mathcal{D}_s\gets\mathcal{D}_s\cup\{(x_i,y_i)\}.\\
\textbf{10.}\quad
  &\textbf{return }(\mathcal{D}_s,\mathcal{S}_s).
\end{aligned}
$$

The tie rule is order-sensitive by design: among equally frequent labels, the
first class encountered in the annotation file wins. Box coordinates are parsed
as part of the YOLO row but are not used in the image-level target.

#### Algorithm 2 — Fine-tune and select a checkpoint

$$
\begin{aligned}
\textbf{Input:}\quad
  &\mathcal{D}_{\rm tr},\mathcal{D}_{\rm va},\
    \text{pretrained backbone }m,\ E=25,\ B=16,\ \text{seed}=42.\\
\textbf{Output:}\quad
  &\theta^\star,\ t^\star,\ \mathcal{H}.\\
\textbf{1.}\quad
  &\text{Set Python, NumPy, and PyTorch seeds to }42;\
    \theta\gets(\theta_m,\theta_{\rm head})\text{ from pretrained }m
    \text{ and a 14-class head};\quad\mathcal{H}\gets\varnothing.\\
\textbf{2.}\quad
  &Initialize cross-entropy and AdamW }(\eta_0,\lambda\
    \text{from the run configuration});\quad F^\star\gets-\infty.\\
\textbf{3.}\quad
  &\textbf{for }t=1,\ldots,E\textbf{ do}\\
\textbf{4.}\quad
  &\quad\eta_t\gets\eta_{\min}
    +\frac{\eta_0-\eta_{\min}}{2}
      \left[1+\cos\left(\frac{\pi(t-1)}{E}\right)\right],
    \quad\eta_{\min}=0.\\
\textbf{5.}\quad
  &\quad\text{Shuffle }\mathcal{D}_{\rm tr}\text{ and partition into batches }
    \mathcal{B}_t\text{ of size }B.\\
\textbf{6.}\quad
  &\quad\textbf{for }(X,Y)\in\mathcal{B}_t\textbf{ do}\\
\textbf{7.}\quad
  &\qquad\widetilde X\gets\mathcal{A}(X);
    \ \mathcal{A}\text{ applies horizontal flip, vertical flip, and }90^\circ
    \text{ rotation independently with probability }0.5.\\
\textbf{8.}\quad
  &\qquad\text{Resize to }224,\ 256,\text{ or }224
    \text{ pixels for ConvNeXtV2, SwinV2, or DINOv2; ImageNet-normalize}.\\
\textbf{9.}\quad
  &\qquad p_{ic}\gets\mathrm{softmax}(f_\theta(\widetilde x_i))_c,
    \quad
    \mathcal{L}\gets-\frac{1}{|Y|}
      \sum_{i=1}^{|Y|}\log p_{i,y_i}.\\
\textbf{10.}\quad
  &\qquad\theta\gets
    \mathrm{AdamWStep}(\theta,\nabla_\theta\mathcal{L},
      \eta_t,\lambda).\\
\textbf{11.}\quad
  &\quad\textbf{end for}.\\
\textbf{12.}\quad
  &\quad\text{Evaluate }\mathcal{D}_{\rm va}\text{ without augmentation};
    \quad
    F_t\gets\frac{1}{14}\sum_{c=0}^{13}
      \frac{2P_{t,c}R_{t,c}}{P_{t,c}+R_{t,c}},\\
  &\qquad\text{where }P_{t,c},R_{t,c}\text{ are validation precision and recall
    (zero if the denominator is zero).}\\
\textbf{13.}\quad
  &\quad\textbf{if }F_t>F^\star\textbf{ then }
    (F^\star,\theta^\star,t^\star)\gets
      (F_t,\mathrm{copy}(\theta),t);
    \quad\text{save }\theta^\star.\\
\textbf{14.}\quad
  &\quad\mathcal{H}\gets\mathcal{H}\cup
    \{\text{epoch losses and validation metrics}\};
    \quad\text{advance cosine scheduler}.\\
\textbf{15.}\quad
  &\textbf{end for}.\\
\textbf{16.}\quad
  &\textbf{return }(\theta^\star,t^\star,\mathcal{H}).
\end{aligned}
$$

For optimizer step $r$, the AdamW state and decoupled weight-decay update are

$$
\begin{aligned}
g_r&=\nabla_\theta\mathcal{L}_r,&
m_r&=\beta_1m_{r-1}+(1-\beta_1)g_r,&
v_r&=\beta_2v_{r-1}+(1-\beta_2)g_r^{\odot2},\\
\widehat m_r&=\frac{m_r}{1-\beta_1^r},&
\widehat v_r&=\frac{v_r}{1-\beta_2^r},&
\theta_r&=(1-\eta_t\lambda)\theta_{r-1}
-\eta_t\frac{\widehat m_r}{\sqrt{\widehat v_r}+\epsilon}.
\end{aligned}
$$

The notebook uses PyTorch AdamW defaults
$(\beta_1,\beta_2,\epsilon)=(0.9,0.999,10^{-8})$. It resets the random seed
for each model and fine-tunes the complete backbone and classification head.
The best observed epochs are 7 for ConvNeXtV2-Tiny (early-stopped at epoch 11 of 25
under patience 4), 18 for SwinV2-Tiny, and 7 for DINOv2 ViT-S/14. Per-run warm-up
epochs and early stopping are recorded in each run's `config.json`; the cosine
schedule above describes the epochs after any warm-up.

#### Algorithm 3 — Evaluate a selected checkpoint

$$
\begin{aligned}
\textbf{Input:}\quad
  &\theta^\star,\quad
    \mathcal{D}_{\rm te}=\{(x_i,y_i)\}_{i=1}^{N},\quad C=14.\\
\textbf{Output:}\quad
  &\text{predictions, metrics, and diagnostic artifacts}.\\
\textbf{1.}\quad
  &\textbf{for }(x_i,y_i)\in\mathcal{D}_{\rm te}\textbf{ do, without gradients}\\
\textbf{2.}\quad
  &\quad p_i\gets\mathrm{softmax}(f_{\theta^\star}(x_i)),\quad
    \widehat y_i\gets\arg\max_c p_{ic}.\\
\textbf{3.}\quad
  &\quad T_i\gets\mathrm{Top3}(p_i),\quad
    q_i\gets\max_c p_{ic},\quad
    r_i\gets\mathbb{1}[\widehat y_i=y_i].\\
\textbf{4.}\quad
  &\textbf{end for}.\\
\textbf{5.}\quad
  &M_{ab}\gets\sum_{i=1}^{N}
    \mathbb{1}[y_i=a,\widehat y_i=b],\quad
    A\gets\frac{1}{N}\sum_{i=1}^{N}r_i.\\
\textbf{6.}\quad
  &\text{Compute per-class precision, recall, F1, and support; macro-F1,
    balanced accuracy, and }\mathrm{Acc}@3.\\
\textbf{7.}\quad
  &\text{Compute NLL, multiclass Brier score, and ten-bin top-label ECE
    from }\{p_i,y_i\}_{i=1}^{N}.\\
\textbf{8.}\quad
  &\text{Compute the 95\% Wilson score interval for }A.\\
\textbf{9.}\quad
  &\text{Save per-image predictions, JSON metrics, and confusion/reliability
    diagnostics}.\\
\textbf{10.}\quad
  &\textbf{return evaluation outputs; do not use test results to select or tune }
    \theta^\star.
\end{aligned}
$$

The implemented probability metrics are

$$
\begin{aligned}
\mathrm{NLL}
&=-\frac1N\sum_{i=1}^N\log p_{i,y_i},\\
\mathrm{Brier}
&=\frac1N\sum_{i=1}^N\sum_{c=1}^{C}
\left(p_{ic}-\mathbb{1}[y_i=c]\right)^2,\\
\mathrm{ECE}
&=\sum_{m=1}^{10}\frac{|B_m|}{N}
\left|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\right|.
\end{aligned}
$$

Here $B_m$ are ten equal-width bins of top-label confidence; empty bins are
omitted. For observed accuracy $\widehat p=k/N$, $z=1.96$, and
$d=1+z^2/N$, the Wilson interval is

$$
\frac{\widehat p+z^2/(2N)}{d}
\ \pm\
\frac{z}{d}\sqrt{\frac{\widehat p(1-\widehat p)}{N}
+\frac{z^2}{4N^2}}.
$$

#### Algorithm 4 — Shared inference through the model registry

$$
\begin{aligned}
\textbf{Input:}\quad
  &\text{image }x,\ \text{run reference }r\text{ or auto},\
    \text{low-confidence threshold }\tau=0.5.\\
\textbf{Output:}\quad
  &\text{serializable prediction report }R.\\
\textbf{1.}\quad
  &\textbf{if }r=\text{auto}\textbf{ then choose the registered run with the
    highest validation macro-F1}\\
  &\qquad\text{(balanced accuracy and accuracy break ties); otherwise resolve }r.\\
\textbf{2.}\quad
  &\text{Read model name, class order, and input size from checkpoint metadata;}\\
  &\qquad\text{load/cache the matching predictor and validation calibration }T.\\
\textbf{3.}\quad
  &\widetilde x\gets\mathrm{Normalize}(\mathrm{Resize}(\mathrm{RGB}(x)));
    \quad z\gets f_\theta(\widetilde x).\\
\textbf{4.}\quad
  &p^{\rm raw}\gets\mathrm{softmax}(z),\quad
    p^{\rm cal}\gets\mathrm{softmax}(z/T);
    \quad T=1\text{ if no calibration is recorded}.\\
\textbf{5.}\quad
  &\widehat c\gets\arg\max_c p^{\rm cal}_c,\quad
    q\gets p^{\rm cal}_{\widehat c};\\
  &\qquad\mathcal{T}_3\gets\mathrm{Top3}(p^{\rm cal}),\quad
    b\gets\mathbb{1}[q<\tau].\\
\textbf{6.}\quad
  &R\gets(\widehat c,q,\max_c p^{\rm raw}_c,\mathcal{T}_3,b,
    \text{run},\text{model});\\
  &\qquad\textbf{return }R\text{ without hiding low-confidence predictions}.
\end{aligned}
$$

The same predictor is used for individual images, batches, and raster tiles. A
client may persist the report; prediction and analyst correction are separate
records, so review never silently rewrites a model output.

#### Algorithm 5 — Geospatial inference and review

$$
\begin{aligned}
\textbf{Input:}\quad
  &\text{GeoTIFF }G\text{ or fetched RGB AOI},\ r,\ \text{tile size }s,
    \text{stride }d,\ \text{RGB bands }b.\\
\textbf{Output:}\quad
  &\text{class/confidence rasters, tile table, session identifier}.\\
\textbf{1.}\quad
  &\text{Resolve }r\text{ and initialize the shared calibrated predictor}.\\
\textbf{2.}\quad
  &\textbf{if an AOI is supplied without a raster, fetch and mosaic RGB map tiles}.\\
\textbf{3.}\quad
  &\text{Read }G\text{ with its CRS and affine transform; select three available bands}.\\
\textbf{4.}\quad
  &\textbf{for each window on the }(s,d)\text{ grid, including clipped edge windows do}\\
  &\qquad\text{convert to normalized model input; batch and classify with Algorithm 4}.\\
\textbf{5.}\quad
  &\qquad\text{write class ID and calibrated confidence over the window; record}\\
  &\qquad\text{class, raw/calibrated confidence, review flag, and center in source CRS}.\\
\textbf{6.}\quad
  &\text{Write GeoTIFF products with the source CRS/transform, tile CSV, preview,}\\
  &\qquad\text{and GeoJSON-ready tile records}.\\
\textbf{7.}\quad
  &\text{Persist Studio session/predictions in DuckDB, or Workbench facts in}\\
  &\qquad\text{the selected SQLite project file}.\\
\textbf{8.}\quad
  &\text{Append accept/correct/reject actions separately; never overwrite predictions}.\\
\textbf{9.}\quad
  &\textbf{return outputs and session identifier}.\\
\end{aligned}
$$

Studio calls these services through FastAPI and returns JSON, GeoJSON, and download
links to the single-page client. The Workbench calls the same inference/geospatial
code from Streamlit or the CLI. The optional Qwen agent uses bounded tool calls over
session summaries; visual chat sends only the explicitly selected image to the local
vision-language model. Neither the assistant nor classifier automatically retrains
from analyst corrections.

#### Does the code implement these algorithms?

| Algorithm | Implementation evidence | Verified behavior |
| --- | --- | --- |
| 1. Image-label construction | [`src/satscene/labels.py`](src/satscene/labels.py): `parse_yolo_label`, `collect_split` | Counts object class IDs, selects the most frequent, breaks ties by first occurrence, sorts image paths, and records missing/empty labels as skipped. |
| 2. Three-model comparison | [`notebooks/GIS_project_original.ipynb`](notebooks/GIS_project_original.ipynb): `train_one_model`, `evaluate_epoch` | Seeds each run; uses cross-entropy, AdamW, cosine scheduling, validation macro-F1 selection, and saves the best checkpoint. Saved configs confirm the three model names, image sizes, seed, batch size, epoch count, and optimizer settings. |
| 2. Packaged trainer (separate workflow) | [`src/satscene/train.py`](src/satscene/train.py): `main`, `evaluate_loader`, `build_lr_scheduler` | Implements the separate configuration-driven trainer; supports optional focal/class-weighted loss, separate backbone/head learning rates, warm-up, and early stopping. These options are not the archived three-model protocol. |
| 3. Checkpoint evaluation | [`src/satscene/evaluate.py`](src/satscene/evaluate.py): `_evaluate_checkpoint` | Calculates confusion counts, class and aggregate scores, top-3, NLL, Brier, ECE, Wilson interval; writes per-image CSV, JSON metrics, and diagnostics. |
| 4. Shared inference | [`src/satscene/registry.py`](src/satscene/registry.py), [`src/satscene/engine.py`](src/satscene/engine.py): `auto_select_run`, `ScenePredictor` | Resolves metadata and optional validation-based auto-selection; returns raw/calibrated probabilities, top-3, and a low-confidence flag for the CLI and application backends. |
| 5. Geospatial inference and review | [`src/satscene/geo.py`](src/satscene/geo.py), [`src/satscene/webserver.py`](src/satscene/webserver.py), [`src/satscene/geodb.py`](src/satscene/geodb.py), [`src/satscene/project.py`](src/satscene/project.py) | Tiles GeoTIFFs, preserves source georeferencing in outputs, and stores prediction sessions and separate analyst corrections in DuckDB or `.satproj` SQLite. |

This correspondence was verified by reading these functions and comparing their
behavior and archived run settings with the pseudocode above. The package trainer
and the notebook experiment share components such as the label parser and model
factory, but they are not the same training run.

#### Additional model mathematics

The following integrals are continuous-field analogies; the implemented networks
operate on sampled image tensors, finite kernels, and finite token sequences.
For a normalized RGB field $X_i:\Omega\to\mathbb{R}^3$, a convolutional
operator can be written

$$
H_c(\mathbf{u})=b_c+\sum_{q=1}^3
\int_{\mathbb{R}^2}K_{cq}(\boldsymbol\delta)
X_{i,q}(\mathbf{u}-\boldsymbol\delta)\,d\boldsymbol\delta,
\qquad
H_{c,r,s}=b_c+\sum_q\sum_{a,b}K_{cq,a,b}X_{q,r-a,s-b}.
$$

For layer $\ell$, receptive-field width $R_\ell$ and input-pixel jump $j_\ell$
obey
$j_\ell=j_{\ell-1}s_\ell$ and
$R_\ell=R_{\ell-1}+(k_\ell-1)j_{\ell-1}$, with
$R_0=j_0=1$, kernel width $k_\ell$, and stride $s_\ell$. ConvNeXtV2's
global-response normalization uses feature-map sums in code; its continuous
analogue is

$$
G_c=\left(\int_{\Omega}|H_c(\mathbf{u})|^2\,d\mathbf{u}\right)^{1/2},
\quad n_c=\frac{G_c}{D^{-1}\sum_{d=1}^{D}G_d+\epsilon},
\quad \widetilde H_{c,r,s}=H_{c,r,s}+\gamma_cH_{c,r,s}n_c+\beta_c,
\quad D=\text{number of feature channels}.
$$

Likewise, global average pooling is the grid approximation to
$h_c=|\Omega|^{-1}\int_\Omega H_c(\mathbf{u})\,d\mathbf{u}$.
For Transformer tokens $X\in\mathbb{R}^{N\times d}$, attention is a finite
weighted sum:

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V,\quad
\alpha_{ij}=\frac{\exp(q_i^\top k_j/\sqrt{d_k})}
{\sum_{r=1}^N\exp(q_i^\top k_r/\sqrt{d_k})},\quad
o_i=\sum_{j=1}^{N}\alpha_{ij}v_j.
$$

Its continuous interpretation is
$o(\mathbf{u})=\int_\Omega a(\mathbf{u},\mathbf{v})V(\mathbf{v})\,d\mathbf{v}$,
where $\int_\Omega a(\mathbf{u},\mathbf{v})\,d\mathbf{v}=1$; this integral is
an analogy, not a numerical operation in the implementation. For a class logit
$z_{ij}$ and one-hot target $y_{ij}=\mathbb{1}[y_i=j]$, cross-entropy gives

$$
\frac{\partial \ell_i}{\partial z_{ij}}=p_{ij}-y_{ij},\qquad
\nabla_W\mathcal{L}=\frac1B\sum_{i=1}^{B}
(\mathbf{p}_i-\mathbf{y}_i)\mathbf{h}_i^\top.
$$

Further block-level derivations for GELU, SwinV2 scaled-cosine attention,
Transformer residual blocks, empirical risk, optimization, and evaluation are
in [`docs/MATHEMATICAL_METHODS.md`](docs/MATHEMATICAL_METHODS.md).

### 3.5 Improving the method for this task

The current experiment is a useful baseline, but the dataset size and label construction
limit what can be learned reliably. The next improvements should target those constraints:

1. **Audit the scene labels.** The dominant YOLO object is an imperfect proxy for the
   whole image. Review ambiguous and multi-class scenes, correct noisy labels, and record
   label confidence before spending compute on larger models.
2. **Measure variance.** Repeat training with several seeds and report mean and spread
   for macro-F1 and balanced accuracy. The one-image difference between ConvNeXtV2 and
   SwinV2 on this validation set is too small to establish a dependable winner.
3. **Address minority classes with training-only methods.** Compare class-weighted loss
   or a balanced sampler, and use label-preserving rotations/crops suited to overhead
   imagery. Select settings on validation data and report per-class recall to check that
   gains are not limited to frequent classes.
4. **Use spatially independent evaluation when locations are available.** Random image
   splits can place nearby or near-duplicate scenes in both training and validation.
   Group by location, source tile, or acquisition where metadata permits, then keep a
   final test set untouched until model selection is complete.
5. **Tune the strongest candidates consistently.** Compare frozen-backbone warm-up,
   discriminative learning rates, weight decay, and input resolution for ConvNeXtV2 and
   SwinV2 under the same repeated-seed protocol. Add DINOv2 back only after verifying
   its optimization and input pipeline; its current run is much weaker, but one run
   does not diagnose the cause.
6. **Calibrate and review errors.** Fit a calibration method on validation predictions,
   inspect confusion pairs such as Forest/Grassland/River, and use an abstain/review
   threshold when confidence is low. The current softmax score is not a guarantee of
   correctness.

These are proposed experiments, not implemented capabilities or measured improvements.
Because the supplied JPEGs lack coordinates and acquisition metadata, spatial validation
and geospatial measurements require a better documented dataset.

### 3.6 Prediction and decision support

The runtime classifier is separate from the training notebooks. The registry resolves
checkpoint metadata and can choose the run with the best recorded validation macro-F1;
the shared engine applies the checkpoint's preprocessing and any recorded temperature,
then returns ranked classes, both raw and calibrated confidence, and a review flag.
The registry's selection is a deployment convenience, not new model evaluation.

The application backend has separate inference branches: RGB image batches use the
classifier; GeoTIFF AOIs are tiled and written as georeferenced class/confidence
products; a YOLO detector returns object boxes from its own checkpoint; and optional
Qwen visual chat produces a narrative rather than a class prediction. Studio uses
FastAPI plus a single-page client and DuckDB; the Streamlit Workbench and CLI reuse
the same engine and geospatial functions, with optional `.satproj` SQLite persistence.
Analyst corrections remain separate from predictions. Outputs are decision support:
the model, agent narrative, and screening comparisons are not verified GIS
measurements.

## 4. Experimental protocol

The saved architecture-comparison artifacts use the validation split ($n=200$) for
model selection and comparison. Each model has one recorded run and no estimate of
variation across random seeds. Accuracy intervals below are 95% Wilson score intervals; they
describe binomial sampling uncertainty for the validation sample, not variation from
retraining. The intervals overlap, so the small lead between the top two models should
not be treated as evidence of a statistically reliable difference. The notebook's
maintained label parser and saved class-distribution output agree; the main uncertainty
is the one-seed experiment and small validation sample.

Each comparison checkpoint was selected using validation data and then evaluated on
the 100-image test split. These per-model test results are reported separately below;
the test split was not used for checkpoint selection, but is no longer an unseen set and
must not be used for further model selection or tuning.

## 5. Results

### 5.1 Validation comparison

| Model | Accuracy (95% Wilson CI) | Macro-F1 | Balanced accuracy | Weighted F1 | Top-3 | NLL | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ConvNeXtV2-Tiny** | **80.0% (73.9–85.0%)** | **0.799** | **0.818** | **0.798** | **93.5%** | **0.837** | 0.345 | 0.095 |
| SwinV2-Tiny | 78.5% (72.3–83.6%) | 0.781 | 0.782 | 0.779 | 93.0% | 1.286 | 0.366 | 0.170 |
| DINOv2 ViT-S/14 | 78.0% (71.8–83.2%) | 0.772 | 0.791 | 0.776 | 92.0% | 0.812 | **0.326** | **0.091** |

ECE is expected calibration error [10] (lower is better, but it does not measure
classification quality by itself). ConvNeXtV2 is the best choice **among these three
recorded validation runs**: it has the highest macro-F1, accuracy, balanced accuracy,
weighted F1, top-3 accuracy, and NLL. Its margins are small — three validation images
and 0.018 macro-F1 over SwinV2 — and the accuracy intervals overlap. With the
discriminative learning-rate setup recorded for this run, DINOv2 ViT-S/14 is
competitive (within 0.027 macro-F1 of the leader) and has the lowest Brier score and
ECE; its earlier uniform-learning-rate run that reached 38.0% accuracy is superseded.
A validation-fitted temperature further reduces every model's ECE (ConvNeXtV2 0.072,
SwinV2 0.051, DINOv2 0.063); SwinV2's raw confidences are the least calibrated.

The complete aggregate validation metrics are in
[`runs/comparison/validation/metrics.csv`](runs/comparison/validation/metrics.csv). Each
model folder keeps its configuration and checkpoint at the run root, with epoch history
in `training/`, validation reports in `validation/`, and held-out evaluation in `test/`.

### 5.2 Model-level diagnostics

<details>
<summary><strong>SwinV2-Tiny</strong> — close second on validation macro-F1</summary>

![SwinV2-Tiny validation diagnostics: confusion matrices, per-class F1, and calibration](runs/swinv2_tiny_window8/validation/diagnostics.png)

[Full metrics](runs/swinv2_tiny_window8/validation/metrics.json) ·
[Per-image predictions](runs/swinv2_tiny_window8/validation/predictions.csv) ·
[Run configuration](runs/swinv2_tiny_window8/config.json)

</details>

<details>
<summary><strong>ConvNeXtV2-Tiny</strong> — best overall validation scores</summary>

![ConvNeXtV2-Tiny validation diagnostics: confusion matrices, per-class F1, and calibration](runs/convnextv2_tiny/validation/diagnostics.png)

[Full metrics](runs/convnextv2_tiny/validation/metrics.json) ·
[Per-image predictions](runs/convnextv2_tiny/validation/predictions.csv) ·
[Run configuration](runs/convnextv2_tiny/config.json)

</details>

<details>
<summary><strong>DINOv2 ViT-S/14</strong></summary>

![DINOv2 ViT-S/14 validation diagnostics: confusion matrices, per-class F1, and calibration](runs/dinov2_vit_small/validation/diagnostics.png)

[Full metrics](runs/dinov2_vit_small/validation/metrics.json) ·
[Per-image predictions](runs/dinov2_vit_small/validation/predictions.csv) ·
[Run configuration](runs/dinov2_vit_small/config.json)

</details>

### 5.3 Per-class performance of SwinV2-Tiny

The per-class F1 results show why the macro-average and class support matter. SwinV2
performed strongly on several classes, while Grassland, Forest, and River remained
difficult.

| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Agriculture | 15 | 0.824 | 0.933 | 0.875 |
| Airport | 12 | 0.615 | 0.667 | 0.640 |
| Beach | 9 | 0.889 | 0.889 | 0.889 |
| City | 37 | 0.780 | 0.865 | 0.821 |
| Desert | 16 | 0.846 | 0.688 | 0.759 |
| Forest | 10 | 0.667 | 0.600 | 0.632 |
| Grassland | 21 | 0.625 | 0.476 | 0.541 |
| Highway | 11 | 0.900 | 0.818 | 0.857 |
| Lake | 10 | 0.833 | 1.000 | 0.909 |
| Mountain | 19 | 0.762 | 0.842 | 0.800 |
| Parking | 14 | 0.933 | 1.000 | 0.966 |
| Port | 9 | 0.889 | 0.889 | 0.889 |
| Railway | 9 | 0.875 | 0.778 | 0.824 |
| River | 8 | 0.571 | 0.500 | 0.533 |

Values are transcribed from
[`runs/swinv2_tiny_window8/validation/metrics.json`](runs/swinv2_tiny_window8/validation/metrics.json);
per-class scores are sensitive to the small number of examples in each class.

### 5.4 Comparison figures

![Validation metrics for the best checkpoint from each model](runs/figures/model_comparison_score_metrics.png)

![Validation accuracy over the comparison training epochs](runs/figures/model_comparison_validation_accuracy.png)

![Training loss over the comparison training epochs](runs/figures/model_comparison_training_loss.png)

Only PNG files from `runs/figures/` are included in GitHub; generated PDF/SVG versions
and intermediate summaries in that directory remain local.

The saved training losses fall from epoch 1 to the final epoch for all three models:
ConvNeXtV2-Tiny $2.520\to0.077$ over its 11 early-stopped epochs, SwinV2-Tiny
$1.933\to0.005$ over 25 epochs, and DINOv2 ViT-S/14 $2.537\to0.012$ over 25 epochs.
At the validation-selected checkpoints, the
training/validation cross-entropies are $0.258/0.837$, $0.028/1.286$, and
$0.297/0.812$, respectively. The loss gap for the two stronger runs is
consistent with a train--validation disparity; these curves do not
show that further training would improve held-out performance. Recorded run
durations depend on the machine and should not be read as a hardware-independent
speed benchmark.

### 5.5 Held-out test evaluation

Each checkpoint was selected on validation data, then evaluated on the same 100-image
test split. These are one-run results; the test split has now been inspected and is not
a blind set for further model selection.

| Model | Accuracy (95% Wilson CI) | Macro-F1 | Balanced accuracy | Weighted F1 | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ConvNeXtV2-Tiny | **88.0% (80.2–93.0%)** | **0.803** | **0.812** | **0.885** | **0.049** | **0.223** |
| SwinV2-Tiny | 80.0% (71.1–86.7%) | 0.694 | 0.704 | 0.798 | 0.166 | 0.335 |
| DINOv2 ViT-S/14 | 80.0% (71.1–86.7%) | 0.737 | 0.733 | 0.808 | 0.067 | 0.286 |

On the same test images, ConvNeXtV2 was correct where SwinV2 was wrong on 10
images, while SwinV2 was correct where ConvNeXtV2 was wrong on 2; the exact
two-sided McNemar test gives $p=0.039$ for these 12 discordant pairs. Against
DINOv2 the discordant split is 8 versus 0 ($p=0.008$), and SwinV2 versus DINOv2
is 6 versus 6 ($p=1.0$). These paired results describe this one already-inspected
test split; they do not measure variability across training seeds.

The aggregate test metrics are in
[`runs/comparison/test_diagnostics/metrics.csv`](runs/comparison/test_diagnostics/metrics.csv),
and the paired McNemar comparisons are in
[`runs/comparison/test_diagnostics/mcnemar_exploratory.json`](runs/comparison/test_diagnostics/mcnemar_exploratory.json).
Full test metrics, per-image predictions, and confusion counts for the recorded runs
are under [`runs/comparison/test_diagnostics/`](runs/comparison/test_diagnostics/) in
each model's folder. The historical sample evaluation in
[`iodata/sample_output/`](iodata/sample_output/) reflects an earlier checkpoint and
does not match the current test metrics.

## 6. Discussion

Within this single comparison, ConvNeXtV2-Tiny ranked first on validation macro-F1,
top-1 accuracy, balanced accuracy, weighted F1, top-3 accuracy, and NLL, and it kept
that lead on the test split (88.0% versus 80.0% for the other two). SwinV2-Tiny and
DINOv2 ViT-S/14 finished close behind on validation. The practical choice for this
project is therefore ConvNeXtV2-Tiny if choosing only from these recorded runs. This
is a provisional model-selection result, not a claim that ConvNeXtV2 is inherently
superior: the runs share one seed, the validation sample is small, and no
repeated-seed uncertainty is available. DINOv2's earlier run with a single uniform
learning rate collapsed to 38.0% validation accuracy; with the discriminative
backbone/head rates recorded for the current run it is competitive, indicating that
the optimization setup — not the backbone itself — caused the earlier failure.

The archived per-class report shows high validation F1 for Parking, Port, Beach, and
Mountain, but lower F1 for Grassland, Forest, and River. Small class supports make these
estimates uncertain. The archived comparison should be interpreted as one run per model,
not as a stable ranking. The test results likewise cover one run per model and one
100-image split; repeated seeds and evaluation on a new independent test set are needed
before making broader performance claims.

Related EuroSAT studies examine deep-learning classifiers and compare pretrained
ResNet and GoogLeNet variants [21], [22]. They provide useful context for satellite
scene classification, but their ten-class EuroSAT data, label definitions, and
evaluation protocols differ from SatScene's 14-class, proxy-labeled RGB dataset.
Their reported results therefore should not be compared numerically with the
validation results in this repository.

### Conclusion

SatScene demonstrates a complete, inspectable workflow for converting object
annotations into scene-classification targets, comparing three pretrained models,
evaluating their errors, and presenting predictions locally. ConvNeXtV2-Tiny is the
strongest of the three recorded validation runs, but a single seed and a small,
proxy-labeled dataset are insufficient to establish a dependable ranking or
geographic generalization. The most useful next steps are label auditing,
repeated-seed experiments, and evaluation on a new spatially independent test set.

## 7. Limitations

- **Single comparison run:** there are no repeated seeds or variance estimates.
- **Small, imbalanced dataset:** 1,000 images are few for a 14-class task, and class
  supports range from 8 to 37 in validation.
- **Proxy labels:** assigning the most frequent detection class as the scene label can
  misrepresent mixed or multi-object scenes.
- **No geospatial metadata:** spatial splits, geographic generalization, and actual GIS
  measurements cannot be evaluated with these JPEGs.
- **Dataset and model provenance:** dataset redistribution and pretrained-weight terms
  are external to this code license and must be checked independently.
- **Single test evaluation:** all three checkpoints have test metrics, but the supplied
  test split has now been evaluated and must not be used for further tuning or treated
  as an unseen final assessment.

The validation split is small and is reused for checkpoint and model selection. The
comparison has one recorded seed per model, so it does not quantify run-to-run variation.
The test reports are available for each comparison checkpoint under `runs/`; evaluate
future model changes on a fresh, independent test set.

## 8. Reproducibility and use

### 8.1 Environment

Requires Python 3.10 or later; Python 3.11 is recommended. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
```

The editable install exposes the `satscene` package to Python and installs the
development extra (`pytest`). `requirements.txt` also includes the Kaggle CLI used
by the optional dataset-download script. The package metadata also exposes this as
the `data` extra (`python -m pip install -e '.[data]'`).

`requirements.txt` specifies portable minimum versions, not a fully locked
environment. [`requirements-py314-macos.lock`](requirements-py314-macos.lock) records
the exact package versions tested in the local Python 3.14 macOS environment; it is
platform-specific and is not the recommended install file for other Python versions
or operating systems. To recreate that environment on the same platform, install the
lock and then the editable project with its test and dataset-download extras:

```bash
python -m pip install -r requirements-py314-macos.lock
python -m pip install -e '.[dev,data]'
```

Using the portable requirements instead allows dependency resolution and downloaded
pretrained weights to change over time. For new experiments, record the exact Python,
PyTorch, `timm`, and accelerator versions with the run configuration.

### 8.2 Dataset setup

The dataset is not tracked in the repository. Configure Kaggle CLI credentials, then
download and extract it. The script expects `~/.kaggle/kaggle.json` or
`KAGGLE_USERNAME` and `KAGGLE_KEY`:

```bash
bash scripts/download_data.sh
```

The configured directory is `data/Remote Sensing Data.v2i.yolov8`, containing
`data.yaml` and `train`, `valid`, and `test` subdirectories, each with matching
`images/` and `labels/` folders. Check the extracted path before training; change
`data.root` in the selected model configuration under [`configs/comparison/`](configs/comparison/)
if it differs.
The label reader reports and skips images with missing or empty YOLO files.

The unit tests use temporary files and synthetic inputs, so they can be run before
downloading the dataset.

### 8.3 Train and evaluate a model

Choose the model-specific YAML from `configs/comparison/`. Each configuration specifies
its architecture, optimizer rates, dataset settings, and output directory. The CLI
requires an explicit `--config`; there is no shared default model configuration.

```bash
python -m satscene.train --config configs/comparison/convnextv2_tiny.yaml
python -m satscene.train --config configs/comparison/swinv2_tiny_window8.yaml
python -m satscene.train --config configs/comparison/dinov2_vit_small_patch14.yaml
```

Each command trains only the model named in its YAML. Evaluate with the same model
configuration; use validation first and the test split only after model selection:

```bash
python -m satscene.evaluate --config configs/comparison/convnextv2_tiny.yaml --split valid
python -m satscene.evaluate --config configs/comparison/convnextv2_tiny.yaml --split test
```

Evaluation writes `metrics.json`, `predictions.csv`, and `confusion.png` under the
selected run's `validation/` or `test/` directory. Prediction CSV image paths are
relative to the configured dataset root, so they do not disclose the machine's
local directory structure. The reported comparison test split
has already been inspected; do not use it to tune the package model or other future
candidates. For final assessment of new work, collect a fresh independent test set.

### 8.4 Reproduce the three-model comparison

The comparison notebook is in
[`notebooks/GIS_project_original.ipynb`](notebooks/GIS_project_original.ipynb). Run it
with a Jupyter kernel using the activated project environment, after setting its project
root and data path to the local checkout. It audits both YOLO boxes and segmentation
polygons, compares ConvNeXtV2-Tiny and SwinV2-Tiny with one DINOv2 configuration,
and selects checkpoints by validation macro-F1. Each model trains for up to 25
epochs; the recorded ConvNeXtV2-Tiny run stopped early at epoch 11 under patience 4.
The test-split report is
descriptive only: that split has already been evaluated in prior runs, so it is not
fresh confirmatory evidence. Use a new independent test set for final claims. The
notebook imports the maintained parser from `src/satscene/labels.py`.
The comparison checkpoints are stored under their respective `runs/` folders locally
but are excluded from Git due to file size. Running the notebook again writes to those
run folders; preserve or back up archived artifacts first if you need them.

To assess variability, repeat all backbones over several seeds and report means and
spread. Do not select or tune a model on the already-inspected test predictions.

### 8.5 Run the applications and tests

SatScene Studio includes a shared classifier selector, responsive analysis and
detection workspaces, AOI GeoTIFF upload or imagery fetch, an interactive
spatial tile grid, and same-grid two-date class-share screening. The Model lab
displays recorded validation scores, per-class metrics, normalized confusion
matrices, and training curves from each run's artifacts. AOI inspection supports
class or confidence coloring, per-tile prediction details, persisted analyst
accept/correct/reject reviews, and GeoJSON export of tile-centre points in
WGS84. Reviews are stored in DuckDB; they do not automatically retrain a model.
Object detection reports per-class region counts and overlays the model's boxes;
if a genuine YOLO segment checkpoint is installed at
`runs/detector/segment/weights/best.pt`, the workspace also enables instance-mask
overlays. The current scene checkpoint is detection-only, and the dataset has no
pixel-mask labels for training. Semantic pixel masks therefore remain unavailable.
Qwen can describe an image but does not produce verified segmentation masks.
Date comparisons also report transitions between discrete tile labels, but
these are screening signals, not pixel-wise change maps or precise change areas.

Studio's streamed evaluation view can run a selected checkpoint over the built-in
validation or test split and report progress, aggregate scores, per-class results,
and misclassified examples. It reads the configured local dataset and checkpoint;
this is an evaluation workflow, not model training. The agent chat can also inspect
recorded run recipes and histories, per-class validation/test performance, class
confusions, dataset audits, run comparisons, and saved project sessions. Tool calls
are shown in the conversation trace so an analyst can see which project data informed
an answer. The optional local Qwen vision model can additionally discuss an attached
image or selected AOI tile; its visual interpretation is advisory. Chat can also run
the selected scene checkpoint on an attached image when asked, then compare that
prediction and its top alternatives with visible evidence. Spatial answers include
the source CRS, extent, pixel size, tile dimensions, and overlap when available;
tile-count shares are explicitly kept separate from land-area estimates.

Studio keeps temporary outputs under `runs/studio/`. On startup and after
generated outputs are created, it retains the newest three AOI result sets and
five CSV exports per type, and removes older generated outputs after 14 days.
Uploaded images remain until explicitly
cleared. **Clear Studio cache** removes temporary AOI files, previews, reports,
CSV exports, and uploaded files; saved database sessions and model runs remain,
but links to removed files stop working. The Analysis workspace shows current
Studio scratch usage and the retention policy.

#### Studio: analyze a city or area

1. In **Analysis → Geospatial workspace**, search for a city or place (for
   example, `Analyze Paris, France`) and choose the matching result. Search
   requests go to OpenStreetMap Nominatim and are limited to one request per
   second.
2. Choose a square AOI width (1, 2, 5, or 10 km). The workspace shows the
   center and exact bounding coordinates before analysis. You can instead
   enter a bounding box or upload a georeferenced GeoTIFF; for uploaded
   rasters, bands 1–3 are treated as RGB.
3. **Fetch imagery & classify** downloads a small Esri World Imagery mosaic,
   writes a WGS84 GeoTIFF, then classifies each tile using the selected local
   checkpoint. Imagery dates and resolution vary by location; the fetch is
   capped at 24 map tiles and requires internet access.
4. Read the AOI briefing for the most frequent scene label, tile-share
   distribution, mean confidence, and low-confidence tiles to review. Inspect
   the class/confidence grid and click cells for individual predictions.
   Download the source GeoTIFF, thematic class and confidence GeoTIFFs, tile
   CSV, tile-centre GeoJSON, or a self-contained HTML briefing. The completed
   AOI is also made available to the Studio agent.

The model assigns one scene-level label to each tile; the thematic GeoTIFF
paints that label across the tile. Class shares are fractions of tile
predictions, not pixel-level land-cover or ground-area measurements.
Confidence is a model score, not measured accuracy; review flagged tiles and
verify predictions before using them to make decisions.

The **Demo** mode runs the project's small Moscow AOI GeoTIFF when it is
available. On a clean checkout, it creates a synthetic georeferenced raster so
the upload, tiling, classification, persistence, and export pipeline can still
be smoke-tested offline; synthetic results are not evidence of model accuracy.
Both modes require a registered classifier checkpoint under `runs/`. This
workspace performs scene classification, not per-object detection. The separate
Detection workspace requires the optional YOLO runtime and detector weights.

### Runtime model assets and Docker deployment

The project contains models for different tasks; do not treat every weight file as
one classifier:

| Role | Current model/artifact | Location and use |
| --- | --- | --- |
| Scene classification | ConvNeXtV2-Tiny, SwinV2-Tiny, DINOv2 ViT-S/14 | Checkpoints under `runs/<run>/best_model.pth`; the registry exposes these runs to Studio, Workbench, and CLI. |
| Object detection | Project-trained YOLO scene detector | `runs/detector/scene/weights/best.pt`; separate from image-level classification and requires the `detection` extra. |
| Local vision-language assistant | Qwen2.5-VL-7B-Instruct, 4-bit MLX format | `models/qwen2.5-vl-7b-instruct-4bit/`; optional tool-assisted analysis and explicit-image visual chat on Apple Silicon. It is not a classifier or a validated segmentation model. |

`docker compose up --build` builds a Linux/Python 3.12 CPU image, starts the
FastAPI Studio backend on localhost port 8000, and serves the bundled single-page frontend.
Compose bind-mounts `./runs` and `./data` so checkpoints, DuckDB, and runtime outputs
persist on the host; place the required classifier checkpoints in `runs/` before
using model endpoints. The image installs the `studio` extra only: it does not
include the Apple-Silicon MLX runtime or mount `models/`, and object detection
requires adding the optional `detection` dependency. Docker is an application
runtime, not a model-training environment.

The application backend is split into reusable services and presentation layers.
`satscene.registry` discovers checkpoints and their recorded metadata;
`satscene.engine.ScenePredictor` provides shared single-image and batch inference,
temperature-calibrated confidence, and low-confidence flags. The FastAPI service
(`satscene.webserver`) serves the Studio frontend and JSON endpoints for classification,
AOI analysis, date comparison, detection, chat, dashboard data, GeoJSON, and analyst
corrections. Automatic run selection ranks recorded validation macro-F1 and reports
the selection reason; checkpoint metadata supplies the class order and input size.
The frontend does not implement its own model inference. Studio keeps
session summaries, tile predictions, and review corrections in DuckDB
(`runs/geo.duckdb`); `satscene.geodb` uses DuckDB's spatial extension when available
and falls back to longitude/latitude columns when it is not. The Streamlit Workbench
is a distinct UI over the same prediction and geospatial services; its optional
`.satproj` SQLite file is not the Studio database.

Install the optional application dependencies before launching locally:

```bash
python -m pip install -e '.[studio,workbench,detection]'
```

```bash
# Native Studio (recommended on Apple Silicon for local Qwen/MLX chat)
.venv/bin/python -m uvicorn satscene.webserver:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000

# Docker Studio (MLX/Qwen chat is not available inside Linux containers)
APP_UID="$(id -u)" docker compose up --build
# Open http://127.0.0.1:8000

# Analyst Workbench: pick any place on Earth (satellite tile fetch), upload
# GeoTIFF/GeoJSON, classify, compare dates, and get AI narratives
python -m satscene.workbench

# Batch classification CLI (CSV + optional .satproj session record)
python -m satscene.batch --images data/Remote\ Sensing\ Data.v2i.yolov8/test/images \
  --run convnextv2_tiny --output runs/batch_test.csv --project workbench.satproj

# Tiled georeferenced classification of a GeoTIFF AOI (thematic GeoTIFF + confidence)
python -m satscene.tiles --image aoi.tif --run convnextv2_tiny --output-dir runs/tiles_aoi

# Grad-CAM explanation overlay for one image
python -m satscene.explain --image tile.jpg --run convnextv2_tiny --output runs/cam.png

# Markdown model card for a run
python -m satscene.modelcard convnextv2_tiny

# Local browser interface; open http://127.0.0.1:7860
python -m satscene.app --config configs/comparison/convnextv2_tiny.yaml

# Optional: compare three locally available checkpoints in one image upload UI
python -m satscene.app --config configs/comparison/convnextv2_tiny.yaml \
  --compare-checkpoints \
  runs/convnextv2_tiny/best_model.pth \
  runs/swinv2_tiny_window8/best_model.pth \
  runs/dinov2_vit_small/best_model.pth

# Optional native macOS interface
python -m satscene.desktop --config configs/comparison/convnextv2_tiny.yaml \
  --compare-checkpoints \
  runs/convnextv2_tiny/best_model.pth \
  runs/swinv2_tiny_window8/best_model.pth \
  runs/dinov2_vit_small/best_model.pth

# Complete unit test suite
python -m pytest -q

# One test module or verbose test names
python -m pytest -q tests/test_labels.py
python -m pytest -v
```

The tests cover training/evaluation utilities, the shared model registry and inference
engine, geospatial processing and persistence, Studio endpoints, Workbench behavior,
and browser/native interfaces. The suite uses synthetic inputs and does not require the
training dataset or model weights. Run it from the repository root with the project
environment activated; a system Python without the development extra will report that
`pytest` is unavailable.

On Apple Silicon, PyTorch uses MPS when available and otherwise falls back to CPU.
CUDA is used when available. Pretrained weights are downloaded on the first run, so
initial training requires internet access. Unless `--checkpoint` is supplied, the
legacy Gradio and macOS applications load `runs/convnext_tiny/best_model.pth` from the
separate package-training workflow and exit with an error if that file is absent; they
do not automatically use the evaluated ConvNeXtV2-Tiny comparison checkpoint. Studio
and Workbench discover registered runs and can select a run from its checkpoint
metadata and validation metrics. The three-model legacy UI loads only checkpoints
explicitly supplied with `--compare-checkpoints`. Checkpoints are ignored by Git
because of their size.

## 9. Software and archive contents

| Path | Contents |
| --- | --- |
| `src/satscene/labels.py` | YOLO label parsing and class utilities |
| `src/satscene/data.py` | Image transforms and data loaders |
| `src/satscene/model.py` | Model construction and checkpoint utilities |
| `src/satscene/train.py` | Configurable training pipeline |
| `src/satscene/evaluate.py` | Evaluation metrics, predictions, and diagnostic plots |
| `src/satscene/registry.py`, `engine.py` | Checkpoint discovery and UI-independent prediction engine |
| `src/satscene/webserver.py`, `src/webapp/static/` | FastAPI Studio service and single-page frontend |
| `src/satscene/geodb.py` | DuckDB persistence for Studio sessions, predictions, and corrections |
| `src/satscene/workbench.py`, `geo.py`, `project.py` | Streamlit Workbench, geospatial inference, and `.satproj` persistence |
| `src/satscene/agentic.py`, `advisor.py` | Optional local tool-using AI and analyst narratives |
| `src/satscene/detection.py` | Separate YOLO scene-object detection and optional segmentation |
| `src/satscene/app.py`, `desktop.py` | Legacy Gradio and optional macOS interfaces |
| `configs/` | Package-training configurations; see [`configs/README.md`](configs/README.md) |
| `configs/local_ai.yaml` | Local Qwen model type, path, Hugging Face source, and generation settings |
| `Dockerfile`, `compose.yaml` | CPU Studio image and host-mounted `runs/`/`data/` deployment |
| `notebooks/` | Three-model comparison workflow |
| `runs/` | Classifier runs, separate YOLO detector weights, diagnostics, Studio database, and local outputs; see [`runs/README.md`](runs/README.md) |
| `data/` | Downloaded dataset, kept locally and ignored by Git |
| `models/` | Local Qwen2.5-VL-7B 4-bit MLX assistant weights; ignored by Git and not used as a classifier |
| `scripts/figures/` | Reproducible plotting and figure-generation utilities |
| `results/legacy/` | Older unseeded notebook run; see [`results/README.md`](results/README.md) |
| `iodata/` | Sample input and historical test-output example |
| `docs/` | Mathematical methods, experiment plan, setup, and Workbench guides |
| `tests/` | Automated tests |
| `resources/` | Dataset provenance and references |

The comparison summaries and diagnostics are available under `runs/`; model-comparison
figures in `runs/figures/` are published as PNG only. The manuscript under `paper/` and
its PDFs are local-only. The three comparison checkpoints are present in the local
workspace but ignored by Git due to their size.
The separate packaged `runs/convnext_tiny/` artifacts are absent from this workspace.

### Project documentation

- [Training configuration guide](configs/README.md)
- [Run artifacts and result structure](runs/README.md)
- [Historical results archive](results/README.md)
- [Mathematical methods and full bibliography](docs/MATHEMATICAL_METHODS.md)
- [Experiment plan](docs/EXPERIMENT_PLAN.md)
- [macOS setup](docs/MAC_SETUP.md)
- [Workbench architecture and usage](docs/WORKBENCH.md)
- [Sample input and output](iodata/README.md)
- [Dataset provenance](resources/README.md)

## References and licenses

[1] Z. Liu et al., “A ConvNet for the 2020s,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022. [Online]. Available: [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html).

[2] S. Woo et al., “ConvNeXt V2: Co-designing and scaling ConvNets with masked autoencoders,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2023. [Online]. Available: [CVF](https://openaccess.thecvf.com/content/CVPR2023/html/Woo_ConvNeXt_V2_Co-Designing_and_Scaling_ConvNets_With_Masked_Autoencoders_CVPR_2023_paper.html).

[3] Z. Liu et al., “Swin Transformer: Hierarchical vision Transformer using shifted windows,” in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021. [Online]. Available: [CVF](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_Swin_Transformer_Hierarchical_Vision_Transformer_Using_Shifted_Windows_ICCV_2021_paper.html).

[4] Z. Liu et al., “Swin Transformer V2: Scaling up capacity and resolution,” in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022. [Online]. Available: [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_Swin_Transformer_V2_Scaling_Up_Capacity_and_Resolution_CVPR_2022_paper.html).

[5] A. Dosovitskiy et al., “An image is worth 16×16 words: Transformers for image recognition at scale,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021. [Online]. Available: [OpenReview](https://openreview.net/forum?id=YicbFdNTTy).

[6] M. Oquab et al., “DINOv2: Learning robust visual features without supervision,” arXiv:2304.07193, 2023. [Online]. Available: [arXiv](https://arxiv.org/abs/2304.07193).

[7] I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019. [Online]. Available: [OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7).

[8] I. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2017. [Online]. Available: [arXiv](https://arxiv.org/abs/1608.03983).

[9] G. W. Brier, “Verification of forecasts expressed in terms of probability,” *Mon. Weather Rev.*, vol. 78, no. 1, pp. 1–3, Jan. 1950, doi: `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`.

[10] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 70, 2017, pp. 1321–1330. [Online]. Available: [PMLR](https://proceedings.mlr.press/v70/guo17a.html).

[11] E. B. Wilson, “Probable inference, the law of succession, and statistical inference,” *J. Amer. Stat. Assoc.*, vol. 22, no. 158, pp. 209–212, Jun. 1927, doi: `10.1080/01621459.1927.10502953`.

[12] R. G. Newcombe, “Two-sided confidence intervals for the single proportion: Comparison of seven methods,” *Stat. Med.*, vol. 17, no. 8, pp. 857–872, Apr. 1998, doi: `10.1002/(SICI)1097-0258(19980430)17:8<857::AID-SIM777>3.0.CO;2-E`.

[13] S. Dutta and M. Das, “Remote sensing scene classification under scarcity of labelled samples—A survey of the state-of-the-arts,” *Comput. Geosci.*, vol. 171, Art. no. 105295, 2023, doi: [10.1016/j.cageo.2022.105295](https://doi.org/10.1016/j.cageo.2022.105295).

[14] G.-S. Xia et al., “AID: A benchmark data set for performance evaluation of aerial scene classification,” *IEEE Trans. Geosci. Remote Sens.*, vol. 55, no. 7, pp. 3965–3981, Jul. 2017, doi: 10.1109/TGRS.2017.2685945.

[15] G. Cheng, J. Han, and X. Lu, “Remote sensing image scene classification: Benchmark and state of the art,” *Proc. IEEE*, vol. 105, no. 10, pp. 1865–1883, Oct. 2017. [Online]. Available: [arXiv](https://arxiv.org/abs/1703.00121).

[16] P. Helber et al., “EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification,” *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, vol. 12, 2019. [Online]. Available: [arXiv](https://arxiv.org/abs/1709.00029).

[17] G. Sumbul, M. Charfuelan, B. Demir, and V. Markl, “BigEarthNet: A large-scale benchmark archive for remote sensing image understanding,” in *Proc. IEEE Int. Geosci. Remote Sens. Symp. (IGARSS)*, 2019, pp. 5901–5904. [Online]. Available: [arXiv](https://arxiv.org/abs/1902.06148).

[18] PyTorch, “CrossEntropyLoss,” “AdamW,” and “CosineAnnealingLR,” *PyTorch Documentation*. [Online]. Available: [PyTorch](https://docs.pytorch.org/docs/stable/).

[19] R. Wightman et al., “PyTorch Image Models (timm),” *timm Documentation*. [Online]. Available: [timm](https://huggingface.co/docs/timm/reference/models).

[20] “Remote Sensing Satellite Images,” Kaggle dataset; Roboflow, “Remote Sensing Data,” YOLOv8 export. [Online]. Available: [Kaggle](https://www.kaggle.com/datasets/umeradnaan/remote-sensing-satellite-images) and [Roboflow Universe](https://universe.roboflow.com/image-captioning-for-remote-sensingdata-0zids/remote-sensing-data/dataset/2).

[21] G. V. Lakshmi, P. Prathik, and G. Geetha, “Satellite Image Classification Using Deep Learning,” in *Proc. 2024 2nd International Conference on Signal Processing, Communication, Power and Embedded System (SCOPES)*, Paralakhemundi Campus, Centurion University of Technology and Management, Odisha, India, 2024, pp. 1–5, doi: [10.1109/SCOPES64467.2024.10990975](https://doi.org/10.1109/SCOPES64467.2024.10990975).

[22] D. Yadav, K. Kapoor, A. K. Yadav, M. Kumar, A. Jain, and J. Morato Lara, “Satellite image classification using deep learning approach,” *Earth Sci. Inform.*, vol. 17, no. 3, pp. 2495–2508, 2024, doi: [10.1007/s12145-024-01301-x](https://doi.org/10.1007/s12145-024-01301-x).

The mathematical methods note contains references **[7–20]** for optimization,
statistical intervals, probability scoring, remote-sensing datasets, and implementation
documentation. [Open the complete bibliography and derivations](docs/MATHEMATICAL_METHODS.md#references).
Dataset provenance and export details are in [`resources/README.md`](resources/README.md).

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). The software is
licensed under the [MIT License](LICENSE). Dataset and pretrained-model licenses are
separate; consult their original sources before redistribution. For the equations
implemented by the training and evaluation code, model-specific complexity, worked
confidence-interval calculations, and extended bibliography, see
[`docs/MATHEMATICAL_METHODS.md`](docs/MATHEMATICAL_METHODS.md).
