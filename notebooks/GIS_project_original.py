# Exported from GIS_project_original.ipynb; notebook outputs are not included.

# %% [markdown] cell 0
# # SatScene: Seeing Scenes from Above via Pretrained Deep Learning for Satellite Scene Recognition
#
# This notebook compares three models: ConvNeXtV2-Tiny, SwinV2-Tiny, and one DINOv2 ViT-S/14 configuration. The DINOv2 fine-tuning rates are set to a `1e-5` backbone learning rate and a `3e-4` classifier-head learning rate.
#
# All models use the maintained YOLO-label parser in `src/satscene/labels.py`. DINOv2 uses separate backbone and classifier-head learning rates with a one-epoch warmup. The test split is not used for model selection.

# %% [markdown] cell 1
# ## Step 1 — Connect Google Drive and prepare the project
#
# In Colab, copy the SatScene folder, including `src/` and the dataset, into `MyDrive/SatScene`. Run the code cell first; it mounts Drive when available, changes to the project root, and resolves the project paths. If dependencies are missing, install them from the project root before continuing:
#
# ```bash
# python -m pip install -r requirements.txt
# python -m pip install -e .
# ```

# %% cell 2
import os
import sys
from pathlib import Path

IN_COLAB = False
try:
    from google.colab import drive
    IN_COLAB = True
    drive.mount("/content/drive")
except ModuleNotFoundError:
    pass

candidates = []
if IN_COLAB:
    candidates.append(Path("/content/drive/MyDrive/SatScene"))
if os.environ.get("SATSCENE_PROJECT_DIR"):
    candidates.append(Path(os.environ["SATSCENE_PROJECT_DIR"]).expanduser())
candidates.extend([Path.cwd(), *Path.cwd().parents])

ROOT = next(
    (p.resolve() for p in candidates if (p / "src" / "satscene").is_dir()),
    None,
)
if ROOT is None:
    raise FileNotFoundError("Open Jupyter from the SatScene project folder.")

os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
DATA_ROOT = ROOT / "data/Remote Sensing Data.v2i.yolov8"
print("Project:", ROOT)
print("Dataset:", DATA_ROOT)

# %% [markdown] cell 3
# ## Step 2 — Set the three model configurations
#
# This cell loads one YAML config per backbone from `configs/comparison/`. Each run's model, data, training, optimizer, and output settings come from its config. All model selection uses validation data.

# %% cell 4
import csv
import gc
import json
import importlib
import random
import time
import zipfile
import yaml

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import optim
from tqdm.auto import tqdm
from torch.utils.data import DataLoader

from satscene.data import SceneDataset, build_transforms, make_loader
from satscene.labels import class_distribution, collect_split, read_class_names
import satscene.model as model_module
if not hasattr(model_module, 'recipe_param_groups'):
    model_module = importlib.reload(model_module)
if not hasattr(model_module, 'recipe_param_groups'):
    raise ImportError(
        'The active satscene.model does not define recipe_param_groups. '
        f'Module loaded from: {model_module.__file__}; restart the kernel '
        'and rerun the project setup cell.'
    )
build_model = model_module.build_model
load_checkpoint = model_module.load_checkpoint
recipe_param_groups = model_module.recipe_param_groups
save_checkpoint = model_module.save_checkpoint
from satscene.plot_style import (
    BLUE, GRAY, METRIC_COLORS, MODEL_ID_COLORS,
    configure_plot_style, save_rgb_png,
)
from satscene.runtime import best_device
from satscene.train import FocalLoss, build_lr_scheduler
from satscene.metrics import (
    fit_temperature, mcnemar_exact, risk_coverage_curve,
    stratified_bootstrap_intervals,
)

configure_plot_style()

CONFIG_PATHS = (
    ROOT / 'configs/comparison/convnextv2_tiny.yaml',
    ROOT / 'configs/comparison/swinv2_tiny_window8.yaml',
    ROOT / 'configs/comparison/dinov2_vit_small_patch14.yaml',
)
MODEL_RUNS = []
for config_path in CONFIG_PATHS:
    with config_path.open(encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f'Expected a YAML mapping in {config_path}')
    MODEL_RUNS.append({
        'name': config['model']['name'],
        'dir': ROOT / config['output']['dir'],
        'img_size': int(config['data']['img_size']),
        'config': config,
        'config_path': config_path,
        'recipe': 'standard',
    })

data_roots = {
    (ROOT / spec['config']['data']['root']).resolve() for spec in MODEL_RUNS
}
validation_splits = {
    spec['config']['data'].get('val_split', 'valid') for spec in MODEL_RUNS
}
if len(data_roots) != 1 or len(validation_splits) != 1:
    raise ValueError('All comparison configs must use the same dataset root and validation split.')
DATA_ROOT = next(iter(data_roots))
VAL_SPLIT = next(iter(validation_splits))
SEED = int(MODEL_RUNS[0]['config'].get('seed', 42))
DEVICE = best_device()
USE_AMP = DEVICE.type == 'cuda'

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(f'Device: {DEVICE}; models: {len(MODEL_RUNS)}')
for spec in MODEL_RUNS:
    train_config = spec['config']['train']
    optim_config = spec['config']['optim']
    print(
        f"{spec['name']}: image size={spec['img_size']}, "
        f"epochs={train_config['epochs']}, batch size={train_config['batch_size']}, "
        f"backbone/head lr={optim_config['backbone_lr']:.2e}/"
        f"{optim_config['head_lr']:.2e}"
    )

# %% [markdown] cell 5
# ## Step 3 — Read the dataset and check the labels
#
# The dataset is an object-detection export. collect_split derives one scene label per image from its YOLO annotation (the most frequent class; ties use the first appearing class). Check class counts and skipped images before training so data issues are visible.

# %% cell 6
assert (DATA_ROOT / 'data.yaml').is_file(), f'Missing dataset metadata: {DATA_ROOT / "data.yaml"}'

class_names = read_class_names(str(DATA_ROOT / 'data.yaml'))
train_ix = collect_split(str(DATA_ROOT), 'train')
val_ix = collect_split(str(DATA_ROOT), VAL_SPLIT)

assert train_ix.paths and val_ix.paths, 'No labeled train or validation images found.'
print('Classes:', class_names)
print('Train images:', len(train_ix.paths))
print('Validation images:', len(val_ix.paths))
print('Train class counts:', class_distribution(train_ix.labels, class_names))
print('Validation class counts:', class_distribution(val_ix.labels, class_names))
print('Skipped train images:', len(train_ix.skipped))
print('Skipped validation images:', len(val_ix.skipped))

# Display one representative training image per class in a 4 × 4 grid.
from PIL import Image

ncols = 4
nrows = 4
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(
    nrows, ncols,
    figsize=(12, 12),
    squeeze=False,
)
for class_id, class_name in enumerate(class_names):
    class_indices = np.flatnonzero(np.asarray(train_ix.labels) == class_id)
    selected_index = int(rng.choice(class_indices))
    axis = axes.flat[class_id]
    image_path = train_ix.paths[selected_index]
    with Image.open(image_path) as image:
        axis.imshow(image.convert('RGB'))
    axis.set_title(class_name, fontsize=9)
    axis.axis('off')
for axis in axes.flat[len(class_names):]:
    axis.axis('off')
fig.suptitle('One training image per class', fontsize=14)
fig.tight_layout()
plt.show()
plt.close(fig)

# %% [markdown] cell 7
# ## Step 3A — Audit labels, image quality, and split integrity
#
# This audit recognizes both YOLO boxes and segmentation polygons. It reports missing or empty labels, malformed annotations, unreadable images, exact duplicate files, class imbalance, annotation ambiguity, and simple image statistics. Majority ratio and label entropy summarize the provided object annotations; they do not prove which scene classes are missing from ground truth. The test split is inspected for integrity only, not for model selection.

# %% cell 8
from satscene.diagnostics import audit_dataset, plot_dataset_audit

DATASET_AUDIT = audit_dataset(DATA_ROOT, class_names)
for split_name in ('train', 'valid', 'test'):
    split_audit = DATASET_AUDIT['splits'][split_name]
    print(
        f"{split_name}: images={split_audit['n_images']}, "
        f"labeled={split_audit['n_labeled']}, "
        f"missing={split_audit['missing_labels']}, "
        f"empty={split_audit['empty_labels']}, "
        f"unmatched label files={len(split_audit['unmatched_label_files'])}, "
        f"unreadable={len(split_audit['unreadable_images'])}, "
        f"invalid class rows={split_audit['invalid_class_rows']}, "
        f"malformed rows={len(split_audit['malformed_rows'])}, "
        f"annotation formats={split_audit['row_formats']}"
    )
    print(
        f"  imbalance ratio={split_audit['imbalance_ratio']:.2f}; "
        f"Shannon evenness={split_audit['shannon_evenness']:.3f}; "
        f"class-count CV={split_audit['class_count_cv']:.3f}"
    )

train_audit_rows = DATASET_AUDIT['splits']['train']['per_image']
print(
    'Training images with multiple annotation classes:',
    sum(row['annotation_class_count'] > 1 for row in train_audit_rows),
)
print(
    'Training majority ties resolved by first annotation:',
    sum(row['majority_tied'] for row in train_audit_rows),
)
print('Exact duplicate image groups:', len(DATASET_AUDIT['exact_duplicate_groups']))

audit_dir = ROOT / 'runs/comparison/dataset_audit'
audit_dir.mkdir(parents=True, exist_ok=True)
audit_summary = {
    split: {key: value for key, value in values.items() if key != 'per_image'}
    for split, values in DATASET_AUDIT['splits'].items()
}
(audit_dir / 'summary.json').write_text(json.dumps({
    'splits': audit_summary,
    'exact_duplicate_groups': DATASET_AUDIT['exact_duplicate_groups'],
}, indent=2))
for split_name, split_audit in DATASET_AUDIT['splits'].items():
    rows = split_audit['per_image']
    with (audit_dir / f'{split_name}_image_audit.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

audit_figure = plot_dataset_audit(DATASET_AUDIT)
save_rgb_png(audit_figure, audit_dir / 'overview.png', dpi=180)
plt.show()
plt.close(audit_figure)

# %% [markdown] cell 9
# ## Step 3B — Inspect frozen feature-space separability (optional)
#
# This analysis extracts pretrained embeddings from the training split only, then plots t-SNE and a leave-one-out k-nearest-neighbor class confusion matrix. UMAP is included when the optional `umap-learn` extra is installed; otherwise the cell prints the exact install command. These projections are exploratory and do not replace held-out metrics.

# %% cell 10
RUN_FEATURE_ANALYSIS = False
if RUN_FEATURE_ANALYSIS:
    from sklearn.manifold import TSNE
    from sklearn.neighbors import NearestNeighbors

    feature_specs = [MODEL_RUNS[0], MODEL_RUNS[1], MODEL_RUNS[2]]
    feature_dir = ROOT / 'runs/comparison/frozen_features'
    feature_dir.mkdir(parents=True, exist_ok=True)
    y_train = np.asarray(train_ix.labels)
    for spec in feature_specs:
        image_size = spec['img_size']
        train_config = spec['config']['train']
        model_seed = int(spec['config'].get('seed', SEED))
        feature_loader = make_loader(
            train_ix.paths, train_ix.labels, image_size, train_config['batch_size'],
            train=False, num_workers=train_config['num_workers'], seed=model_seed,
        )
        model = build_model(
            len(class_names), spec['name'], pretrained=True, img_size=image_size,
        ).to(DEVICE).eval()
        feature_batches = []
        with torch.no_grad():
            for images, _ in tqdm(feature_loader, desc=f"Frozen features · {spec['dir'].name}"):
                images = images.to(DEVICE)
                features = model.forward_head(
                    model.forward_features(images), pre_logits=True,
                )
                feature_batches.append(features.cpu().numpy())
        embeddings = np.concatenate(feature_batches)
        embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
        np.save(feature_dir / f"{spec['dir'].name}_train.npy", embeddings)

        perplexity = min(30, max(2, (len(embeddings) - 1) // 3))
        projection_specs = [('t-SNE', TSNE(
            n_components=2, init='pca', learning_rate='auto',
            perplexity=perplexity, random_state=model_seed,
        ).fit_transform(embeddings))]
        try:
            from umap import UMAP
        except ModuleNotFoundError as error:
            if error.name != 'umap':
                raise
            print('UMAP is not installed; run `python -m pip install -e ".[analysis]"` to add it.')
        else:
            projection_specs.append(('UMAP', UMAP(
                n_components=2, n_neighbors=15, min_dist=0.1,
                metric='cosine', random_state=model_seed,
            ).fit_transform(embeddings)))

        figure, axes = plt.subplots(1, len(projection_specs), figsize=(8 * len(projection_specs), 6), squeeze=False)
        for axis, (projection_name, coordinates) in zip(axes.flat, projection_specs):
            scatter = axis.scatter(
                coordinates[:, 0], coordinates[:, 1], c=y_train,
                cmap='tab20', s=14, alpha=0.75,
            )
            axis.set_title(f'{projection_name} · frozen train embeddings')
            axis.set_xlabel('Component 1')
            axis.set_ylabel('Component 2')
        figure.legend(
            handles=scatter.legend_elements()[0], labels=class_names,
            title='Dominant annotation', loc='center right',
        )
        figure.tight_layout(rect=(0, 0, 0.88, 1))
        save_rgb_png(figure, feature_dir / f"{spec['dir'].name}_projection.png", dpi=180)
        plt.show()
        plt.close(figure)

        neighbor_count = min(10, len(embeddings) - 1)
        neighbor_indices = NearestNeighbors(
            n_neighbors=neighbor_count, metric='cosine',
        ).fit(embeddings).kneighbors(return_distance=False)
        neighbor_labels = y_train[neighbor_indices]
        neighbor_matrix = np.zeros((len(class_names), len(class_names)), dtype=int)
        np.add.at(neighbor_matrix, (np.repeat(y_train, neighbor_count), neighbor_labels.ravel()), 1)
        neighbor_normalized = neighbor_matrix / np.maximum(
            neighbor_matrix.sum(axis=1, keepdims=True), 1,
        )
        np.savetxt(
            feature_dir / f"{spec['dir'].name}_knn_confusion.csv",
            neighbor_normalized, delimiter=',', fmt='%.5f',
            header=','.join(class_names), comments='',
        )
        figure, axis = plt.subplots(figsize=(11, 9))
        sns.heatmap(
            neighbor_normalized, vmin=0, vmax=1, cmap='Blues',
            xticklabels=class_names, yticklabels=class_names, ax=axis,
        )
        axis.set(
            xlabel='Neighbor annotation', ylabel='Query annotation',
            title=f"{spec['dir'].name} · {neighbor_count}-NN feature-space class distribution",
        )
        figure.tight_layout()
        save_rgb_png(figure, feature_dir / f"{spec['dir'].name}_knn_confusion.png", dpi=180)
        plt.show()
        plt.close(figure)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# %% [markdown] cell 11
# ## Step 4 — Build the shared image loaders
#
# The maintained data module applies each model's configured input size and augmentation from its YAML file, with the same ImageNet normalization. Validation preprocessing is deterministic.

# %% cell 12
for spec in MODEL_RUNS:
    data_config = spec['config']['data']
    train_config = spec['config']['train']
    model_seed = int(spec['config'].get('seed', SEED))
    train_loader = make_loader(
        train_ix.paths, train_ix.labels, spec['img_size'], train_config['batch_size'],
        train=True, num_workers=train_config['num_workers'],
        augmentation=data_config.get('augmentation'),
        balanced_sampling=bool(train_config.get('balanced_sampling', False)),
        seed=model_seed,
    )
    val_loader = make_loader(
        val_ix.paths, val_ix.labels, spec['img_size'], train_config['batch_size'],
        train=False, num_workers=train_config['num_workers'], seed=model_seed,
    )
    print(
        f"{spec['name']}: train batches={len(train_loader)}; "
        f"validation batches={len(val_loader)}"
    )

# %% [markdown] cell 13
# ## Step 5 — Define the epoch-level validation pass
#
# This block defines one prediction routine used by both checkpoint selection and the final report. During training it keeps only labels, predictions, and loss; Step 8 asks the same routine to retain probabilities for top-k and calibration metrics. The full report is rerun on the saved best checkpoint because it can come from an earlier epoch than the last one.

# %% cell 14
def predict_loader(model, loader, include_probabilities=False):
    """Run one shared validation pass and optionally retain class probabilities."""
    model.eval()
    loss_sum = 0.0
    y_true, y_pred = [], []
    probability_batches = [] if include_probabilities else None
    logit_batches = [] if include_probabilities else None

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels_on_device = labels.to(DEVICE)
            logits = model(images)

            loss_sum += nn.functional.cross_entropy(
                logits, labels_on_device, reduction='sum'
            ).item()
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

            if include_probabilities:
                probability_batches.append(
                    torch.softmax(logits, dim=1).cpu().numpy()
                )
                logit_batches.append(logits.cpu().numpy())

    count = len(y_true)
    result = {
        'y_true': np.asarray(y_true),
        'y_pred': np.asarray(y_pred),
        'loss': loss_sum / count,
        'probabilities': None,
        'logits': None,
    }
    if include_probabilities:
        result['probabilities'] = np.concatenate(probability_batches, axis=0)
        result['logits'] = np.concatenate(logit_batches, axis=0)
    return result


def evaluate_epoch(model, loader):
    """Collect the lightweight scores needed to select a checkpoint."""
    output = predict_loader(model, loader)
    return {
        'val_loss': output['loss'],
        'val_acc': 100.0 * float(np.mean(output['y_true'] == output['y_pred'])),
        'val_macro_f1': f1_score(
            output['y_true'], output['y_pred'], average='macro', zero_division=0
        ),
        'val_balanced_acc': balanced_accuracy_score(
            output['y_true'], output['y_pred']
        ),
    }

# %% [markdown] cell 15
# ## Step 6 — Define one reusable training function
#
# This function uses each model's YAML config for training and optimizer settings, including optional warmup and early stopping. The configured validation metric selects the best checkpoint. Each epoch reports train loss/accuracy, validation loss/accuracy/macro-F1/balanced accuracy, learning rates, elapsed minutes, and estimated time remaining. Test metrics are reported once in Step 10 after validation-based selection, never used for per-epoch monitoring. Ambiguity filtering uses training labels only, and the original full validation set remains the primary checkpoint-selection set.

# %% cell 16
def train_one_model(spec):
    """Train one architecture and save its best validation macro-F1 checkpoint."""
    name = spec['name']
    run_dir = spec['dir']
    run_config = spec['config']
    data_config = run_config['data']
    train_config = run_config['train']
    optim_config = run_config['optim']
    model_config = run_config['model']
    img_size = int(spec['img_size'])
    epochs = int(spec.get('epochs', train_config['epochs']))
    batch_size = int(spec.get('batch_size', train_config['batch_size']))
    num_workers = int(spec.get('num_workers', train_config['num_workers']))
    augmentation = data_config.get('augmentation')
    seed = int(spec.get('seed', run_config.get('seed', SEED)))
    pretrained = bool(model_config.get('pretrained', True))
    backbone_lr = float(spec.get('backbone_lr', optim_config['backbone_lr']))
    head_lr = float(spec.get('head_lr', optim_config['head_lr']))
    warmup_epochs = int(spec.get(
        'warmup_epochs',
        train_config.get('warmup_epochs', optim_config.get('warmup_epochs', 0)),
    ))
    warmup_start_factor = float(optim_config.get('warmup_start_factor', 0.1))
    min_lr = float(optim_config.get('min_lr', 0.0))
    weight_decay = float(optim_config['weight_decay'])
    loss_name = spec.get('loss', train_config.get('loss', 'cross_entropy'))
    class_weighted_loss = bool(
        spec.get('class_weighted_loss', train_config.get('class_weighted_loss', False))
    )
    balanced_sampling = bool(
        spec.get('balanced_sampling', train_config.get('balanced_sampling', False))
    )
    selection_metric = str(
        spec.get('selection_metric', train_config.get('selection_metric', 'val_macro_f1'))
    )
    if selection_metric not in {'val_acc', 'val_macro_f1', 'val_balanced_acc'}:
        raise ValueError(f'Unsupported selection metric: {selection_metric}')
    early_stopping_config = train_config.get('early_stopping', {})
    if isinstance(early_stopping_config, bool):
        early_stopping_enabled = early_stopping_config
        early_stopping_patience = train_config.get('early_stopping_patience')
    elif isinstance(early_stopping_config, dict):
        early_stopping_enabled = bool(early_stopping_config.get('enabled', False))
        early_stopping_patience = early_stopping_config.get(
            'patience', train_config.get('early_stopping_patience')
        )
    else:
        raise ValueError('train.early_stopping must be a mapping or boolean.')
    if early_stopping_enabled and (
        early_stopping_patience is None or int(early_stopping_patience) < 1
    ):
        raise ValueError('Enabled early stopping requires a positive patience.')
    early_stopping_patience = (
        int(early_stopping_patience) if early_stopping_enabled else None
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    # Reset the seed so each model starts under the same random conditions.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    target_mode = spec.get('target_mode', 'hard')
    recipe = spec.get('recipe', 'standard')
    training_paths = list(train_ix.paths)
    training_labels = list(train_ix.labels)
    training_distributions = None
    ambiguity_threshold = None
    if spec.get('clean_ambiguity_filter', False):
        training_rows = DATASET_AUDIT['splits']['train']['per_image']
        entropy_values = np.asarray([
            row['label_entropy'] for row in training_rows
            if row['label_entropy'] is not None
        ])
        ambiguity_threshold = float(np.quantile(entropy_values, 0.75))
        row_by_name = {Path(row['path']).name: row for row in training_rows}
        keep = [
            index for index, image_path in enumerate(training_paths)
            if not (
                row_by_name[Path(image_path).name]['majority_ratio'] < 0.6
                and row_by_name[Path(image_path).name]['label_entropy'] > ambiguity_threshold
            )
        ]
        training_paths = [training_paths[index] for index in keep]
        training_labels = [training_labels[index] for index in keep]
    if target_mode == 'soft':
        row_by_name = {
            Path(row['path']).name: row
            for row in DATASET_AUDIT['splits']['train']['per_image']
        }
        training_distributions = [
            row_by_name[Path(image_path).name]['annotation_distribution']
            for image_path in training_paths
        ]
        if any(not sum(target) for target in training_distributions):
            raise ValueError('Soft-label training requires usable annotations for every image.')
    if target_mode not in {'hard', 'soft'}:
        raise ValueError(f'Unsupported target mode: {target_mode}')
    settings = {
        'model_name': name,
        'pretrained': pretrained,
        'seed': seed,
        'img_size': img_size,
        'epochs': epochs,
        'batch_size': batch_size,
        'num_workers': num_workers,
        'learning_rate': backbone_lr,
        'backbone_lr': backbone_lr,
        'head_lr': head_lr,
        'weight_decay': weight_decay,
        'recipe': recipe,
        'target_mode': target_mode,
        'loss': loss_name,
        'class_weighted_loss': class_weighted_loss,
        'balanced_sampling': balanced_sampling,
        'augmentation': augmentation,
        'clean_ambiguity_filter': bool(spec.get('clean_ambiguity_filter', False)),
        'train_images_used': len(training_paths),
        'ambiguity_entropy_threshold': ambiguity_threshold,
        'warmup_epochs': warmup_epochs,
        'early_stopping': early_stopping_enabled,
        'early_stopping_patience': early_stopping_patience,
        'selection_metric': selection_metric,
        'config_path': str(spec['config_path']),
        'class_names': class_names,
        'data_root': str(DATA_ROOT),
    }
    (run_dir / 'config.json').write_text(json.dumps(settings, indent=2))

    print(
        f'{name} config: batch_size={batch_size}, epochs={epochs}, '
        f'backbone/head lr={backbone_lr:.2e}/{head_lr:.2e}, '
        f'weight_decay={weight_decay:.2e}, warmup_epochs={warmup_epochs}'
    )
    if target_mode == 'soft' and balanced_sampling:
        raise ValueError('balanced_sampling is not supported with soft-label targets.')
    if target_mode == 'soft':
        training_dataset = SceneDataset(
            training_paths,
            np.asarray(training_distributions, dtype=np.float32),
            build_transforms(img_size, train=True, augmentation=augmentation),
        )
        model_train_loader = DataLoader(
            training_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers,
        )
    else:
        model_train_loader = make_loader(
            training_paths, training_labels, img_size, batch_size,
            train=True, num_workers=num_workers, augmentation=augmentation,
            balanced_sampling=balanced_sampling, seed=seed,
        )
    model_val_loader = make_loader(
        val_ix.paths, val_ix.labels, img_size, batch_size,
        train=False, num_workers=num_workers, seed=seed,
    )

    model = build_model(
        len(class_names), name, pretrained=pretrained, img_size=img_size
    ).to(DEVICE)
    optimizer_groups = recipe_param_groups(
        model, recipe, backbone_lr, head_lr, weight_decay
    )
    class_weights = None
    if class_weighted_loss:
        counts = np.bincount(training_labels, minlength=len(class_names))
        weights = np.divide(
            len(training_labels), len(class_names) * counts,
            out=np.zeros(len(class_names), dtype=np.float32), where=counts > 0,
        )
        class_weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    if loss_name == 'cross_entropy':
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    elif loss_name == 'focal':
        criterion = FocalLoss(gamma=2.0, weight=class_weights)
    elif loss_name == 'soft_cross_entropy' and target_mode == 'soft':
        criterion = None
    else:
        raise ValueError(f'Unsupported loss/target combination: {loss_name}/{target_mode}')
    optimizer = optim.AdamW(
        optimizer_groups
    )
    scheduler = build_lr_scheduler(
        optimizer, epochs, warmup_epochs=warmup_epochs,
        warmup_start_factor=warmup_start_factor, min_lr=min_lr,
    )
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    history = []
    best_score = float('-inf')
    best_epoch = 0
    epochs_completed = 0
    epochs_without_improvement = 0
    stopped_early = False
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_images = 0
        total_correct = 0

        for images, labels in tqdm(
            model_train_loader,
            desc=f'{name} · epoch {epoch}/{epochs}',
            leave=False,
        ):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            target_indices = labels.argmax(dim=1) if target_mode == 'soft' else labels
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP,
            ):
                logits = model(images)
                if target_mode == 'soft':
                    loss = -(labels * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
                else:
                    loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(labels)
            total_images += len(labels)
            total_correct += (logits.detach().argmax(dim=1) == target_indices).sum().item()

        group_lrs = {
            group['group_name']: group['lr'] for group in optimizer.param_groups
        }
        lr_backbone = next(
            (lr for group, lr in group_lrs.items() if group.startswith('backbone_')),
            0.0,
        )
        lr_head = next(
            lr for group, lr in group_lrs.items() if group.startswith('head_')
        )
        row = {
            'epoch': epoch,
            'train_loss': total_loss / total_images,
            'train_acc': 100.0 * total_correct / total_images,
            'lr': lr_backbone,
            'lr_backbone': lr_backbone,
            'lr_head': lr_head,
            'lr_groups': group_lrs,
            **evaluate_epoch(model, model_val_loader),
        }
        if row[selection_metric] > best_score:
            best_score = row[selection_metric]
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                model,
                str(run_dir / 'best_model.pth'),
                class_names,
                name,
                img_size,
            )
        else:
            epochs_without_improvement += 1
        scheduler.step()
        epochs_completed = epoch
        elapsed_seconds = time.perf_counter() - start_time
        row['epoch_seconds'] = time.perf_counter() - epoch_start
        row['elapsed_minutes'] = elapsed_seconds / 60.0
        row['estimated_remaining_minutes'] = (
            elapsed_seconds / epoch * (epochs - epoch) / 60.0
        )
        history.append(row)
        print(
            f'{name} | epoch {epoch}/{epochs} | '
            f'train loss={row["train_loss"]:.4f}, '
            f'train acc={row["train_acc"]:.2f}% | '
            f'val loss={row["val_loss"]:.4f}, '
            f'val acc={row["val_acc"]:.2f}%, '
            f'val macro-F1={row["val_macro_f1"]:.4f}, '
            f'val balanced acc={row["val_balanced_acc"]:.3f} | '
            f'lr backbone/head={lr_backbone:.2e}/{lr_head:.2e} | '
            f'epoch={row["epoch_seconds"] / 60.0:.2f} min, '
            f'elapsed={row["elapsed_minutes"]:.2f} min, '
            f'ETA={row["estimated_remaining_minutes"]:.2f} min'
        )
        if (
            early_stopping_enabled
            and epochs_without_improvement >= early_stopping_patience
        ):
            stopped_early = True
            print(
                f'Early stopping after {epoch} epochs; '
                f'{selection_metric} did not improve for '
                f'{early_stopping_patience} consecutive epochs.'
            )
            break

    result = {
        'history': history,
        'best_epoch': best_epoch,
        'best_score': best_score,
        'epochs_completed': epochs_completed,
        'stopped_early': stopped_early,
        'selection_metric': selection_metric,
        'seconds': time.perf_counter() - start_time,
        'config': settings,
    }
    training_dir = run_dir / 'training'
    training_dir.mkdir(parents=True, exist_ok=True)
    (training_dir / 'history.json').write_text(json.dumps(result, indent=2))

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f'Completed {epochs_completed}/{epochs} epochs in '
        f'{result["seconds"] / 60.0:.2f} minutes; '
        f'best {selection_metric}={best_score:.4f} at epoch {best_epoch}.'
    )
    print(f'Best checkpoint saved to {run_dir / "best_model.pth"}')
    return result

# %% [markdown] cell 17
# ## Step 7 — Train the model runs separately
#
# The training cells run the three entries in `MODEL_RUNS`: ConvNeXtV2, SwinV2, and DINOv2. The DINOv2 entry uses the `1e-5` backbone and `3e-4` head learning rates and writes to its own run directory. To try a different DINOv2 learning rate, change that entry and output directory before training; no extra DINOv2 run configurations are included by default.

# %% [markdown] cell 18
# ### ConvNext V2

# %% cell 19
RESULTS = globals().setdefault('RESULTS', {})
RESULTS[MODEL_RUNS[0]['dir'].name] = train_one_model(MODEL_RUNS[0])

# %% cell 20
RESULTS = globals().setdefault('RESULTS', {})
if MODEL_RUNS[0]['dir'].name not in RESULTS:
    raise RuntimeError('Run the first training cell before training the SwinV2 model.')
RESULTS[MODEL_RUNS[1]['dir'].name] = train_one_model(MODEL_RUNS[1])

# %% cell 21
RESULTS = globals().setdefault('RESULTS', {})
missing_baselines = [spec['dir'].name for spec in MODEL_RUNS[:2] if spec['dir'].name not in RESULTS]
if missing_baselines:
    raise RuntimeError(
        f"Run the first two training cells before DINOv2; missing: {', '.join(missing_baselines)}"
    )
for spec in MODEL_RUNS[2:]:
    RESULTS[spec['dir'].name] = train_one_model(spec)

# %% [markdown] cell 22
# ## Step 8 — Compute the complete validation metrics
#
# Reload each best checkpoint and report validation metrics. Temperature scaling is cross-fitted within validation so ECE is measured on folds not used to fit each temperature; bootstrap intervals and risk-coverage curves summarize uncertainty. The supplied test split has already been used in prior analyses and is not fresh confirmatory evidence.

# %% cell 23
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from satscene.metrics import (
    calibration_summary,
    multiclass_brier_score,
    fit_temperature, risk_coverage_curve, stratified_bootstrap_intervals,
    wilson_interval,
)

VALID_METRICS = {}
VALID_OUTPUTS = {}
CLEAN_VALID_METRICS = {}
num_classes = len(class_names)
class_ids = list(range(num_classes))
top_k = min(3, num_classes)
top_k_key = f'top_{top_k}_accuracy'

for spec in MODEL_RUNS:
    name = spec['name']
    run_dir = spec['dir']
    img_size = spec['img_size']
    train_config = spec['config']['train']
    model_seed = int(spec['config'].get('seed', SEED))
    checkpoint_path = run_dir / 'best_model.pth'
    validation_dir = run_dir / 'validation'
    validation_dir.mkdir(parents=True, exist_ok=True)

    model_val_loader = make_loader(
        val_ix.paths, val_ix.labels, img_size, train_config['batch_size'],
        train=False, num_workers=train_config['num_workers'], seed=model_seed,
    )
    model = build_model(
        num_classes, name, pretrained=False, img_size=img_size
    )
    model = load_checkpoint(model, str(checkpoint_path), DEVICE)

    # Reuse Step 5's prediction pass, retaining probabilities for calibration
    # and top-k metrics this time.
    output = predict_loader(model, model_val_loader, include_probabilities=True)
    y_true = output['y_true']
    y_pred = output['y_pred']
    probabilities = output['probabilities']
    logits_array = output['logits']
    count = len(y_true)
    correct = int(np.sum(y_true == y_pred))
    accuracy = correct / count
    accuracy_ci = wilson_interval(correct, count)

    class_precision, class_recall, class_f1, class_support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=class_ids,
            average=None,
            zero_division=0,
        )
    )
    per_class = {
        class_name: {
            'precision': float(class_precision[class_id]),
            'recall': float(class_recall[class_id]),
            'f1-score': float(class_f1[class_id]),
            'support': int(class_support[class_id]),
        }
        for class_id, class_name in enumerate(class_names)
    }

    averages = {}
    for average in ('macro', 'micro', 'weighted'):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average=average, zero_division=0
        )
        averages.update({
            f'{average}_precision': float(precision),
            f'{average}_recall': float(recall),
            f'{average}_f1': float(f1),
        })

    top_indices = np.argpartition(
        probabilities, -top_k, axis=1
    )[:, -top_k:]
    top_k_accuracy = float(
        np.mean(np.any(top_indices == y_true[:, None], axis=1))
    )
    calibration = calibration_summary(probabilities, y_true, bins=10)
    bootstrap_ci = stratified_bootstrap_intervals(
        y_true, y_pred, num_classes, samples=2000, seed=model_seed,
    )
    from sklearn.model_selection import StratifiedKFold
    calibrated_probabilities = np.empty_like(probabilities)
    fold_temperatures = []
    calibration_splitter = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=model_seed,
    )
    for calibration_indices, heldout_indices in calibration_splitter.split(logits_array, y_true):
        temperature = fit_temperature(
            logits_array[calibration_indices], y_true[calibration_indices],
        )
        fold_temperatures.append(temperature)
        calibrated_probabilities[heldout_indices] = torch.softmax(
            torch.as_tensor(logits_array[heldout_indices]) / temperature, dim=1,
        ).numpy()
    calibrated_calibration = calibration_summary(
        calibrated_probabilities, y_true, bins=10,
    )
    risk_curve = risk_coverage_curve(probabilities, y_true)
    metrics = {
        'model': name,
        'split': 'valid',
        'n': count,
        'accuracy': accuracy,
        'accuracy_ci95': list(accuracy_ci),
        'stratified_bootstrap_ci95': bootstrap_ci,
        'cross_entropy_loss': output['loss'],
        'balanced_accuracy': float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        **averages,
        top_k_key: top_k_accuracy,
        'ece_top_label': calibration['ece'],
        'ece_cross_fitted_temperature': calibrated_calibration['ece'],
        'temperature_by_calibration_fold': fold_temperatures,
        'risk_coverage': risk_curve,
        'multiclass_brier_score': multiclass_brier_score(
            probabilities, y_true, num_classes
        ),
        'per_class': per_class,
        'calibration_bins': calibration['bins'],
    }
    VALID_METRICS[run_dir.name] = metrics
    VALID_OUTPUTS[run_dir.name] = {
        'y_true': y_true, 'y_pred': y_pred,
        'probabilities': probabilities, 'logits': logits_array,
    }
    (validation_dir / 'metrics.json').write_text(
        json.dumps(metrics, indent=2)
    )
    risk_figure, risk_axis = plt.subplots(figsize=(7, 5))
    risk_axis.plot(risk_curve['coverage'], risk_curve['risk'], color=BLUE)
    risk_axis.set(
        xlim=(0, 1), ylim=(0, 1), xlabel='Coverage', ylabel='Error risk',
        title=f'{run_dir.name} validation risk–coverage',
    )
    risk_axis.grid(True)
    risk_figure.tight_layout()
    save_rgb_png(risk_figure, validation_dir / 'risk_coverage.png', dpi=180)
    plt.close(risk_figure)

    if spec.get('clean_ambiguity_filter', False):
        train_entropies = [
            row['label_entropy'] for row in DATASET_AUDIT['splits']['train']['per_image']
            if row['label_entropy'] is not None
        ]
        threshold = float(np.quantile(train_entropies, 0.75))
        val_rows = DATASET_AUDIT['splits']['valid']['per_image']
        clean_mask = np.asarray([
            not (row['majority_ratio'] < 0.6 and row['label_entropy'] > threshold)
            for row in val_rows
        ])
        clean_truth, clean_pred = y_true[clean_mask], y_pred[clean_mask]
        clean_metrics = {
            'n': int(clean_mask.sum()),
            'accuracy': float(np.mean(clean_truth == clean_pred)),
            'macro_f1': float(f1_score(
                clean_truth, clean_pred, average='macro', zero_division=0,
            )),
            'balanced_accuracy': float(balanced_accuracy_score(clean_truth, clean_pred)),
            'entropy_threshold_from_train': threshold,
        }
        CLEAN_VALID_METRICS[run_dir.name] = clean_metrics
        (validation_dir / 'clean_validation_metrics.json').write_text(
            json.dumps(clean_metrics, indent=2)
        )

    with (validation_dir / 'per_class_metrics.csv').open('w', newline='') as file:
        writer = csv.DictWriter(
            file,
            fieldnames=['class', 'precision', 'recall', 'f1-score', 'support'],
        )
        writer.writeheader()
        for class_name, scores in per_class.items():
            writer.writerow({'class': class_name, **scores})

    with (validation_dir / 'predictions.csv').open('w', newline='') as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                'image_path', 'true_class', 'predicted_class',
                'confidence', 'correct',
            ],
        )
        writer.writeheader()
        for image_path, truth, prediction, probabilities_row in zip(
            val_ix.paths, y_true, y_pred, probabilities
        ):
            writer.writerow({
                'image_path': image_path,
                'true_class': class_names[truth],
                'predicted_class': class_names[prediction],
                'confidence': float(probabilities_row[prediction]),
                'correct': bool(truth == prediction),
            })

    confusion_counts = confusion_matrix(
        y_true, y_pred, labels=class_ids
    )
    confusion_normalized = confusion_counts / np.maximum(
        confusion_counts.sum(axis=1, keepdims=True), 1
    )
    np.savetxt(
        validation_dir / 'confusion_counts.csv', confusion_counts,
        delimiter=',', fmt='%d', header=','.join(class_names), comments='',
    )
    np.savetxt(
        validation_dir / 'confusion_normalized.csv', confusion_normalized,
        delimiter=',', fmt='%.5f', header=','.join(class_names), comments='',
    )

    figure, axes = plt.subplots(2, 2, figsize=(16, 12))
    sns.heatmap(
        confusion_counts, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        ax=axes[0, 0], cbar=False,
    )
    axes[0, 0].set_title('Confusion counts')
    sns.heatmap(
        confusion_normalized, annot=True, fmt='.2f', vmin=0, vmax=1,
        cmap='Blues', xticklabels=class_names, yticklabels=class_names,
        ax=axes[0, 1], cbar=False,
    )
    axes[0, 1].set_title('Row-normalized recall')
    for axis in axes[0]:
        axis.set_xlabel('Predicted')
        axis.set_ylabel('True')
        axis.tick_params(axis='x', rotation=60)
        axis.tick_params(axis='y', rotation=0)

    axes[1, 0].barh(
        class_names, [per_class[name]['f1-score'] for name in class_names],
        color=BLUE,
    )
    axes[1, 0].set_xlim(0, 1)
    axes[1, 0].set_title('Per-class F1')
    axes[1, 1].plot(
        [item['confidence'] for item in calibration['bins']],
        [item['accuracy'] for item in calibration['bins']],
        'o-', color=BLUE, label='Model',
    )
    axes[1, 1].plot([0, 1], [0, 1], '--', color=GRAY, label='Ideal')
    axes[1, 1].plot(
        [item['confidence'] for item in calibrated_calibration['bins']],
        [item['accuracy'] for item in calibrated_calibration['bins']],
        's--', color='#d17a22', label='Cross-fitted temperature',
    )
    axes[1, 1].set(
        xlim=(0, 1), ylim=(0, 1), xlabel='Confidence', ylabel='Accuracy',
        title=f"Reliability · ECE={calibration['ece']:.3f}, calibrated={calibrated_calibration['ece']:.3f}",
    )
    axes[1, 1].legend()
    figure.suptitle(
        f'{run_dir.name} validation diagnostics · n={count} · '
        f'accuracy={accuracy:.3f} · macro-F1={averages["macro_f1"]:.3f}'
    )
    figure.tight_layout()
    save_rgb_png(figure, validation_dir / 'diagnostics.png', dpi=180)
    plt.show()
    plt.close(figure)

    print(
        f'{run_dir.name}: accuracy={accuracy:.3f} '
        f'(95% CI {accuracy_ci[0]:.3f}–{accuracy_ci[1]:.3f}), '
        f'macro-F1={averages["macro_f1"]:.3f}, '
        f"bootstrap macro-F1 CI={bootstrap_ci['macro_f1']}, "
        f'balanced accuracy={metrics["balanced_accuracy"]:.3f}, '
        f'top-{top_k} accuracy={top_k_accuracy:.3f}, '
        f'ECE={calibration["ece"]:.3f}'
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

summary_keys = [
    'model', 'accuracy', 'accuracy_ci95', 'balanced_accuracy',
    'macro_precision', 'macro_recall', 'macro_f1', 'micro_f1',
    'weighted_f1', top_k_key, 'cross_entropy_loss', 'ece_top_label',
    'multiclass_brier_score', 'ece_cross_fitted_temperature',
]
comparison_path = ROOT / 'runs/comparison/validation/metrics.csv'
comparison_path.parent.mkdir(parents=True, exist_ok=True)
with comparison_path.open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=summary_keys)
    writer.writeheader()
    for result in sorted(
        VALID_METRICS.values(),
        key=lambda item: item['macro_f1'],
        reverse=True,
    ):
        writer.writerow({key: result[key] for key in summary_keys})

print('Saved the comparison CSV and each model’s validation reports and plots.')

# %% [markdown] cell 24
# ## Step 9a — Compare the headline validation scores
#
# The grouped chart compares headline validation scores. The radar summarizes aggregate trade-offs (its axes are correlated, so use it as a profile rather than a statistical test); the class heatmap exposes classes where models differ. ECE is inverted in the radar so higher is better, and validation support is included on the heatmap labels.

# %% cell 25
# Compare the main validation metrics from the detailed report.
metric_fields = [
    'accuracy', 'macro_f1', 'weighted_f1', 'balanced_accuracy', top_k_key,
]
model_names = list(VALID_METRICS)
positions = np.arange(len(model_names))
bar_width = 0.15

figure, axis = plt.subplots(figsize=(11, 6))
for metric_index, field in enumerate(metric_fields):
    offsets = positions + (metric_index - 2) * bar_width
    values = [VALID_METRICS[name][field] for name in model_names]
    axis.bar(
        offsets, values, bar_width,
        color=METRIC_COLORS[metric_index], label=field,
    )

axis.set_xticks(positions, model_names, rotation=15, ha='right')
axis.set_ylim(0, 1)
axis.set_ylabel('Score')
axis.set_title('Best-checkpoint validation metrics')
axis.grid(axis='y')
axis.legend()
figure.tight_layout()
save_rgb_png(
    figure, ROOT / 'runs/figures/model_comparison_score_metrics.png', dpi=180
)
plt.show()
plt.close(figure)

# Radar profile: all axes are oriented so higher is better.
radar_fields = [
    'accuracy', 'macro_f1', 'weighted_f1', 'balanced_accuracy',
    top_k_key, 'ece_top_label',
]
radar_labels = [
    'Accuracy', 'Macro-F1', 'Weighted-F1', 'Balanced accuracy',
    f'Top-{top_k} accuracy', '1 - ECE',
]
radar_angles = np.linspace(0, 2 * np.pi, len(radar_fields), endpoint=False)
radar_angles = np.concatenate((radar_angles, radar_angles[:1]))
figure, axis = plt.subplots(
    figsize=(8, 8), subplot_kw={'projection': 'polar'},
)
for model_name in model_names:
    metrics = VALID_METRICS[model_name]
    profile = [
        1 - metrics[field] if field == 'ece_top_label' else metrics[field]
        for field in radar_fields
    ]
    profile.append(profile[0])
    axis.plot(radar_angles, profile, linewidth=2, label=model_name)
    axis.fill(radar_angles, profile, alpha=0.08)
axis.set_xticks(radar_angles[:-1], radar_labels)
axis.set_ylim(0, 1)
axis.set_title('Validation performance profile (higher is better)', pad=24)
axis.legend(loc='upper left', bbox_to_anchor=(1.05, 1.10))
figure.tight_layout()
save_rgb_png(
    figure, ROOT / 'runs/figures/model_comparison_radar.png', dpi=180,
)
plt.show()
plt.close(figure)

# Per-class F1 prevents strong aggregate scores from hiding weak classes.
class_f1 = np.asarray([
    [VALID_METRICS[name]['per_class'][class_name]['f1-score']
     for class_name in class_names]
    for name in model_names
])
class_support = [
    VALID_METRICS[model_names[0]]['per_class'][class_name]['support']
    for class_name in class_names
]
class_labels_with_support = [
    f'{class_name}\n(n={support})'
    for class_name, support in zip(class_names, class_support)
]
figure, axis = plt.subplots(
    figsize=(max(14, len(class_names) * 0.9), 4.5),
)
sns.heatmap(
    class_f1, annot=True, fmt='.2f', vmin=0, vmax=1, cmap='YlGnBu',
    linewidths=0.5, xticklabels=class_labels_with_support,
    yticklabels=model_names, cbar_kws={'label': 'Validation F1'}, ax=axis,
)
axis.set_title('Per-class validation F1 by model')
axis.set_xlabel('Class and validation support')
axis.set_ylabel('Model')
axis.tick_params(axis='x', labelrotation=0)
figure.tight_layout()
save_rgb_png(
    figure, ROOT / 'runs/figures/per_class_f1_heatmap.png', dpi=180,
)
plt.show()
plt.close(figure)

# %% [markdown] cell 26
# ## Step 9b — Plot loss and validation accuracy across epochs
#
# Save two separate comparison graphs: one for training loss and one for validation accuracy. Each graph has a line for every model and uses epoch on the x-axis. The best-checkpoint epoch is marked for reference.

# %% cell 27
# Keep one comparison graph per requested quantity to avoid duplicate plots.
curve_specs = [
    (
        'train_loss',
        'Training loss by epoch',
        'Cross-entropy loss',
        'model_comparison_training_loss.png',
    ),
    (
        'val_acc',
        'Validation accuracy by epoch',
        'Accuracy (%)',
        'model_comparison_validation_accuracy.png',
    ),
]

for history_key, title, y_label, filename in curve_specs:
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for spec in MODEL_RUNS:
        run_name = spec['dir'].name
        rows = RESULTS[run_name]['history']
        epochs = [row['epoch'] for row in rows]
        values = [row[history_key] for row in rows]
        best_epoch = RESULTS[run_name]['best_epoch']

        color = MODEL_ID_COLORS[spec['name']]
        axis.plot(epochs, values, 'o-', color=color, label=run_name)
        best_value = rows[best_epoch - 1][history_key]
        axis.scatter(
            [best_epoch], [best_value], marker='*', s=130,
            color=color, zorder=5,
        )

    axis.set_title(title)
    axis.set_xlabel('Epoch')
    axis.set_ylabel(y_label)
    max_epochs = max(int(spec['config']['train']['epochs']) for spec in MODEL_RUNS)
    axis.set_xticks(range(1, max_epochs + 1))
    axis.grid(True)
    axis.legend()
    figure.tight_layout()
    save_rgb_png(figure, ROOT / 'runs/figures' / filename, dpi=180)
    plt.show()
    plt.close(figure)

# %% [markdown] cell 28
# ## Step 9c — Paired comparisons, repeated CV, and model efficiency
#
# Validation-set McNemar tests below are descriptive only because these predictions are also used for model selection. The optional repeated stratified CV uses the same folds across models and multiple seeds; it is computationally expensive but provides a stronger estimate of training/split variability. Efficiency figures are measured on the current device and PyTorch's FLOP counter only counts supported operations.

# %% cell 29
from itertools import combinations
from sklearn.model_selection import StratifiedKFold

baseline_specs = [MODEL_RUNS[0], MODEL_RUNS[1], MODEL_RUNS[2]]
paired_rows = []
for first, second in combinations(baseline_specs, 2):
    first_name, second_name = first['dir'].name, second['dir'].name
    comparison = mcnemar_exact(
        VALID_OUTPUTS[first_name]['y_true'],
        VALID_OUTPUTS[first_name]['y_pred'],
        VALID_OUTPUTS[second_name]['y_pred'],
    )
    paired_rows.append({
        'model_a': first_name, 'model_b': second_name, **comparison,
        'evidence_note': 'exploratory: validation also used for checkpoint/model selection',
    })
with (ROOT / 'runs/comparison/validation/mcnemar_exploratory.csv').open('w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=list(paired_rows[0]))
    writer.writeheader()
    writer.writerows(paired_rows)
for row in paired_rows:
    print(row)

RUN_REPEATED_CV = False
CV_FOLDS = 5
CV_SEEDS = (42, 43, 44)
if RUN_REPEATED_CV:
    from scipy.stats import ttest_rel
    from satscene.labels import SplitIndex

    original_train_ix, original_val_ix, original_seed = train_ix, val_ix, SEED
    cv_specs = [MODEL_RUNS[0], MODEL_RUNS[1], MODEL_RUNS[2]]
    cv_rows = []
    try:
        for cv_seed in CV_SEEDS:
            splitter = StratifiedKFold(
                n_splits=CV_FOLDS, shuffle=True, random_state=cv_seed,
            )
            for fold, (train_indices, val_indices) in enumerate(
                splitter.split(train_ix.paths, train_ix.labels), start=1,
            ):
                paths = np.asarray(original_train_ix.paths, dtype=object)
                labels = np.asarray(original_train_ix.labels, dtype=int)
                train_ix = SplitIndex(paths[train_indices].tolist(), labels[train_indices].tolist(), [])
                val_ix = SplitIndex(paths[val_indices].tolist(), labels[val_indices].tolist(), [])
                SEED = cv_seed
                for spec in cv_specs:
                    cv_spec = {
                        **spec,
                        'seed': cv_seed,
                        'dir': ROOT / 'runs/cross_validation' / spec['dir'].name
                        / f'seed_{cv_seed}' / f'fold_{fold}',
                    }
                    result = train_one_model(cv_spec)
                    best_row = next(
                        row for row in result['history']
                        if row['epoch'] == result['best_epoch']
                    )
                    cv_rows.append({
                        'model': spec['dir'].name,
                        'seed': cv_seed,
                        'fold': fold,
                        'n': len(val_ix.paths),
                        'macro_f1': result['best_score'],
                        'accuracy': best_row['val_acc'] / 100,
                        'balanced_accuracy': best_row['val_balanced_acc'],
                    })
    finally:
        train_ix, val_ix, SEED = original_train_ix, original_val_ix, original_seed

    cv_summary = {}
    for spec in cv_specs:
        run_name = spec['dir'].name
        run_rows = [row for row in cv_rows if row['model'] == run_name]
        cv_summary[run_name] = {
            metric: {
                'mean': float(np.mean([row[metric] for row in run_rows])),
                'std': float(np.std([row[metric] for row in run_rows], ddof=1)),
            }
            for metric in ('macro_f1', 'accuracy', 'balanced_accuracy')
        }
    seed_means = {
        run_name: [
            float(np.mean([
                row['macro_f1'] for row in cv_rows
                if row['model'] == run_name and row['seed'] == cv_seed
            ]))
            for cv_seed in CV_SEEDS
        ]
        for run_name in cv_summary
    }
    cv_pair_tests = []
    for first, second in combinations(cv_summary, 2):
        test = ttest_rel(seed_means[first], seed_means[second])
        cv_pair_tests.append({
            'model_a': first, 'model_b': second,
            'paired_seed_mean_f1_difference': float(np.mean(np.asarray(seed_means[first]) - np.asarray(seed_means[second]))),
            't_statistic': float(test.statistic), 'p_value': float(test.pvalue),
            'n_seeds': len(CV_SEEDS),
        })
    cv_dir = ROOT / 'runs/comparison/cross_validation'
    cv_dir.mkdir(parents=True, exist_ok=True)
    (cv_dir / 'summary.json').write_text(json.dumps({
        'fold_metrics': cv_rows,
        'mean_std': cv_summary,
        'paired_seed_tests': cv_pair_tests,
        'note': 'Three seeds are exploratory; paired t-test assumptions and low power remain limitations.',
    }, indent=2))
    print(json.dumps(cv_summary, indent=2))

RUN_EFFICIENCY_BENCHMARK = False
if RUN_EFFICIENCY_BENCHMARK:
    from torch.utils.flop_counter import FlopCounterMode

    architecture_specs = []
    for model_prefix in ('convnextv2_', 'swinv2_', 'vit_small_patch14_dinov2'):
        candidates_for_architecture = [
            spec for spec in MODEL_RUNS if spec['name'].startswith(model_prefix)
        ]
        architecture_specs.append(max(
            candidates_for_architecture,
            key=lambda spec: VALID_METRICS[spec['dir'].name]['macro_f1'],
        ))
    efficiency_rows = []
    for spec in architecture_specs:
        model = build_model(
            len(class_names), spec['name'], pretrained=False, img_size=spec['img_size'],
        ).to(DEVICE).eval()
        model = load_checkpoint(model, str(spec['dir'] / 'best_model.pth'), DEVICE)
        sample = torch.randn(1, 3, spec['img_size'], spec['img_size'], device=DEVICE)
        with torch.no_grad(), FlopCounterMode(display=False) as flop_counter:
            model(sample)
        flops = flop_counter.get_total_flops()
        for _ in range(10):
            with torch.no_grad():
                model(sample)
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        elif DEVICE.type == 'mps':
            torch.mps.synchronize()
        started = time.perf_counter()
        repeats = 50
        for _ in range(repeats):
            with torch.no_grad():
                model(sample)
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        elif DEVICE.type == 'mps':
            torch.mps.synchronize()
        latency_ms = 1000 * (time.perf_counter() - started) / repeats
        efficiency_rows.append({
            'run': spec['dir'].name,
            'parameters_m': sum(parameter.numel() for parameter in model.parameters()) / 1e6,
            'estimated_gflops_supported_ops': flops / 1e9,
            'batch1_latency_ms': latency_ms,
            'batch1_images_per_second': 1000 / latency_ms,
            'device': str(DEVICE), 'input_size': spec['img_size'],
        })
        del model, sample
    with (ROOT / 'runs/comparison/validation/efficiency.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(efficiency_rows[0]))
        writer.writeheader()
        writer.writerows(efficiency_rows)
    print('FLOPs are estimates over operations recognized by PyTorch FlopCounterMode.')
    print(efficiency_rows)

# %% [markdown] cell 30
# ## Step 9d — Validation robustness and saliency faithfulness ablations
#
# Both checks below are opt-in. Robustness uses mild brightness/contrast changes and Gaussian noise on validation images only. The deletion/insertion analysis uses input-gradient saliency, not Grad-CAM or attention rollout, and compares it with random pixel rankings. Treat the results as method-specific diagnostics, not proof that a heatmap explains model reasoning.

# %% cell 31
def select_architecture_runs():
    selected = []
    for model_prefix in ('convnextv2_', 'swinv2_', 'vit_small_patch14_dinov2'):
        candidates_for_architecture = [
            spec for spec in MODEL_RUNS if spec['name'].startswith(model_prefix)
        ]
        selected.append(max(
            candidates_for_architecture,
            key=lambda spec: VALID_METRICS[spec['dir'].name]['macro_f1'],
        ))
    return selected

RUN_ROBUSTNESS_CHECKS = False
if RUN_ROBUSTNESS_CHECKS:
    import pandas as pd

    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    perturbation_results = []
    for spec in select_architecture_runs():
        train_config = spec['config']['train']
        model_seed = int(spec['config'].get('seed', SEED))
        loader = make_loader(
            val_ix.paths, val_ix.labels, spec['img_size'], train_config['batch_size'],
            train=False, num_workers=train_config['num_workers'], seed=model_seed,
        )
        model = build_model(
            len(class_names), spec['name'], pretrained=False, img_size=spec['img_size'],
        ).to(DEVICE)
        model = load_checkpoint(model, str(spec['dir'] / 'best_model.pth'), DEVICE)
        condition_predictions = {
            name: [] for name in ('clean', 'brightness_0.9', 'brightness_1.1',
                                  'contrast_0.9', 'contrast_1.1', 'gaussian_noise_0.03')
        }
        collected_targets = []
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(DEVICE)
                collected_targets.extend(labels.tolist())
                rgb = (images * std + mean).clamp(0, 1)
                center = rgb.mean(dim=(1, 2, 3), keepdim=True)
                variants = {
                    'clean': rgb,
                    'brightness_0.9': (rgb * 0.9).clamp(0, 1),
                    'brightness_1.1': (rgb * 1.1).clamp(0, 1),
                    'contrast_0.9': ((rgb - center) * 0.9 + center).clamp(0, 1),
                    'contrast_1.1': ((rgb - center) * 1.1 + center).clamp(0, 1),
                    'gaussian_noise_0.03': (rgb + torch.randn_like(rgb) * 0.03).clamp(0, 1),
                }
                for condition, variant in variants.items():
                    normalized = (variant - mean) / std
                    condition_predictions[condition].extend(
                        model(normalized).argmax(dim=1).cpu().tolist()
                    )
        for condition, predictions in condition_predictions.items():
            perturbation_results.append({
                'run': spec['dir'].name,
                'condition': condition,
                'accuracy': float(np.mean(np.asarray(predictions) == collected_targets)),
                'macro_f1': float(f1_score(
                    collected_targets, predictions, average='macro', zero_division=0,
                )),
                'split': 'valid',
            })
        del model
    pd.DataFrame(perturbation_results).to_csv(
        ROOT / 'runs/comparison/validation/robustness.csv', index=False,
    )
    print(perturbation_results)

RUN_EXPLANATION_FAITHFULNESS = False
if RUN_EXPLANATION_FAITHFULNESS:
    from satscene.data import read_rgb

    fractions = np.linspace(0, 1, 11)
    faithfulness_rows = []
    faithfulness_curves = {}
    for spec in select_architecture_runs():
        model = build_model(
            len(class_names), spec['name'], pretrained=False, img_size=spec['img_size'],
        ).to(DEVICE)
        model = load_checkpoint(model, str(spec['dir'] / 'best_model.pth'), DEVICE)
        stored = VALID_OUTPUTS[spec['dir'].name]
        correct_indices = np.flatnonzero(stored['y_true'] == stored['y_pred'])[:10]
        model_curves = {'saliency_deletion': [], 'saliency_insertion': [],
                        'random_deletion': [], 'random_insertion': []}
        for sample_index in correct_indices:
            image = read_rgb(val_ix.paths[sample_index])
            sample = build_transforms(spec['img_size'], train=False)(image=image)['image']
            sample = sample.unsqueeze(0).to(DEVICE).requires_grad_(True)
            target = int(stored['y_pred'][sample_index])
            score = model(sample)[0, target]
            gradient = torch.autograd.grad(score, sample)[0]
            importance = gradient.abs().amax(dim=1).flatten()
            saliency_order = torch.argsort(importance, descending=True)
            pixels = sample.detach().flatten(start_dim=2)[0]
            total_pixels = pixels.shape[1]
            random_orders = [torch.randperm(total_pixels, device=DEVICE) for _ in range(5)]

            def intervention_curve(order, insertion):
                variants = []
                for fraction in fractions:
                    count_pixels = int(round(fraction * total_pixels))
                    current = torch.zeros_like(pixels) if insertion else pixels.clone()
                    if insertion:
                        current[:, order[:count_pixels]] = pixels[:, order[:count_pixels]]
                    else:
                        current[:, order[:count_pixels]] = 0
                    variants.append(current.reshape_as(sample[0]))
                batch = torch.stack(variants).to(DEVICE)
                with torch.no_grad():
                    return torch.softmax(model(batch), dim=1)[:, target].cpu().numpy()

            curves = {
                'saliency_deletion': intervention_curve(saliency_order, False),
                'saliency_insertion': intervention_curve(saliency_order, True),
                'random_deletion': np.mean([
                    intervention_curve(order, False) for order in random_orders
                ], axis=0),
                'random_insertion': np.mean([
                    intervention_curve(order, True) for order in random_orders
                ], axis=0),
            }
            for key, values in curves.items():
                model_curves[key].append(values)
                faithfulness_rows.append({
                    'run': spec['dir'].name,
                    'image_path': str(Path(val_ix.paths[sample_index]).relative_to(DATA_ROOT)),
                    'curve': key,
                    'auc': float(np.trapezoid(values, fractions)),
                    'split': 'valid',
                })
        faithfulness_curves[spec['dir'].name] = {
            key: np.mean(values, axis=0) for key, values in model_curves.items()
        }
        del model

    faithfulness_dir = ROOT / 'runs/comparison/validation/faithfulness'
    faithfulness_dir.mkdir(parents=True, exist_ok=True)
    with (faithfulness_dir / 'deletion_insertion.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(faithfulness_rows[0]))
        writer.writeheader()
        writer.writerows(faithfulness_rows)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for run_name, curves in faithfulness_curves.items():
        axes[0].plot(fractions, curves['saliency_deletion'], label=f'{run_name} saliency')
        axes[0].plot(fractions, curves['random_deletion'], '--', label=f'{run_name} random')
        axes[1].plot(fractions, curves['saliency_insertion'], label=f'{run_name} saliency')
        axes[1].plot(fractions, curves['random_insertion'], '--', label=f'{run_name} random')
    axes[0].set(title='Deletion · lower AUC is stronger', xlabel='Pixels removed', ylabel='Predicted-class probability')
    axes[1].set(title='Insertion · higher AUC is stronger', xlabel='Pixels revealed', ylabel='Predicted-class probability')
    for axis in axes:
        axis.set(xlim=(0, 1), ylim=(0, 1)); axis.grid(True); axis.legend(fontsize=7)
    figure.tight_layout()
    save_rgb_png(figure, faithfulness_dir / 'saliency_vs_random.png', dpi=180)
    plt.show()
    plt.close(figure)

# %% [markdown] cell 32
# ## Step 10 — Evaluate validation-selected checkpoints on the supplied test split
#
# Choose one model run per architecture by validation macro-F1 and evaluate it here without further tuning. The supplied test split has already been used in prior analyses, so these numbers and paired tests are descriptive rather than fresh confirmatory evidence. Use a newly collected independent set for final claims.

# %% cell 33
test_ix = collect_split(str(DATA_ROOT), 'test')
if not test_ix.paths:
    raise ValueError('No labeled test images found; inspect the dataset audit first.')
selected_specs = []
for model_prefix in ('convnextv2_', 'swinv2_', 'vit_small_patch14_dinov2'):
    candidates_for_architecture = [
        spec for spec in MODEL_RUNS if spec['name'].startswith(model_prefix)
    ]
    selected_specs.append(max(
        candidates_for_architecture,
        key=lambda spec: VALID_METRICS[spec['dir'].name]['macro_f1'],
    ))

TEST_OUTPUTS = {}
TEST_METRICS = {}
test_dir = ROOT / 'runs/comparison/test_diagnostics'
test_dir.mkdir(parents=True, exist_ok=True)
for spec in selected_specs:
    run_name = spec['dir'].name
    train_config = spec['config']['train']
    model_seed = int(spec['config'].get('seed', SEED))
    test_loader = make_loader(
        test_ix.paths, test_ix.labels, spec['img_size'], train_config['batch_size'],
        train=False, num_workers=train_config['num_workers'], seed=model_seed,
    )
    model = build_model(
        len(class_names), spec['name'], pretrained=False, img_size=spec['img_size'],
    ).to(DEVICE)
    model = load_checkpoint(model, str(spec['dir'] / 'best_model.pth'), DEVICE)
    output = predict_loader(model, test_loader, include_probabilities=True)
    y_true, y_pred = output['y_true'], output['y_pred']
    probabilities = output['probabilities']
    TEST_OUTPUTS[run_name] = output
    interval = stratified_bootstrap_intervals(
        y_true, y_pred, len(class_names), samples=2000, seed=model_seed,
    )
    metrics = {
        'run': run_name,
        'n': len(y_true),
        'loss': float(output['loss']),
        'accuracy': float(np.mean(y_true == y_pred)),
        'accuracy_ci95_wilson': list(wilson_interval(int(np.sum(y_true == y_pred)), len(y_true))),
        'stratified_bootstrap_ci95': interval,
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'ece_top_label': calibration_summary(probabilities, y_true)['ece'],
        'multiclass_brier_score': multiclass_brier_score(
            probabilities, y_true, len(class_names),
        ),
    }
    TEST_METRICS[run_name] = metrics
    run_test_dir = test_dir / run_name
    run_test_dir.mkdir(parents=True, exist_ok=True)
    (run_test_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    counts = confusion_matrix(y_true, y_pred, labels=class_ids)
    np.savetxt(
        run_test_dir / 'confusion_counts.csv', counts,
        delimiter=',', fmt='%d', header=','.join(class_names), comments='',
    )
    with (run_test_dir / 'predictions.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=[
            'image_path', 'true_class', 'predicted_class', 'confidence', 'correct',
        ])
        writer.writeheader()
        for path, truth, prediction, probability in zip(
            test_ix.paths, y_true, y_pred, probabilities,
        ):
            writer.writerow({
                'image_path': str(Path(path).relative_to(DATA_ROOT)),
                'true_class': class_names[truth],
                'predicted_class': class_names[prediction],
                'confidence': float(probability[prediction]),
                'correct': bool(truth == prediction),
            })
    print(
        f'FINAL TEST (after training; descriptive only) | {run_name} | '
        f'loss={metrics["loss"]:.4f} | '
        f'accuracy={100.0 * metrics["accuracy"]:.2f}% | '
        f'macro-F1={metrics["macro_f1"]:.4f} | '
        f'balanced acc={metrics["balanced_accuracy"]:.3f} | '
        f'weighted F1={metrics["weighted_f1"]:.4f} | '
        f'ECE={metrics["ece_top_label"]:.3f}'
    )
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

test_comparisons = []
for first, second in combinations(selected_specs, 2):
    first_name, second_name = first['dir'].name, second['dir'].name
    comparison = mcnemar_exact(
        TEST_OUTPUTS[first_name]['y_true'],
        TEST_OUTPUTS[first_name]['y_pred'],
        TEST_OUTPUTS[second_name]['y_pred'],
    )
    test_comparisons.append({
        'model_a': first_name, 'model_b': second_name, **comparison,
        'evidence_note': 'descriptive only: supplied test split was previously inspected',
    })
(test_dir / 'mcnemar_exploratory.json').write_text(json.dumps(test_comparisons, indent=2))
with (test_dir / 'metrics.csv').open('w', newline='') as file:
    fields = ['run', 'n', 'accuracy', 'accuracy_ci95_wilson', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'ece_top_label', 'multiclass_brier_score']
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows({key: row[key] for key in fields} for row in TEST_METRICS.values())

figure, axes = plt.subplots(1, len(selected_specs), figsize=(20, 7), squeeze=False)
for axis, spec in zip(axes.flat, selected_specs):
    counts = np.loadtxt(
        test_dir / spec['dir'].name / 'confusion_counts.csv', delimiter=',', skiprows=1,
    )
    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    sns.heatmap(
        normalized, annot=True, fmt='.2f', vmin=0, vmax=1, cmap='Blues',
        xticklabels=class_names, yticklabels=class_names, cbar=False, ax=axis,
    )
    axis.set_title(f"{spec['dir'].name} · test row-normalized recall")
    axis.set_xlabel('Predicted')
    axis.set_ylabel('True')
    axis.tick_params(axis='x', rotation=60)
    axis.tick_params(axis='y', rotation=0)
figure.tight_layout()
save_rgb_png(figure, test_dir / 'confusion_heatmaps.png', dpi=180)
plt.show()
plt.close(figure)

# %% [markdown] cell 34
# ## Step 11 — Review results, download artifacts, and run the local app
#
# The ZIP contains checkpoints, settings and history, audit outputs, validation and test diagnostics, feature projections when enabled, and efficiency/CV outputs when enabled. Use validation results for model selection. The supplied test split has prior-use limitations; use a new independent dataset for confirmatory claims.
#
# To run a downloaded checkpoint in the local app:
#
#     python -m satscene.app --config configs/default.yaml --checkpoint runs/MODEL_RUN/best_model.pth

# %% cell 35
# Rank model runs by validation macro-F1 and package their run folders.
for spec in sorted(MODEL_RUNS,key=lambda x:RESULTS[x['dir'].name]['best_score'],reverse=True):
    result=RESULTS[spec['dir'].name]
    best=next(row for row in result['history'] if row['epoch']==result['best_epoch'])
    print(f"{spec['dir'].name}: epoch={result['best_epoch']}, "
          f"val_acc={best['val_acc']:.2f}%, val_macro_f1={best['val_macro_f1']:.4f}")

archive=ROOT/'satscene_model_comparison_runs.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as zf:
    for spec in MODEL_RUNS:
        for file in spec['dir'].rglob('*'):
            if file.is_file():
                zf.write(file,file.relative_to(ROOT))
    for folder in [
        ROOT/'runs/comparison/dataset_audit',
        ROOT/'runs/comparison/frozen_features',
        ROOT/'runs/comparison/cross_validation',
        ROOT/'runs/comparison/test_diagnostics',
    ]:
        if folder.is_dir():
            for file in folder.rglob('*'):
                if file.is_file():
                    zf.write(file,file.relative_to(ROOT))
    for file in [
        ROOT/'runs/figures/model_comparison_training_loss.png',
        ROOT/'runs/figures/model_comparison_validation_accuracy.png',
        ROOT/'runs/figures/model_comparison_score_metrics.png',
        ROOT/'runs/figures/model_comparison_radar.png',
        ROOT/'runs/figures/per_class_f1_heatmap.png',
        ROOT/'runs/comparison/validation/metrics.csv',
    ]:
        zf.write(file,file.relative_to(ROOT))

if IN_COLAB:
    from google.colab import files
    files.download(str(archive))
else:
    print(f'Archive saved at {archive}')
