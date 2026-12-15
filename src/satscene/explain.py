"""Grad-CAM explanation service: why did the model predict this class?

Computes class-activation maps against any ``timm``-convention model that
exposes ``forward_features`` / ``forward_head``. The final feature map is
held, the selected logit is backpropagated, channel weights are the
global-average-pooled gradients, and the weighted activation map is
Rectified and normalized to [0, 1] (Selvaraju et al., 2017).

Three feature layouts are handled:

* conv maps ``(B, C, H, W)`` (ConvNeXtV2),
* token maps ``(B, T, C)`` with a leading class token (DINOv2 ViT),
* channels-last maps ``(B, H, W, C)`` (SwinV2).

The explanation runs on CPU (short passes, deterministic gradients) while
the predictor keeps its own device for regular inference. Explanations are
diagnostics: a highlighted region is not evidence that the model used that
region *correctly*.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except ImportError:  # pragma: no cover - opencv ships with the runtime deps
    cv2 = None

from .data import read_rgb


class ExplanationError(RuntimeError):
    """Raised when a model does not expose the timm feature/head API."""


def _analyze_layout(features: torch.Tensor) -> tuple[str, tuple[int, int] | None]:
    """Classify a native ``forward_features`` output for the CAM math.

    Returns ``("conv", None)`` for ``(B, C, H, W)``, ``("nhwc", None)`` for
    channels-last ``(B, H, W, C)``, or ``("tokens", (h, w))`` for token maps
    ``(B, T, C)`` where ``T - 1`` (class token dropped) is a square grid.
    """
    if features.ndim == 4:
        # Channels (largest dim) sit last in NHWC layouts like timm ConvNeXt,
        # and second in NCHW layouts like most CNN feature maps.
        if features.shape[-1] >= features.shape[1] and features.shape[-1] >= features.shape[2]:
            return "nhwc", None
        return "conv", None
    if features.ndim == 3:
        length = features.shape[1]
        side = int(round((length - 1) ** 0.5))
        if side * side + 1 == length or side * side == length:
            return "tokens", (side, side)
        raise ExplanationError(
            f"Cannot reshape {length} tokens to a square grid for Grad-CAM"
        )
    raise ExplanationError(f"Unsupported feature shape {tuple(features.shape)}")


def compute_gradcam(predictor, image_path: str) -> dict:
    """Grad-CAM for one image against the predictor's model.

    Returns the predicted class, calibrated confidence, the raw ``(h, w)``
    CAM in [0, 1], and the source image. Gradients are taken with respect to
    the *native* ``forward_features`` output, so ``forward_head`` always sees
    the layout it expects; only the CAM arithmetic is normalized. The model
    is temporarily moved to CPU so gradients are deterministic on every
    platform; regular predictor state is restored afterwards.
    """
    model = predictor.model
    if not (hasattr(model, "forward_features") and hasattr(model, "forward_head")):
        raise ExplanationError(
            "Grad-CAM needs a timm model with forward_features/forward_head"
        )
    device = predictor.device
    model = model.to("cpu").eval()
    try:
        rgb = read_rgb(image_path)
        tensor = predictor.transform(image=rgb)["image"].unsqueeze(0)
        # The model is on CPU here; compute probabilities directly instead of
        # routing through the predictor, which targets the original device.
        with torch.no_grad():
            logits = model(tensor)
            calibrated = F.softmax(logits, dim=1)
        index = int(calibrated.argmax(dim=1).item())
        predicted_class = predictor.class_names[index]
        confidence = float(calibrated[0, index].item())

        features = model.forward_features(tensor)
        if isinstance(features, dict):
            features = list(features.values())[-1]
        layout, grid = _analyze_layout(features)
        features = features.detach().requires_grad_(True)
        logits = model.forward_head(features)
        logits[0, index].backward()
        gradients = features.grad

        if layout == "conv":
            weights = gradients.mean(dim=(2, 3))
            cam = torch.relu((weights[..., None, None] * features).sum(dim=1))[0]
        elif layout == "nhwc":
            weights = gradients.mean(dim=(1, 2))
            cam = torch.relu((weights[..., None] * features).sum(dim=-1))[0]
        else:  # tokens: (B, T, C), possibly with a leading class token
            acts, grads = features, gradients
            if grid[0] * grid[1] + 1 == acts.shape[1]:
                acts, grads = acts[:, 1:, :], grads[:, 1:, :]
            weights = grads.mean(dim=1)  # (B, C)
            cam = torch.relu((weights.unsqueeze(1) * acts).sum(dim=-1))[0]
        cam = cam.detach().numpy()
        cam = (cam - cam.min()) / max(cam.max() - cam.min(), 1e-8)
        if grid is not None:
            cam = np.asarray(cam).reshape(grid[0], grid[1])
        return {
            "image_path": str(image_path),
            "predicted_class": predicted_class,
            "confidence": confidence,
            "cam": cam,
            "image": rgb,
        }
    finally:
        model.to(device).eval()


def overlay_cam(cam: np.ndarray, image: np.ndarray, output_path: str,
                alpha: float = 0.45, colormap: str = "jet") -> str:
    """Blend the CAM onto the source image and write a PNG overlay."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    resized = cv2.resize(cam, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR) \
        if cv2 is not None else _numpy_resize(cam, image.shape[0], image.shape[1])
    cmap = plt.get_cmap(colormap)
    heat = cmap(np.clip(resized, 0, 1))[..., :3]  # RGB in [0, 1]
    blended = (1 - alpha) * (image / 255.0) + alpha * heat
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(blended)
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def _numpy_resize(cam: np.ndarray, height: int, width: int) -> np.ndarray:
    rows = np.linspace(0, cam.shape[0] - 1, height)
    cols = np.linspace(0, cam.shape[1] - 1, width)
    row_idx = np.clip(rows.astype(int), 0, cam.shape[0] - 1)
    col_idx = np.clip(cols.astype(int), 0, cam.shape[1] - 1)
    return cam[row_idx][:, col_idx]


def explain_image(predictor, image_path: str, output_path: str) -> dict:
    """Compute Grad-CAM and write the blended overlay; returns the report."""
    result = compute_gradcam(predictor, image_path)
    result["overlay"] = overlay_cam(result.pop("cam"), result.pop("image"), output_path)
    return result


def main(argv: list[str] | None = None) -> None:
    """Grad-CAM CLI: explain one image's prediction as a heatmap overlay.

    Example:
        python -m satscene.explain --image tile.jpg --run convnextv2_tiny \
            --output runs/explain_tile.png
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Explain a prediction with a Grad-CAM overlay",
    )
    parser.add_argument("--image", required=True, help="image file to explain")
    parser.add_argument("--run", required=True,
                        help="run name under runs/, or a checkpoint path")
    parser.add_argument("--output", required=True, help="overlay PNG output path")
    args = parser.parse_args(argv)

    from .engine import ScenePredictor

    predictor = ScenePredictor(args.run)
    report = explain_image(predictor, args.image, args.output)
    print(f"Predicted {report['predicted_class']} "
          f"(calibrated confidence {report['confidence']:.3f})")
    print(f"Grad-CAM overlay written to {report['overlay']}")


if __name__ == "__main__":
    main()
