"""Shared RGB colors and opaque export settings for project figures."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from PIL import Image
from cycler import cycler


WHITE = "#FFFFFF"
DARK = "#202A35"
GRAY = "#65717E"
GRID = "#D9DEE5"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
SKY_BLUE = "#56B4E9"
PURPLE = "#CC79A7"
PALE_GREEN = "#E6F4EA"
PALE_ORANGE = "#FFF3E0"
PALE_GRAY = "#F2F4F7"

MODEL_COLORS = {
    "ConvNeXtV2-Tiny": BLUE,
    "SwinV2-Tiny": VERMILLION,
    "DINOv2 ViT-S/14": GREEN,
}

MODEL_ID_COLORS = {
    "convnextv2_tiny.fcmae_ft_in1k": BLUE,
    "swinv2_tiny_window8_256.ms_in1k": VERMILLION,
    "vit_small_patch14_dinov2.lvd142m": GREEN,
}

METRIC_COLORS = (BLUE, VERMILLION, GREEN, ORANGE, PURPLE)


def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "axes.edgecolor": GRAY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.facecolor": WHITE,
            "axes.prop_cycle": cycler(color=[BLUE, VERMILLION, GREEN]),
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 1.0,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "savefig.edgecolor": WHITE,
            "savefig.transparent": False,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_rgb_png(fig: Figure, path: str | Path, **kwargs: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        destination,
        facecolor=WHITE,
        edgecolor=WHITE,
        transparent=False,
        **kwargs,
    )
    with Image.open(destination) as image:
        rgb_image = image.convert("RGB")
    rgb_image.save(destination, format="PNG")
