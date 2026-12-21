<div align="center">

<img src="src/webapp/static/favicon.svg" alt="SatScene Studio logo" width="72" height="72">

# SatScene Studio

**Explore satellite imagery. Analyze places. Understand change.**

A local-first geospatial workspace for satellite scene classification, area analysis,
time-series comparison, GIS data, and AI-assisted review.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MIT License](https://img.shields.io/badge/License-MIT-brightgreen)](LICENSE)
[![Release](https://img.shields.io/github/v/release/neuralnishann/SatScene)](https://github.com/neuralnishann/SatScene/releases)

<img src="results/project_demo.gif" alt="SatScene Studio walkthrough" width="1100">

</div>

## Overview

SatScene combines a satellite scene-classification project with a desktop and browser
workspace for geospatial exploration. It is designed to keep analysis and optional
AI-assisted review on your device.

## Features

- Classify satellite scenes with pretrained ConvNeXtV2, SwinV2, and DINOv2 backbones.
- Explore map areas, compare dated imagery, and review land-cover and object summaries.
- Inspect GeoJSON, Shapefile, KML, GPX, CSV, GeoTIFF, and Cloud Optimized GeoTIFF data.
- Review model evidence and saved analyses in the SatScene Studio interface.
- Optionally use local Qwen vision-language agents on supported Apple Silicon systems.

Results are decision-support outputs, not verified ground truth. The benchmark uses a
small dataset and single-seed experiments; see the technical guide for the evaluation
and limitations.

## Download

<p>
  <a href="https://github.com/neuralnishann/SatScene/releases/latest">
    <img alt="Download SatScene Studio for macOS" src="https://img.shields.io/badge/Download-macOS%20DMG-111111?style=for-the-badge&amp;logo=apple&amp;logoColor=white">
  </a>
  <a href="https://github.com/neuralnishann/SatScene/releases/latest">
    <img alt="Download SatScene Studio for Windows" src="https://img.shields.io/badge/Download-Windows%20EXE-0078D4?style=for-the-badge&amp;logo=windows&amp;logoColor=white">
  </a>
</p>

Both buttons open the latest release. Choose the **arm64** or **x86_64** DMG for your
Mac, or the **Windows x64 setup EXE**. Installer requirements, platform notes, and
troubleshooting are in the [setup documentation](docs/MAC_SETUP.md).

## Run from source

Requires Python 3.10 or later. Create and activate a virtual environment, then install
the Studio desktop dependencies:

```bash
git clone https://github.com/neuralnishann/SatScene.git
cd SatScene
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[studio,studio-desktop]'
satscene-studio-desktop
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. To use the optional local AI
agents on supported Apple Silicon, also install `python -m pip install -e '.[local-ai]'`.
Model weights and dataset files are not all included in the source checkout; the
[technical guide](docs/TECHNICAL_GUIDE.md) explains setup and model assets.

## Documentation

- [Technical guide: architecture, dataset, methods, results, and reproducibility](docs/TECHNICAL_GUIDE.md)
- [macOS and desktop setup](docs/MAC_SETUP.md)
- [Workbench guide](docs/WORKBENCH.md)
- [Mathematical methods](docs/MATHEMATICAL_METHODS.md)
- [Dataset provenance](resources/README.md)

## Contributing

Bug reports, feature requests, and pull requests are welcome. For code changes, run the
relevant tests with `python -m pytest`; see the technical guide for development details.

## Citation and license

See [CITATION.cff](CITATION.cff) for citation metadata and the [MIT License](LICENSE)
for software licensing. Dataset, imagery, and pretrained-model licenses are separate;
check their original terms before redistribution.
