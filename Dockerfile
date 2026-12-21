# SatScene Studio — container image
#
# Recommended: docker compose up --build
#
# The image is intended for the local browser API and CPU scene classifier.
# Apple-Silicon-only MLX agent weights are not loaded inside Linux Docker.

# Refresh the digest deliberately to pick up upstream security updates.
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCH_HOME=/tmp/torch \
    SATSCENE_STUDIO_HOST=0.0.0.0 \
    SATSCENE_STUDIO_REMOTE_AUTH=1 \
    SATSCENE_ALLOWED_HOSTS=*

ARG APP_UID=1000

# OpenCV (albumentations) needs libglib; headless wheels need no X libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system satscene \
    && useradd --uid "$APP_UID" --gid satscene --create-home \
       --shell /usr/sbin/nologin satscene

WORKDIR /app

COPY pyproject.toml README.md requirements-docker.lock ./
COPY src ./src

RUN python -m pip install \
        --require-hashes \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        -r requirements-docker.lock \
    && python -m pip install --no-deps --no-build-isolation .

RUN mkdir -p /app/runs /app/data \
    && chown satscene:satscene /app/runs /app/data

USER satscene

RUN python -c "import rasterio, torch, torchvision, timm; import satscene.webserver as app; assert app.STATIC_DIR.is_dir(), app.STATIC_DIR; print(f'CPU runtime: torch {torch.__version__}, torchvision {torchvision.__version__}, timm {timm.__version__}, rasterio {rasterio.__version__}; frontend: {app.STATIC_DIR}')"

EXPOSE 8000

ENTRYPOINT ["python", "-m", "satscene.webserver"]
