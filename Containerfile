FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/bin:$PATH" \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    OPENVINO_TELEMETRY_OPTOUT=1 \
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# System libraries for Python 3.12, Git provenance, headless MuJoCo/EGL rendering, and video I/O
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    python3 \
    python3-dev \
    python3-venv \
    cmake \
    build-essential \
    pkg-config \
    libegl1 \
    libgl1 \
    libgles2 \
    libglew-dev \
    libosmesa6-dev \
    libtinfo6 \
    libgomp1 \
    ffmpeg \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    libavfilter-dev \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory /workspace

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /workspace

# Install locked dependencies into /opt/venv so host bind-mounts over /workspace never shadow the venv
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --extra libero --no-install-project

# Copy project files and install reflex-flow cleanly into /opt/venv
COPY README.md LICENSE NOTICE ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests
COPY paper ./paper
RUN uv sync --locked --extra libero

ENTRYPOINT ["reflex-flow"]
CMD ["--help"]
