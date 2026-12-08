FROM nvcr.io/nvidia/pytorch:26.11-py3

# System libraries for headless MuJoCo/EGL rendering and video encoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    cmake \
    build-essential \
    pkg-config \
    libegl1 \
    libgl1 \
    libglew-dev \
    libosmesa6-dev \
    ffmpeg \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libswscale-dev \
    libswresample-dev \
    libavfilter-dev \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /workspace

# Install dependencies first for layer caching
COPY pyproject.toml uv.lock .python-version ./
ENV UV_NO_DEV=1
ENV MUJOCO_GL=egl
ENV PYOPENGL_PLATFORM=egl
RUN uv sync --locked --no-group dev --no-install-project

# Copy project source and install editable/project package
COPY README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY paper ./paper
RUN uv sync --locked --no-group dev

ENV PATH="/workspace/.venv/bin:$PATH"
ENTRYPOINT ["robot-intel"]
CMD ["--help"]
