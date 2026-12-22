# CPU worker image. GPU models use Dockerfile.gpu (see docs/gpu-worker.md).
# Ubuntu 24.04 ships Python 3.12 and the MIT-licensed SoundFont that forge/music plays.
FROM ubuntu:24.04
RUN apt-get update \
  && apt-get install -y --no-install-recommends \
    python3 python3-venv fluidsynth ffmpeg musescore-general-soundfont \
  && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 forge && python3 -m venv /opt/forge
ENV PATH=/opt/forge/bin:$PATH
WORKDIR /app
COPY pyproject.toml ./
COPY forge_worker forge_worker
RUN pip install --no-cache-dir .
USER forge
CMD ["python", "-m", "forge_worker"]
