# CPU worker image. GPU providers will get a separate CUDA-based image (see ROADMAP.md).
FROM python:3.12-slim
RUN useradd --create-home --uid 10001 forge
WORKDIR /app
COPY pyproject.toml ./
COPY forge_worker forge_worker
RUN pip install --no-cache-dir .
USER forge
CMD ["python", "-m", "forge_worker"]
