# CPU image:  docker build -t sln .
# GPU image:  docker build -t sln:gpu --build-arg TORCH_EXTRA=cu128 .   (run with --gpus all)
# Run:        docker run -p 8000:8000 -v /path/to/run_dir:/model:ro sln
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
ARG TORCH_EXTRA=cpu
WORKDIR /app
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# Dependencies first, so code changes do not reinstall torch.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --extra ${TORCH_EXTRA} --extra serve

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --locked --no-dev --extra ${TORCH_EXTRA} --extra serve

RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["/app/.venv/bin/sln", "serve", "/model", "--host", "0.0.0.0", "--port", "8000"]
