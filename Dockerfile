# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: builder
#   Installs uv, resolves all dependencies into a virtualenv using the frozen
#   uv.lock file, and pre-compiles bytecode to speed up cold starts.
#   No build-essential/gcc needed: all heavy packages (torch, prophet, xgboost,
#   numba) ship manylinux wheels for python3.11 x86_64.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm AS builder

# UV settings:
#   UV_LINK_MODE=copy  – copies files instead of hard-linking so the venv
#                        can be safely copied to a different filesystem layer.
#   UV_COMPILE_BYTECODE – pre-compiles .pyc files; shaves startup latency.
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir uv

# Use /app (not /build) so the venv's Python shebangs are written as
# "#!/app/.venv/bin/python" — which matches where the runtime stage places
# the venv. Building at a different path produces broken script wrappers
# because shebangs embed the absolute venv path at install time.
WORKDIR /app

# Copy dependency manifests first so package installation is cached separately
# from source code changes.
COPY pyproject.toml uv.lock ./

# First pass: install all non-dev dependencies without the project source.
# --frozen ensures we use uv.lock exactly.
# --no-install-project defers project source installation to the second pass.
RUN uv sync --frozen --no-dev --no-install-project

# Copy the full project source, then run a second sync to install the project
# package itself into the venv.
COPY . .
RUN uv sync --frozen --no-dev

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: runtime
#   Slim image with only the populated venv copied from the builder.
#   Runs as a non-root user (UID 1000) for security.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Predictable Hugging Face cache path (mounted as a named volume).
    HF_HOME=/home/appuser/.cache/huggingface \
    # Activate the venv copied from the builder stage.
    PATH="/app/.venv/bin:$PATH" \
    VIRTUAL_ENV=/app/.venv

# Runtime system packages:
#   curl        – used by the HEALTHCHECK command.
#   libgomp1    – required by xgboost at import time (OpenMP runtime).
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Create a non-root user with UID 1000 to match typical host UID, which
# avoids EACCES errors on bind-mounted ./data and ./mlruns directories.
RUN useradd -m -u 1000 appuser

# Pre-create directories that will be bind-mounted or used at runtime,
# owned by appuser so the container can write immediately.
RUN mkdir -p /app/data/raw /app/data/processed /app/mlruns && \
    mkdir -p /home/appuser/.cache/huggingface && \
    chown -R appuser:appuser /app /home/appuser

WORKDIR /app

# Copy the populated venv from the builder stage (same /app/.venv path so
# the shebangs baked into the script wrappers resolve correctly).
COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv

# Copy application source (includes .streamlit/config.toml, app.py, etc.).
# .dockerignore prevents data/raw CSVs, .venv, .git, etc. from being copied.
COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 7860

# Honor $PORT if set (Hugging Face Spaces injects PORT=7860); fall back to
# 8501 for local development and compose deployments.
ENV PORT=7860

# Health check polls the Streamlit internal health endpoint.
# Start period of 60 s allows prophet/torch to finish importing before the
# first check fires.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f "http://localhost:${PORT}/_stcore/health" || exit 1

# Invoke streamlit as a Python module rather than via its script wrapper.
# sh -c wrapper lets us interpolate ${PORT} at container start.
CMD ["sh", "-c", "python -m streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0"]
