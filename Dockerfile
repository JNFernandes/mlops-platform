# One image for every Python service: MLflow server, Prefect server, pipeline, API
FROM python:3.12-slim

# uv: same tool and same lockfile as on your machine
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# 1) Dependencies only. Cached: rebuilt only when pyproject.toml / uv.lock change
COPY pyproject.toml uv.lock README.md .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) Your code. Fast: changes here don't reinstall dependencies
COPY src ./src
RUN uv sync --frozen --no-dev