FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
# No uv cache in the image: it held a second copy of torch in its layers and
# the 2026-12-11 rebuild on cloud ran out of disk.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1
# Persisted HF model cache (see compose volume) so ~3GB of transformer weights
# are downloaded once, not on every container restart.
ENV HF_HOME=/app/hf_cache

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
RUN uv sync --frozen --no-dev

# Stamped at build time so every metrics row records which code produced it.
# Without it, `census_runs` / `coordination/kind=run_metrics` cannot be split on
# a parameter change - which is exactly how the census-tuning Q2 figure came to
# average the old behaviour with the new. Deploy with:
#   GIT_SHA=$(git rev-parse --short HEAD) docker compose up -d --build
ARG GIT_SHA=""
ENV GIT_SHA=$GIT_SHA

ENTRYPOINT ["uv", "run", "--no-sync", "kma-enrich"]
CMD ["--loop"]
