FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    MENAGERIE_CACHE_DIR=/opt/menagerie

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE NOTICE THIRD_PARTY_NOTICES.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend ./backend
RUN uv sync --frozen --no-dev \
    && .venv/bin/python -c "import mujoco_menagerie; mujoco_menagerie.get('robotstudio_so101').spec('scene')"

ENV PATH="/app/.venv/bin:$PATH" \
    QURIE_HOME=/data \
    QURIE_HOST=0.0.0.0 \
    QURIE_PORT=8080 \
    QURIE_LOGIN=open \
    QURIE_COMPUTE=mac \
    QURIE_ARM=sim \
    QURIE_SIM_SPEED=1 \
    QURIE_AGENT=vertex \
    GOOGLE_CLOUD_LOCATION=global

EXPOSE 8080
CMD ["qurie", "serve", "--no-open"]
