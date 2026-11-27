FROM ghcr.io/astral-sh/uv:0.12.15 AS uv
FROM python:3.12-slim

WORKDIR /srv/math2tex
ENV PYTHONUNBUFFERED=1 UV_PYTHON_DOWNLOADS=never

COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra drift --no-cache && mkdir /data && chown 10001:10001 /data
COPY app/ app/

USER 10001:10001
EXPOSE 8000
CMD [".venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
