FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM python:3.12-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md LICENSE MANIFEST.in ./
RUN uv sync --locked --no-install-project
COPY xaubot/ xaubot/
COPY microstructure/ microstructure/
RUN uv sync --locked --no-editable

FROM python:3.12-slim
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY --from=build /opt/venv /opt/venv
RUN mkdir -p /work/outputs && chown -R 10001:10001 /work
WORKDIR /work
USER 10001:10001
ENTRYPOINT ["xaubot"]
CMD ["demo"]
