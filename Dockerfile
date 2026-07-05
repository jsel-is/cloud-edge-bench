FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY common/ ./common/
COPY graph_builder/ ./graph_builder/
COPY encoder/ ./encoder/
COPY api/ ./api/
COPY telemetry/ ./telemetry/
COPY storage/ ./storage/
COPY experiments/ ./experiments/
COPY infra/ ./infra/
COPY traffic/ ./traffic/

RUN pip install --no-cache-dir -e .

ENV CEB_API_HOST=0.0.0.0
ENV CEB_API_PORT=8080
ENV CEB_DEVICE=cpu

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')" || exit 1

CMD ["python", "-m", "api.main"]
