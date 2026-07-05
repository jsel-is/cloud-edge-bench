FROM python:3.11-slim

WORKDIR /app
COPY app.py .

ENV CPU_MODE=medium
ENV CPU_INTENSITY=0.5
ENV PORT=8080

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')" || exit 1

CMD ["python", "app.py"]
