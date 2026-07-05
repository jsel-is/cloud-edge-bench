FROM python:3.11-slim

WORKDIR /app
COPY app.py .

ENV MEMORY_TARGET_MB=256
ENV MEMORY_MODE=gradual
ENV AUTO_ALLOCATE=true
ENV PORT=8080

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')" || exit 1

CMD ["python", "app.py"]
