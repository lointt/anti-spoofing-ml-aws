FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/artifacts

WORKDIR /app

# Install runtime dependencies only (pin scikit-learn==1.5.0 to match SageMaker Training container)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    pip install --no-cache-dir --force-reinstall "scikit-learn==1.5.0"

# Bundle Production model artifact & metadata (immutable image = guaranteed reproducibility)
COPY artifacts ./artifacts

# Run as non-root user (AWS security best practice)
RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "anti_spoofing.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
