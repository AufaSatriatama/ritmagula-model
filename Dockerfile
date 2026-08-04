FROM python:3.12.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    RITMAGULA_RISK_ARTIFACT_DIR=/app/artifacts/risk_v2

WORKDIR /app

RUN addgroup --system ritmagula && adduser --system --ingroup ritmagula ritmagula

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --requirement requirements.txt

COPY src ./src
COPY artifacts/risk_v2 ./artifacts/risk_v2

USER ritmagula

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import json,urllib.request; d=json.load(urllib.request.urlopen('http://127.0.0.1:8000/v2/health',timeout=2)); raise SystemExit(0 if d.get('ready') else 1)"

CMD ["python", "-m", "uvicorn", "ritmagula.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-server-header", "--no-access-log"]
