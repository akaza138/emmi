# Emmi: FastAPI + ONNX Runtime, sized for free CPU hosting (Render, Koyeb, Fly...).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EMMI_FORMULA_BEAM=1

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt

COPY app ./app
COPY static ./static
COPY models ./models
COPY run.py .

RUN useradd --create-home emmi && mkdir -p /app/data && chown -R emmi /app/data
USER emmi

EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
