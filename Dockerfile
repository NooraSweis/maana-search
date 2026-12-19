FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MAANA_MODEL=intfloat/multilingual-e5-small

# CPU-only PyTorch keeps the image much smaller than the default GPU build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY maana ./maana
COPY data ./data
# Download the model and embed the FAQ at build time, so the container starts fast.
RUN python -c "from maana.engine import SearchEngine; SearchEngine()"

EXPOSE 8000
CMD ["uvicorn", "maana.api:app", "--host", "0.0.0.0", "--port", "8000"]
