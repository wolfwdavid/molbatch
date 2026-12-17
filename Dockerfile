# One image for both stages. Pins mirror uv.lock; torch is the CPU-only wheel.
FROM python:3.12-slim
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0+cpu rdkit==2026.9.3 numpy==2.5.5 boto3==1.45.2
COPY src/molbatch /app/molbatch
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
USER 1000
ENTRYPOINT ["python", "-m", "molbatch"]
