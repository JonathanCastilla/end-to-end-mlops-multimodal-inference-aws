FROM python:3.11-slim

WORKDIR /app

# 1. Dependencias del sistema
RUN apt-get update && apt-get install -y curl \
    && rm -rf /var/lib/apt/lists/*

# 2. Actualizar pip para evitar fallos de reanudación de descargas
RUN pip install --no-cache-dir --upgrade pip

COPY ./app/requirements.txt /app

# 3. Instalación de PyTorch CPU (usando --index-url directo y más timeout)
RUN pip install --no-cache-dir \
    --default-timeout=100 \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    -r requirements.txt

COPY ./app /app

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "5000"]