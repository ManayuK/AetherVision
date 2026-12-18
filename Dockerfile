FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg git build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir setuptools wheel cython

COPY requirements-api.txt .
RUN pip install --no-cache-dir --no-build-isolation -r requirements-api.txt

RUN sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/' \
        /usr/local/lib/python3.11/site-packages/basicsr/data/degradations.py

COPY backend ./backend
COPY evaluation ./evaluation

EXPOSE 8000
CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
