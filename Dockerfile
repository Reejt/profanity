FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CTranslate2, used by Faster-Whisper, needs the OpenMP runtime at inference time.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ml.txt requirements-multilingual.txt requirements-whisper.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Bake the required ASR model into the image. It is intentionally not fetched
# at request time, so audio analysis remains deterministic after deployment.
COPY backend ./backend
COPY setup_asr.py ./
RUN python setup_asr.py

COPY frontend ./frontend
COPY setup_multilingual.py ./
RUN python setup_multilingual.py

EXPOSE 5000

CMD ["/bin/sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120 backend.app:app"]
