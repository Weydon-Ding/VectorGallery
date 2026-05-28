FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY client/requirements.txt /app/client/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/client/requirements.txt

COPY client /app/client

EXPOSE 5000

CMD ["python", "-m", "client.app.run_web"]
