FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY scripts ./scripts

RUN mkdir -p /app/artifacts /app/reports

EXPOSE 8000

CMD ["uvicorn", "payguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
