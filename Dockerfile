FROM python:3.10-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Исходники пайплайна, сервис предсказаний, обработанные данные и модели
COPY src/ src/
COPY app/ app/
COPY data/processed/ data/processed/
COPY models/ models/

EXPOSE 8000

# По умолчанию поднимаем FastAPI-сервис предсказаний.
# Пайплайн-команды (preprocess/train/...) задаются через docker-compose.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
