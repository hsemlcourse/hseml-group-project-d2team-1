"""FastAPI-приложение: REST API + веб-интерфейс для предсказания среднего чека."""
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import PredictionResponse, RestaurantFeatures

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent

# Путь к модели можно переопределить переменной окружения MODEL_PATH.
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "best_model.pkl"))
OPTIONS_PATH = APP_DIR / "options.json"

# Колонки в порядке, который ожидает обученный pipeline.
FEATURE_ORDER = [
    "online_order", "book_table", "rate", "votes",
    "location", "rest_type", "cuisines", "listed_in_type", "listed_in_city",
]

# Загружаемые при старте артефакты.
_model = None
_options: dict = {}


def _load_options() -> dict:
    if OPTIONS_PATH.exists():
        with open(OPTIONS_PATH, encoding="utf-8") as f:
            return json.load(f)
    log.warning("options.json не найден: %s", OPTIONS_PATH)
    return {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _model, _options
    _options = _load_options()
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
        log.info("Модель загружена: %s", MODEL_PATH)
    else:
        log.error(
            "Модель не найдена: %s. Сначала обучите её: python src/experiments.py",
            MODEL_PATH,
        )
    yield


app = FastAPI(
    title="Bangalore Restaurant Price Predictor",
    description=(
        "Предсказание среднего чека (обед на двоих) в ресторанах Бангалора "
        "по характеристикам заведения. Модель: HistGradientBoostingRegressor."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Проверка готовности сервиса."""
    return {
        "status": "ok" if _model is not None else "model_not_loaded",
        "model_path": str(MODEL_PATH),
        "model_loaded": _model is not None,
    }


@app.get("/api/options")
def options() -> dict:
    """Списки значений категориальных признаков для формы веб-интерфейса."""
    return _options


@app.post("/predict", response_model=PredictionResponse)
def predict(features: RestaurantFeatures) -> PredictionResponse:
    """Предсказать средний чек по характеристикам заведения."""
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Модель не загружена. Обучите её (python src/experiments.py) "
                "и перезапустите сервис."
            ),
        )

    row = features.model_dump()
    X = pd.DataFrame([row])[FEATURE_ORDER]
    try:
        pred = float(_model.predict(X)[0])
    except Exception as exc:  # noqa: BLE001
        log.exception("Ошибка предсказания")
        raise HTTPException(status_code=500, detail=f"Ошибка предсказания: {exc}")

    return PredictionResponse(
        approx_cost=round(pred, 2),
        currency="INR",
        model=MODEL_PATH.name,
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Веб-интерфейс."""
    html_path = APP_DIR / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


# Статика (CSS/JS), если понадобится отдавать файлы напрямую.
_static_dir = APP_DIR / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")
