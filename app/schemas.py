"""Pydantic-схемы запроса и ответа сервиса предсказаний."""
from pydantic import BaseModel, Field


class RestaurantFeatures(BaseModel):
    """Признаки заведения, на основе которых предсказывается средний чек.

    Совпадают с признаками, на которых обучена модель
    (см. src/experiments.py: NUM_FEATURES + CAT_FEATURES).
    """

    online_order: int = Field(
        1, ge=0, le=1,
        description="Приём онлайн-заказов (1 — да, 0 — нет)",
    )
    book_table: int = Field(
        0, ge=0, le=1,
        description="Возможность брони столика (1 — да, 0 — нет)",
    )
    rate: float = Field(
        3.7, ge=0.0, le=5.0,
        description="Рейтинг заведения по шкале 0–5",
    )
    votes: int = Field(
        41, ge=0,
        description="Количество отзывов/голосов",
    )
    location: str = Field("BTM", description="Район расположения")
    rest_type: str = Field("Casual Dining", description="Тип ресторана")
    cuisines: str = Field("North Indian", description="Кухни (через запятую)")
    listed_in_type: str = Field("Dine-out", description="Категория листинга")
    listed_in_city: str = Field("BTM", description="Город/зона листинга")

    model_config = {
        "json_schema_extra": {
            "example": {
                "online_order": 1,
                "book_table": 0,
                "rate": 4.1,
                "votes": 775,
                "location": "Koramangala 5th Block",
                "rest_type": "Casual Dining",
                "cuisines": "North Indian, Chinese",
                "listed_in_type": "Dine-out",
                "listed_in_city": "Koramangala 5th Block",
            }
        }
    }


class PredictionResponse(BaseModel):
    """Ответ с предсказанной стоимостью обеда на двоих."""

    approx_cost: float = Field(..., description="Предсказанный средний чек, ₹")
    currency: str = Field("INR", description="Валюта")
    model: str = Field(..., description="Имя загруженной модели")
