[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/kOqwghv0)
# Предсказание среднего чека в ресторанах Бангалора

**Студент:** Яснов Тимофей Александрович  
**Группа:** БИВ235

## Оглавление

1. [Описание задачи](#описание-задачи)
2. [Структура репозитория](#структура-репозитория)
3. [Запуск](#запуск)
4. [Данные](#данные)
5. [Результаты](#результаты)
6. [Уменьшение размерности](#уменьшение-размерности)
7. [Обоснование финальной модели](#обоснование-финальной-модели)
8. [Отчёт](#отчёт)

## Описание задачи

**Задача:** Регрессия — предсказание примерной стоимости обеда на двоих (`approx_cost`) в ресторанах Бангалора по характеристикам заведения (тип кухни, локация, рейтинг, тип ресторана и др.).

**Датасет:** [Zomato Bangalore Restaurants](https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants) (~51 700 записей)

**Метрики:** R2, MAE, RMSE

## Структура репозитория

```
.
├── .github/workflows/ci.yml    # CI: Ruff + Flake8 линтинг
├── data/
│   ├── raw/                    # Исходный датасет zomato.csv
│   └── processed/              # train/val/test CSV после обработки
├── models/
│   ├── baseline_lr.pkl         # Baseline (LinearRegression)
│   └── best_model.pkl          # Лучшая модель (HGB_Deep)
├── report/
│   ├── images/                 # Графики и таблицы
│   └── report.md               # Финальный отчёт
├── src/
│   ├── preprocessing.py        # Очистка данных и разбиение
│   ├── modeling.py             # Baseline-модель
│   ├── experiments.py          # Продвинутые модели и ансамбли
│   └── dimensionality.py       # Уменьшение размерности
├── app/                        # FastAPI-сервис предсказаний
│   ├── main.py                 # Эндпоинты API + веб-интерфейс
│   ├── schemas.py              # Pydantic-схемы запроса/ответа
│   ├── options.json            # Значения категорий для формы
│   └── static/index.html       # Веб-интерфейс
├── tests/
│   └── test.py
├── Dockerfile                  # Docker-образ (API + пайплайн)
├── docker-compose.yml          # Сервисы: api, train, preprocess, lint
├── pyproject.toml              # Конфигурация ruff, flake8, pytest
├── requirements.txt            # Зависимости с версиями
├── setup.cfg                   # Flake8 конфигурация
└── README.md
```

## Запуск

```bash
# Клонировать и установить зависимости
git clone <url> && cd <repo-name>
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 1. Предобработка данных
python src/preprocessing.py

# 2. Baseline-модель
python src/modeling.py

# 3. Эксперименты (продвинутые модели + ансамбли + тюнинг)
python src/experiments.py

# 4. Уменьшение размерности
python src/dimensionality.py
```

### Docker

```bash
# Обучение моделей (результаты в models/ и report/)
docker compose run train

# Предобработка данных
docker compose run preprocess

# Уменьшение размерности
docker compose run dimensionality

# Линтинг (ruff + flake8)
docker compose run lint
```

## Сервис предсказаний (FastAPI + веб-интерфейс)

Веб-интерфейс и REST API для предсказания среднего чека по характеристикам
заведения. Использует обученную модель `models/best_model.pkl`.

### Запуск через Docker (рекомендуется)

```bash
# Поднять сервис (образ собирается автоматически)
docker compose up api
# Веб-интерфейс:  http://localhost:8000
# Swagger UI:     http://localhost:8000/docs
```

> Перед запуском нужна обученная модель `models/best_model.pkl`
> (`docker compose run train` или `python src/experiments.py`).

### Запуск локально

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Эндпоинты

| Метод | Путь           | Назначение                                  |
|-------|----------------|---------------------------------------------|
| GET   | `/`            | Веб-форма для ввода признаков и предсказания |
| GET   | `/docs`        | Swagger UI (интерактивная документация API) |
| GET   | `/health`      | Статус сервиса и факт загрузки модели       |
| GET   | `/api/options` | Списки значений категориальных признаков    |
| POST  | `/predict`     | Предсказание чека по JSON с признаками      |

### Пример запроса к API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "online_order": 1,
    "book_table": 1,
    "rate": 4.1,
    "votes": 775,
    "location": "Koramangala 5th Block",
    "rest_type": "Casual Dining",
    "cuisines": "North Indian, Chinese",
    "listed_in_type": "Dine-out",
    "listed_in_city": "Koramangala 5th Block"
  }'
# → {"approx_cost": 1056.16, "currency": "INR", "model": "best_model.pkl"}
```

Признаки совпадают с признаками обучения модели (`src/experiments.py`):
числовые `online_order`, `book_table`, `rate`, `votes` и категориальные
`location`, `rest_type`, `cuisines`, `listed_in_type`, `listed_in_city`.

## Данные

- **Исходные:** `data/raw/zomato.csv` — 51 717 записей, 17 колонок
- **Обработка:** удаление дубликатов (106), очистка рейтингов (9 920 пропусков заполнены медианой), обрезка выбросов по 1–99 перцентилю, заполнение пропусков категорий значением "Unknown"
- **Разбиение:** `GroupShuffleSplit` по имени ресторана (защита от утечки данных) — train 70% / val 14% / test 16%

## Результаты

### Сравнение моделей (Validation)

| Модель | MAE (₹) | RMSE (₹) | R2 |
|--------|---------|----------|------|
| **HGB_Deep** | **138.5** | **201.9** | **0.7380** |
| HistGradientBoosting | 137.0 | 202.3 | 0.7371 |
| HGB_tuned | 143.4 | 209.8 | 0.7171 |
| Ridge_tuned | 137.2 | 210.3 | 0.7159 |
| LinearRegression (baseline) | 137.2 | 210.3 | 0.7159 |
| Ridge | 137.9 | 210.5 | 0.7153 |
| VotingEnsemble (RF+HGB+Ridge) | 141.9 | 211.3 | 0.7132 |
| StackingEnsemble | 142.6 | 212.0 | 0.7111 |
| RandomForest | 143.8 | 215.3 | 0.7021 |
| RF_tuned | 144.3 | 217.7 | 0.6956 |

### Тест (Top-5)

| Модель | MAE (₹) | RMSE (₹) | R2 |
|--------|---------|----------|------|
| **HGB_Deep** | **142.8** | **212.9** | **0.7118** |
| HistGradientBoosting | 143.0 | 214.4 | 0.7077 |
| HGB_tuned | 145.2 | 219.3 | 0.6941 |
| Ridge_tuned | 145.9 | 220.9 | 0.6895 |
| LinearRegression | 145.9 | 220.9 | 0.6895 |

### Подбор гиперпараметров (GridSearchCV, cv=3)

| Модель | Лучшие параметры | CV R2 |
|--------|-----------------|-------|
| Ridge | alpha=0.01 | 0.7369 |
| RandomForest | n_estimators=300, max_depth=None, min_samples_leaf=3 | 0.8910 |
| HistGradientBoosting | max_iter=500, max_depth=14, lr=0.1, min_samples_leaf=10 | 0.8769 |

### Что улучшило результат

- **HistGradientBoosting вместо GradientBoosting** — в 100x быстрее, нативная поддержка категорий
- **OrdinalEncoder вместо OneHotEncoder** для деревьев — 9 признаков вместо 2247, ускорение обучения в 100x
- **Глубокие деревья (depth=12) + низкий learning_rate (0.05) + 500 итераций** — +0.022 R2 над baseline
- **L2-регуляризация (0.1)** — контроль переобучения при глубоких деревьях

![Сравнение моделей](report/images/metrics_comparison.png)
![Прирост над baseline](report/images/improvement_over_baseline.png)

## Уменьшение размерности

После OneHotEncoding — 2247 признаков. Эксперименты с PCA и TruncatedSVD:

| Метод | Компоненты | Val R2 |
|-------|-----------|--------|
| PCA + Ridge | 5 | 0.4748 |
| PCA + Ridge | 50 | 0.6041 |
| PCA + Ridge | 274 (95% var.) | 0.7191 |
| PCA + Ridge | 2247 (все) | 0.7305 |
| SVD + HGB | 100 | 0.7415 |
| SVD + HGB | 200 | 0.7548 |
| **HGB + OrdinalEnc** | **9** | **0.7380** |

- Для 90% дисперсии достаточно 110 PCA-компонент (сжатие 20x)
- SVD(200) + HGB даёт лучший абсолютный R2 (0.7548), но требует OHE-кодирования

![PCA — объяснённая дисперсия](report/images/pca_explained_variance.png)
![Размерность vs качество](report/images/dim_vs_performance.png)
![2D-проекции (PCA, t-SNE)](report/images/2d_projections.png)

## Обоснование финальной модели

**Финальная модель: HistGradientBoostingRegressor (HGB_Deep)**

| Критерий | HGB_Deep | LinearRegression | RandomForest |
|----------|----------|-----------------|--------------|
| R2 (val / test) | 0.7380 / 0.7118 | 0.7159 / 0.6895 | 0.7021 / — |
| MAE (test) | 142.8₹ | 145.9₹ | — |
| Время обучения | ~1.2s | ~0.5s | ~1.7s |
| Переобучение | Низкое (gap 0.026) | Низкое | Высокое |
| Нужна dim. reduction | Нет | Да (OHE→2247) | Нет |

**Почему HGB_Deep:**

1. **Лучшая точность** — R2=0.7380 на val, 0.7118 на test, превосходит все остальные модели
2. **Минимальный разрыв val/test** (0.026) — хорошая обобщающая способность
3. **Не требует уменьшения размерности** — работает на 9 OrdinalEncoded признаках
4. **Встроенная регуляризация** — L2, min_samples_leaf, низкий learning_rate контролируют переобучение

![Обоснование выбора](report/images/final_model_justification.png)
![Тест top-5 моделей](report/images/test_final_comparison.png)

## Отчёт

Финальный отчёт: [`report/report.md`](report/report.md)
