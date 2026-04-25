import argparse
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"

TARGET = "approx_cost"
SEED = 42

NUM_FEATURES = [
    "online_order", "book_table", "rate", "votes",
]
CAT_FEATURES = [
    "location", "rest_type", "cuisines",
    "listed_in_type", "listed_in_city",
]
DROP_FEATURES = ["name", "dish_liked"]


def load_split(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    drop = [c for c in DROP_FEATURES if c in df.columns]
    X = df.drop(columns=[TARGET] + drop)
    y = df[TARGET]
    return X, y


def build_baseline() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(
            handle_unknown="ignore", sparse_output=False,
        ), CAT_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ])


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    log.info("%s — MAE: %.1f, RMSE: %.1f, R²: %.4f", name, mae, rmse, r2)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def run(data_dir: Path = DATA_DIR, seed: int = SEED) -> None:
    np.random.seed(seed)

    X_train, y_train = load_split(data_dir / "train.csv")
    X_val, y_val = load_split(data_dir / "val.csv")
    X_test, y_test = load_split(data_dir / "test.csv")

    log.info(
        "Features: num=%s, cat=%s (seed=%d)",
        NUM_FEATURES, CAT_FEATURES, seed,
    )

    mean_pred = np.full(len(y_val), y_train.mean())
    evaluate("Mean (val)", y_val.values, mean_pred)

    pipe = build_baseline()
    pipe.fit(X_train, y_train)

    evaluate("LinearRegression (train)", y_train.values, pipe.predict(X_train))
    evaluate("LinearRegression (val)", y_val.values, pipe.predict(X_val))
    evaluate("LinearRegression (test)", y_test.values, pipe.predict(X_test))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_DIR / "baseline_lr.pkl")
    log.info("Модель сохранена: %s", MODEL_DIR / "baseline_lr.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline model")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(data_dir=args.data, seed=args.seed)
