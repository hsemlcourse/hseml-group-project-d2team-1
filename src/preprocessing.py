import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "zomato.csv"
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

TARGET = "approx_cost"
SEED = 42


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    log.info("Загружено строк: %d, колонок: %d", *df.shape)
    return df


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={
        "approx_cost(for two people)": TARGET,
        "listed_in(type)": "listed_in_type",
        "listed_in(city)": "listed_in_city",
    })


def clean_target(df: pd.DataFrame) -> pd.DataFrame:
    df[TARGET] = (
        df[TARGET]
        .astype(str)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    before = len(df)
    df = df.dropna(subset=[TARGET])
    log.info("Удалено строк без target: %d", before - len(df))
    return df


def clean_rate(df: pd.DataFrame) -> pd.DataFrame:
    df["rate"] = (
        df["rate"]
        .astype(str)
        .str.replace("/5", "", regex=False)
        .str.strip()
    )
    df["rate"] = df["rate"].replace(["NEW", "-", "nan", ""], np.nan)
    df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
    return df


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    bool_map = {"Yes": 1, "No": 0}
    for col in ("online_order", "book_table"):
        df[col] = df[col].map(bool_map)

    df["votes"] = (
        pd.to_numeric(df["votes"], errors="coerce")
        .fillna(0)
        .astype(int)
    )
    return df


DROP_COLS = ["url", "address", "phone", "reviews_list", "menu_item"]


def drop_columns(df: pd.DataFrame) -> pd.DataFrame:
    to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=to_drop)
    log.info("Удалены колонки: %s", to_drop)
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    log.info("Удалено полных дубликатов: %d", before - len(df))
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Пропуски до обработки:\n%s", df.isnull().sum().to_string())

    df["rate"] = df["rate"].fillna(df["rate"].median())

    cat_fill = (
        "rest_type", "cuisines", "dish_liked",
        "location", "listed_in_type", "listed_in_city",
    )
    for col in cat_fill:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    log.info("Пропуски после обработки:\n%s", df.isnull().sum().to_string())
    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    q1 = df[TARGET].quantile(0.01)
    q99 = df[TARGET].quantile(0.99)
    before = len(df)
    df = df[(df[TARGET] >= q1) & (df[TARGET] <= q99)]
    log.info(
        "Удалено выбросов target (1%%-99%%): %d  (диапазон %.0f–%.0f)",
        before - len(df), q1, q99,
    )
    return df


CORR_THRESHOLD = 0.85


def cramers_v(col1: pd.Series, col2: pd.Series) -> float:
    ct = pd.crosstab(col1, col2)
    chi2 = chi2_contingency(ct)[0]
    n = ct.sum().sum()
    k = min(ct.shape) - 1
    if k == 0 or n == 0:
        return 0.0
    return np.sqrt(chi2 / (n * k))


def analyze_correlations(df: pd.DataFrame, out_dir: Path) -> list[str]:
    num_cols = df.select_dtypes(include="number").columns.tolist()
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr, annot=True, fmt=".2f",
        cmap="coolwarm", center=0, ax=ax,
    )
    ax.set_title("Correlation matrix (numeric)")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "correlation_matrix.png", dpi=150)
    plt.close(fig)
    log.info(
        "Матрица корреляции сохранена: %s",
        out_dir / "correlation_matrix.png",
    )

    drop_candidates: list[str] = []

    high_pairs = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            r = abs(corr.iloc[i, j])
            if r >= CORR_THRESHOLD:
                high_pairs.append((num_cols[i], num_cols[j], r))
    if high_pairs:
        for a, b, r in high_pairs:
            log.info(
                "Высокая корреляция: %s ↔ %s = %.3f",
                a, b, r,
            )
            if b != TARGET:
                drop_candidates.append(b)
    else:
        log.info(
            "Числовых пар с корреляцией >= %.2f нет",
            CORR_THRESHOLD,
        )

    cat_cols = df.select_dtypes(include="object").columns.tolist()
    if "name" in cat_cols:
        cat_cols.remove("name")
    cat_pairs = []
    for i in range(len(cat_cols)):
        for j in range(i + 1, len(cat_cols)):
            v = cramers_v(df[cat_cols[i]], df[cat_cols[j]])
            if v >= CORR_THRESHOLD:
                cat_pairs.append((cat_cols[i], cat_cols[j], v))
    if cat_pairs:
        for a, b, v in cat_pairs:
            log.info(
                "Cramér's V: %s ↔ %s = %.3f",
                a, b, v,
            )
            drop_candidates.append(b)
    else:
        log.info(
            "Категориальных пар с V >= %.2f нет",
            CORR_THRESHOLD,
        )

    return drop_candidates


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = df["name"]

    gss_test = GroupShuffleSplit(
        n_splits=1, test_size=test_size,
        random_state=random_state,
    )
    rest_idx, test_idx = next(
        gss_test.split(df, groups=groups),
    )
    df_rest, df_test = df.iloc[rest_idx], df.iloc[test_idx]

    val_frac = val_size / (1 - test_size)
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=val_frac,
        random_state=random_state,
    )
    train_idx, val_idx = next(
        gss_val.split(df_rest, groups=df_rest["name"]),
    )
    df_train = df_rest.iloc[train_idx]
    df_val = df_rest.iloc[val_idx]

    log.info(
        "Сплит: train=%d (%.1f%%), val=%d (%.1f%%), test=%d (%.1f%%)",
        len(df_train), 100 * len(df_train) / len(df),
        len(df_val), 100 * len(df_val) / len(df),
        len(df_test), 100 * len(df_test) / len(df),
    )

    leaked = set(df_train["name"]) & set(df_test["name"])
    assert not leaked, f"Leak train↔test: {leaked}"
    leaked_v = set(df_train["name"]) & set(df_val["name"])
    assert not leaked_v, f"Leak train↔val: {leaked_v}"

    return df_train, df_val, df_test


def run(
    raw_path: Path = RAW_PATH,
    out_dir: Path = OUT_DIR,
    seed: int = SEED,
) -> None:
    np.random.seed(seed)

    df = load_raw(raw_path)
    df = rename_columns(df)
    df = clean_target(df)
    df = clean_rate(df)
    df = fix_types(df)
    df = drop_columns(df)
    df = drop_duplicates(df)
    df = handle_missing(df)
    df = remove_outliers(df)

    redundant = analyze_correlations(df, out_dir)
    if redundant:
        log.info("Удаляем избыточные признаки: %s", redundant)
        df = df.drop(columns=[c for c in redundant if c in df.columns])

    train, val, test = split_data(df, random_state=seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    val.to_csv(out_dir / "val.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    log.info("Сохранено в %s (seed=%d)", out_dir, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Zomato dataset")
    parser.add_argument("--raw", type=Path, default=RAW_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(raw_path=args.raw, out_dir=args.out, seed=args.seed)
