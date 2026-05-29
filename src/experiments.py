import argparse
import logging
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import (  # noqa: E402
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
REPORT_DIR = Path(__file__).resolve().parents[1] / "report" / "images"

TARGET = "approx_cost"
SEED = 42

NUM_FEATURES = ["online_order", "book_table", "rate", "votes"]
CAT_FEATURES = ["location", "rest_type", "cuisines", "listed_in_type", "listed_in_city"]
DROP_FEATURES = ["name", "dish_liked"]


def load_split(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    drop = [c for c in DROP_FEATURES if c in df.columns]
    X = df.drop(columns=[TARGET] + drop)
    y = df[TARGET]
    return X, y


def get_preprocessor_linear() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=50), CAT_FEATURES),
    ])


def get_preprocessor_tree() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
    ])


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def train_and_eval(name, pipe, X_train, y_train, X_val, y_val):
    log.info("Training %s ...", name)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    elapsed = time.time() - t0
    metrics = evaluate(y_val.values, pipe.predict(X_val))
    log.info("%s — val R2=%.4f, MAE=%.1f, RMSE=%.1f (%.1fs)",
             name, metrics["R2"], metrics["MAE"], metrics["RMSE"], elapsed)
    return metrics, elapsed


def plot_metrics_table(results_df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, len(results_df) * 0.5 + 1.5))
    ax.axis("off")

    display_df = results_df.copy()
    display_df["MAE"] = display_df["MAE"].map("{:.1f}".format)
    display_df["RMSE"] = display_df["RMSE"].map("{:.1f}".format)
    display_df["R2"] = display_df["R2"].map("{:.4f}".format)

    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        rowLabels=display_df.index,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#4472C4")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#D9E2F3")

    ax.set_title("Model Comparison — Validation Metrics", fontsize=13, weight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_table.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_bars(results_df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    colors = sns.color_palette("viridis", len(results_df))

    ax = axes[0]
    bars = ax.barh(results_df.index, results_df["R2"], color=colors)
    ax.set_xlabel("R² Score")
    ax.set_title("R² (higher is better)")
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, results_df["R2"]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8)

    ax = axes[1]
    bars = ax.barh(results_df.index, results_df["MAE"], color=colors)
    ax.set_xlabel("MAE (₹)")
    ax.set_title("MAE (lower is better)")
    for bar, val in zip(bars, results_df["MAE"]):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", fontsize=8)

    ax = axes[2]
    bars = ax.barh(results_df.index, results_df["RMSE"], color=colors)
    ax.set_xlabel("RMSE (₹)")
    ax.set_title("RMSE (lower is better)")
    for bar, val in zip(bars, results_df["RMSE"]):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", fontsize=8)

    fig.suptitle("Model Comparison — Validation Set", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_improvement(results_df: pd.DataFrame, baseline_r2: float, out_dir: Path) -> None:
    improvements = results_df["R2"] - baseline_r2
    improvements = improvements.sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#E74C3C" if v < 0 else "#27AE60" for v in improvements]
    bars = ax.barh(improvements.index, improvements.values, color=colors)

    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_xlabel("ΔR² vs Baseline (LinearRegression)")
    ax.set_title("Improvement over Baseline", fontsize=13, weight="bold")

    for bar, val in zip(bars, improvements.values):
        offset = 0.002 if val >= 0 else -0.002
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2,
                f"{val:+.4f}", va="center", ha=ha, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "improvement_over_baseline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_tuning_results(grid_searches: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, len(grid_searches), figsize=(5 * len(grid_searches), 5))
    if len(grid_searches) == 1:
        axes = [axes]

    for ax, (name, gs) in zip(axes, grid_searches.items()):
        results = pd.DataFrame(gs.cv_results_)
        results = results.sort_values("mean_test_score", ascending=False).head(8)

        params_str = [
            "\n".join(f"{k.split('__')[-1]}={v}" for k, v in p.items())
            for p in results["params"]
        ]

        ax.barh(range(len(results)), results["mean_test_score"],
                color=sns.color_palette("Blues_r", len(results)))
        ax.set_yticks(range(len(results)))
        ax.set_yticklabels(params_str, fontsize=7)
        ax.set_xlabel("CV R² Score")
        ax.set_title(f"{name} — Top Configs")
        ax.errorbar(
            results["mean_test_score"], range(len(results)),
            xerr=results["std_test_score"], fmt="none", color="black", capsize=3,
        )

    fig.suptitle("Hyperparameter Tuning Results", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "tuning_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_test_final(final_results: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    models = final_results.index.tolist()
    x = np.arange(len(models))

    ax = axes[0]
    bars = ax.bar(x, final_results["R2"], color="#27AE60", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("R²")
    ax.set_title("R² on Test Set")
    ax.set_ylim(0, 1)
    for bar, val in zip(bars, final_results["R2"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                f"{val:.4f}", ha="center", fontsize=8)

    ax = axes[1]
    bars = ax.bar(x, final_results["MAE"], color="#3498DB", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("MAE (₹)")
    ax.set_title("MAE on Test Set")
    for bar, val in zip(bars, final_results["MAE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1,
                f"{val:.1f}", ha="center", fontsize=8)

    ax = axes[2]
    bars = ax.bar(x, final_results["RMSE"], color="#E74C3C", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (₹)")
    ax.set_title("RMSE on Test Set")
    for bar, val in zip(bars, final_results["RMSE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1,
                f"{val:.1f}", ha="center", fontsize=8)

    fig.suptitle("Final Test Set Evaluation — Top Models", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "test_final_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(data_dir: Path = DATA_DIR, seed: int = SEED) -> None:
    np.random.seed(seed)

    X_train, y_train = load_split(data_dir / "train.csv")
    X_val, y_val = load_split(data_dir / "val.csv")
    X_test, y_test = load_split(data_dir / "test.csv")

    log.info("Train: %d, Val: %d, Test: %d", len(X_train), len(X_val), len(X_test))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}
    trained_pipes = {}

    # ================================================================
    # 1. BASELINE: LinearRegression
    # ================================================================
    log.info("\n" + "=" * 60)
    log.info("=== BASELINE: LinearRegression ===")
    baseline_pipe = Pipeline([
        ("preprocessor", get_preprocessor_linear()),
        ("model", LinearRegression()),
    ])
    metrics, _ = train_and_eval("LinearRegression", baseline_pipe, X_train, y_train, X_val, y_val)
    all_results["LinearRegression"] = metrics
    trained_pipes["LinearRegression"] = baseline_pipe

    # ================================================================
    # 2. INDIVIDUAL ADVANCED MODELS
    # ================================================================
    log.info("\n" + "=" * 60)
    log.info("=== INDIVIDUAL MODELS ===")

    # 2a. Ridge Regression
    ridge_pipe = Pipeline([
        ("preprocessor", get_preprocessor_linear()),
        ("model", Ridge(alpha=10.0, random_state=seed)),
    ])
    metrics, _ = train_and_eval("Ridge", ridge_pipe, X_train, y_train, X_val, y_val)
    all_results["Ridge"] = metrics
    trained_pipes["Ridge"] = ridge_pipe

    # 2b. Random Forest (with OrdinalEncoder — much faster for trees)
    rf_pipe = Pipeline([
        ("preprocessor", get_preprocessor_tree()),
        ("model", RandomForestRegressor(
            n_estimators=200, max_depth=20, min_samples_leaf=5,
            random_state=seed, n_jobs=-1,
        )),
    ])
    metrics, _ = train_and_eval("RandomForest", rf_pipe, X_train, y_train, X_val, y_val)
    all_results["RandomForest"] = metrics
    trained_pipes["RandomForest"] = rf_pipe

    # 2c. HistGradientBoosting (fast, handles categoricals natively)
    hgb_pipe = Pipeline([
        ("preprocessor", get_preprocessor_tree()),
        ("model", HistGradientBoostingRegressor(
            max_iter=300, max_depth=8, learning_rate=0.1,
            min_samples_leaf=20, random_state=seed,
        )),
    ])
    metrics, _ = train_and_eval("HistGradientBoosting", hgb_pipe, X_train, y_train, X_val, y_val)
    all_results["HistGradientBoosting"] = metrics
    trained_pipes["HistGradientBoosting"] = hgb_pipe

    # 2d. HistGradientBoosting with deeper trees
    hgb_deep_pipe = Pipeline([
        ("preprocessor", get_preprocessor_tree()),
        ("model", HistGradientBoostingRegressor(
            max_iter=500, max_depth=12, learning_rate=0.05,
            min_samples_leaf=10, l2_regularization=0.1,
            random_state=seed,
        )),
    ])
    metrics, _ = train_and_eval("HGB_Deep", hgb_deep_pipe, X_train, y_train, X_val, y_val)
    all_results["HGB_Deep"] = metrics
    trained_pipes["HGB_Deep"] = hgb_deep_pipe

    # ================================================================
    # 3. HYPERPARAMETER TUNING
    # ================================================================
    log.info("\n" + "=" * 60)
    log.info("=== HYPERPARAMETER TUNING ===")

    grid_searches = {}

    # Tune Ridge
    log.info("--- Tuning Ridge ---")
    ridge_gs = GridSearchCV(
        Pipeline([
            ("preprocessor", get_preprocessor_linear()),
            ("model", Ridge(random_state=seed)),
        ]),
        {"model__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]},
        cv=3, scoring="r2", n_jobs=-1,
    )
    ridge_gs.fit(X_train, y_train)
    grid_searches["Ridge"] = ridge_gs
    log.info("Ridge best: %s, CV R2=%.4f", ridge_gs.best_params_, ridge_gs.best_score_)
    metrics = evaluate(y_val.values, ridge_gs.best_estimator_.predict(X_val))
    all_results["Ridge_tuned"] = metrics
    trained_pipes["Ridge_tuned"] = ridge_gs.best_estimator_
    log.info("Ridge_tuned val: R2=%.4f, MAE=%.1f", metrics["R2"], metrics["MAE"])

    # Tune RandomForest
    log.info("--- Tuning RandomForest ---")
    rf_gs = GridSearchCV(
        Pipeline([
            ("preprocessor", get_preprocessor_tree()),
            ("model", RandomForestRegressor(random_state=seed, n_jobs=-1)),
        ]),
        {
            "model__n_estimators": [100, 300],
            "model__max_depth": [15, 25, None],
            "model__min_samples_leaf": [3, 5],
        },
        cv=3, scoring="r2", n_jobs=-1,
    )
    rf_gs.fit(X_train, y_train)
    grid_searches["RandomForest"] = rf_gs
    log.info("RF best: %s, CV R2=%.4f", rf_gs.best_params_, rf_gs.best_score_)
    metrics = evaluate(y_val.values, rf_gs.best_estimator_.predict(X_val))
    all_results["RF_tuned"] = metrics
    trained_pipes["RF_tuned"] = rf_gs.best_estimator_
    log.info("RF_tuned val: R2=%.4f, MAE=%.1f", metrics["R2"], metrics["MAE"])

    # Tune HistGradientBoosting
    log.info("--- Tuning HistGradientBoosting ---")
    hgb_gs = GridSearchCV(
        Pipeline([
            ("preprocessor", get_preprocessor_tree()),
            ("model", HistGradientBoostingRegressor(random_state=seed)),
        ]),
        {
            "model__max_iter": [300, 500],
            "model__max_depth": [6, 10, 14],
            "model__learning_rate": [0.05, 0.1],
            "model__min_samples_leaf": [10, 20],
        },
        cv=3, scoring="r2", n_jobs=-1,
    )
    hgb_gs.fit(X_train, y_train)
    grid_searches["HistGradientBoosting"] = hgb_gs
    log.info("HGB best: %s, CV R2=%.4f", hgb_gs.best_params_, hgb_gs.best_score_)
    metrics = evaluate(y_val.values, hgb_gs.best_estimator_.predict(X_val))
    all_results["HGB_tuned"] = metrics
    trained_pipes["HGB_tuned"] = hgb_gs.best_estimator_
    log.info("HGB_tuned val: R2=%.4f, MAE=%.1f", metrics["R2"], metrics["MAE"])

    # ================================================================
    # 4. ENSEMBLES
    # ================================================================
    log.info("\n" + "=" * 60)
    log.info("=== ENSEMBLES ===")

    # 4a. Voting Ensemble (RF + HGB + Ridge)
    voting_pipe = Pipeline([
        ("preprocessor", get_preprocessor_tree()),
        ("model", VotingRegressor([
            ("rf", RandomForestRegressor(
                n_estimators=300, max_depth=25, min_samples_leaf=3,
                random_state=seed, n_jobs=-1,
            )),
            ("hgb", HistGradientBoostingRegressor(
                max_iter=500, max_depth=10, learning_rate=0.05,
                min_samples_leaf=10, random_state=seed,
            )),
            ("ridge", Ridge(alpha=10.0)),
        ])),
    ])
    metrics, _ = train_and_eval("VotingEnsemble", voting_pipe, X_train, y_train, X_val, y_val)
    all_results["VotingEnsemble"] = metrics
    trained_pipes["VotingEnsemble"] = voting_pipe

    # 4b. Stacking Ensemble
    stacking_pipe = Pipeline([
        ("preprocessor", get_preprocessor_tree()),
        ("model", StackingRegressor(
            estimators=[
                ("rf", RandomForestRegressor(
                    n_estimators=200, max_depth=20, min_samples_leaf=5,
                    random_state=seed, n_jobs=-1,
                )),
                ("hgb", HistGradientBoostingRegressor(
                    max_iter=400, max_depth=10, learning_rate=0.05,
                    min_samples_leaf=10, random_state=seed,
                )),
                ("ridge", Ridge(alpha=10.0)),
            ],
            final_estimator=Ridge(alpha=1.0),
            cv=3,
            n_jobs=-1,
        )),
    ])
    metrics, _ = train_and_eval("StackingEnsemble", stacking_pipe, X_train, y_train, X_val, y_val)
    all_results["StackingEnsemble"] = metrics
    trained_pipes["StackingEnsemble"] = stacking_pipe

    # ================================================================
    # 5. RESULTS SUMMARY
    # ================================================================
    results_df = pd.DataFrame(all_results).T
    results_df = results_df.sort_values("R2", ascending=False)
    log.info("\n" + "=" * 60)
    log.info("=== VALIDATION RESULTS (sorted by R2) ===")
    log.info("\n%s", results_df.to_string())

    # --- Generate plots ---
    plot_metrics_table(results_df, REPORT_DIR)
    plot_metrics_bars(results_df, REPORT_DIR)
    plot_improvement(results_df, all_results["LinearRegression"]["R2"], REPORT_DIR)
    plot_tuning_results(grid_searches, REPORT_DIR)

    # --- Test evaluation for top 5 models ---
    log.info("\n" + "=" * 60)
    log.info("=== TEST SET EVALUATION (Top 5 Models) ===")
    top_models = results_df.head(5).index.tolist()
    test_results = {}
    for name in top_models:
        pipe = trained_pipes[name]
        metrics = evaluate(y_test.values, pipe.predict(X_test))
        test_results[name] = metrics
        log.info("%s (test) — R2=%.4f, MAE=%.1f, RMSE=%.1f",
                 name, metrics["R2"], metrics["MAE"], metrics["RMSE"])

    test_df = pd.DataFrame(test_results).T
    plot_test_final(test_df, REPORT_DIR)

    # --- Save best model ---
    best_name = results_df.index[0]
    best_pipe = trained_pipes[best_name]
    joblib.dump(best_pipe, MODEL_DIR / "best_model.pkl")
    log.info("\nBest model saved: %s (val R2=%.4f)", best_name, results_df.loc[best_name, "R2"])

    # --- Save results CSV ---
    results_df.to_csv(REPORT_DIR / "experiment_results.csv")
    test_df.to_csv(REPORT_DIR / "test_results.csv")

    # --- Final summary ---
    baseline_r2 = all_results["LinearRegression"]["R2"]
    best_r2 = results_df.iloc[0]["R2"]
    log.info("\n" + "=" * 60)
    log.info("FINAL SUMMARY")
    log.info("=" * 60)
    log.info("Baseline (LinearRegression) R2: %.4f", baseline_r2)
    log.info("Best model (%s) R2:             %.4f", best_name, best_r2)
    log.info("Improvement:                    +%.4f (+%.1f%% relative)",
             best_r2 - baseline_r2, 100 * (best_r2 - baseline_r2) / abs(baseline_r2))
    log.info("=" * 60)
    log.info("\nPlots saved to: %s", REPORT_DIR)
    log.info("Files: metrics_table.png, metrics_comparison.png,")
    log.info("       improvement_over_baseline.png, tuning_results.png,")
    log.info("       test_final_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced model experiments")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(data_dir=args.data, seed=args.seed)
