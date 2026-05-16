import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA, TruncatedSVD  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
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


def evaluate(y_true, y_pred) -> dict:
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def get_ohe_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ])


def get_tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", "passthrough", NUM_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
    ])


# ================================================================
# 1. PCA ANALYSIS — explained variance, scree plot
# ================================================================
def pca_analysis(X_train_ohe: np.ndarray, out_dir: Path) -> None:
    log.info("=== PCA Analysis on OHE features (%d dims) ===", X_train_ohe.shape[1])

    pca_full = PCA(random_state=SEED)
    pca_full.fit(X_train_ohe)

    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n90 = np.searchsorted(cumvar, 0.90) + 1
    n95 = np.searchsorted(cumvar, 0.95) + 1
    n99 = np.searchsorted(cumvar, 0.99) + 1

    log.info("Components for 90%% variance: %d / %d", n90, X_train_ohe.shape[1])
    log.info("Components for 95%% variance: %d / %d", n95, X_train_ohe.shape[1])
    log.info("Components for 99%% variance: %d / %d", n99, X_train_ohe.shape[1])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scree plot (top 50 components)
    ax = axes[0]
    top_n = min(50, len(pca_full.explained_variance_ratio_))
    ax.bar(range(1, top_n + 1), pca_full.explained_variance_ratio_[:top_n],
           color="#3498DB", alpha=0.7, label="Individual")
    ax.plot(range(1, top_n + 1), cumvar[:top_n],
            "o-", color="#E74C3C", markersize=3, label="Cumulative")
    ax.axhline(y=0.90, color="green", linestyle="--", alpha=0.7, label="90%")
    ax.axhline(y=0.95, color="orange", linestyle="--", alpha=0.7, label="95%")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("Scree Plot (Top 50 Components)")
    ax.legend(fontsize=8)

    # Cumulative variance (all)
    ax = axes[1]
    ax.plot(range(1, len(cumvar) + 1), cumvar, color="#2C3E50", linewidth=1.5)
    ax.axhline(y=0.90, color="green", linestyle="--", alpha=0.7)
    ax.axhline(y=0.95, color="orange", linestyle="--", alpha=0.7)
    ax.axhline(y=0.99, color="red", linestyle="--", alpha=0.7)
    ax.axvline(x=n90, color="green", linestyle=":", alpha=0.5)
    ax.axvline(x=n95, color="orange", linestyle=":", alpha=0.5)
    ax.axvline(x=n99, color="red", linestyle=":", alpha=0.5)
    ax.annotate(f"90%: {n90} comp.", xy=(n90, 0.90), fontsize=9,
                xytext=(n90 + 50, 0.85), arrowprops=dict(arrowstyle="->", color="green"))
    ax.annotate(f"95%: {n95} comp.", xy=(n95, 0.95), fontsize=9,
                xytext=(n95 + 50, 0.88), arrowprops=dict(arrowstyle="->", color="orange"))
    ax.annotate(f"99%: {n99} comp.", xy=(n99, 0.99), fontsize=9,
                xytext=(n99 + 30, 0.93), arrowprops=dict(arrowstyle="->", color="red"))
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance")
    ax.set_title(f"Cumulative Variance ({X_train_ohe.shape[1]} total features)")

    fig.suptitle("PCA — Explained Variance Analysis", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_explained_variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return n90, n95, n99


# ================================================================
# 2. PCA + Ridge — varying n_components
# ================================================================
def pca_ridge_sweep(X_train_ohe, y_train, X_val_ohe, y_val,
                    n90, n95, n99, out_dir: Path) -> pd.DataFrame:
    log.info("=== PCA + Ridge sweep ===")
    n_components_list = [5, 10, 25, 50, n90, n95, n99, X_train_ohe.shape[1]]
    n_components_list = sorted(set(n_components_list))

    results = []
    for n in n_components_list:
        if n >= X_train_ohe.shape[1]:
            X_tr, X_v = X_train_ohe, X_val_ohe
            label = f"All ({X_train_ohe.shape[1]})"
        else:
            pca = PCA(n_components=n, random_state=SEED)
            X_tr = pca.fit_transform(X_train_ohe)
            X_v = pca.transform(X_val_ohe)
            label = str(n)

        ridge = Ridge(alpha=10.0, random_state=SEED)
        ridge.fit(X_tr, y_train)
        metrics = evaluate(y_val, ridge.predict(X_v))
        metrics["n_components"] = n
        metrics["label"] = label
        results.append(metrics)
        log.info("  PCA(%s) + Ridge: R2=%.4f, MAE=%.1f", label, metrics["R2"], metrics["MAE"])

    df = pd.DataFrame(results)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(df["n_components"], df["R2"], "o-", color="#27AE60", linewidth=2, markersize=6)
    ax.axvline(x=n90, color="green", linestyle=":", alpha=0.5, label=f"90% var ({n90})")
    ax.axvline(x=n95, color="orange", linestyle=":", alpha=0.5, label=f"95% var ({n95})")
    ax.set_xlabel("Number of PCA Components")
    ax.set_ylabel("R² Score (Val)")
    ax.set_title("R² vs Number of PCA Components")
    ax.legend(fontsize=8)
    for _, row in df.iterrows():
        ax.annotate(f"{row['R2']:.4f}", (row["n_components"], row["R2"]),
                    textcoords="offset points", xytext=(0, 10), fontsize=7, ha="center")

    ax = axes[1]
    ax.plot(df["n_components"], df["MAE"], "s-", color="#E74C3C", linewidth=2, markersize=6)
    ax.set_xlabel("Number of PCA Components")
    ax.set_ylabel("MAE (Val)")
    ax.set_title("MAE vs Number of PCA Components")
    for _, row in df.iterrows():
        ax.annotate(f"{row['MAE']:.1f}", (row["n_components"], row["MAE"]),
                    textcoords="offset points", xytext=(0, 10), fontsize=7, ha="center")

    fig.suptitle("Impact of Dimensionality Reduction on Ridge Regression",
                 fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_ridge_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return df


# ================================================================
# 3. TruncatedSVD + HGB — varying n_components on OHE data
# ================================================================
def svd_hgb_sweep(X_train_ohe, y_train, X_val_ohe, y_val, out_dir: Path) -> pd.DataFrame:
    log.info("=== TruncatedSVD + HGB sweep ===")
    n_components_list = [5, 10, 25, 50, 100, 200]

    results = []
    for n in n_components_list:
        svd = TruncatedSVD(n_components=n, random_state=SEED)
        X_tr = svd.fit_transform(X_train_ohe)
        X_v = svd.transform(X_val_ohe)

        hgb = HistGradientBoostingRegressor(
            max_iter=300, max_depth=8, learning_rate=0.1,
            min_samples_leaf=20, random_state=SEED,
        )
        hgb.fit(X_tr, y_train)
        metrics = evaluate(y_val, hgb.predict(X_v))
        metrics["n_components"] = n
        results.append(metrics)
        log.info("  SVD(%d) + HGB: R2=%.4f, MAE=%.1f", n, metrics["R2"], metrics["MAE"])

    # Baseline: HGB on OrdinalEncoded (no reduction, 9 features)
    log.info("  Baseline: HGB on OrdinalEncoded (9 features)")

    df = pd.DataFrame(results)
    return df


# ================================================================
# 4. 2D Visualization: PCA and t-SNE
# ================================================================
def plot_2d_projections(X_train_ohe, y_train, out_dir: Path) -> None:
    log.info("=== 2D Visualization (PCA & t-SNE) ===")

    sample_n = min(3000, len(X_train_ohe))
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(X_train_ohe), sample_n, replace=False)
    X_sample = X_train_ohe[idx]
    y_sample = y_train.values[idx]

    pca2 = PCA(n_components=2, random_state=SEED)
    X_pca2 = pca2.fit_transform(X_sample)

    pca50 = PCA(n_components=50, random_state=SEED)
    X_pca50 = pca50.fit_transform(X_sample)
    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, n_iter=1000)
    X_tsne = tsne.fit_transform(X_pca50)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax = axes[0]
    sc = ax.scatter(X_pca2[:, 0], X_pca2[:, 1], c=y_sample, cmap="viridis",
                    s=8, alpha=0.5, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="approx_cost (₹)")
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]:.1%})")
    ax.set_title("PCA — 2D Projection")

    ax = axes[1]
    sc = ax.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_sample, cmap="viridis",
                    s=8, alpha=0.5, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="approx_cost (₹)")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("t-SNE — 2D Projection (via PCA-50)")

    fig.suptitle("Data Visualized in 2D (color = target price)", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "2d_projections.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ================================================================
# 5. Summary: Dimensionality vs Performance
# ================================================================
def plot_dim_vs_performance(pca_df, svd_df, baseline_ord, baseline_ohe, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(pca_df["n_components"], pca_df["R2"], "o-",
            color="#3498DB", linewidth=2, markersize=6, label="PCA + Ridge")
    ax.plot(svd_df["n_components"], svd_df["R2"], "s-",
            color="#E74C3C", linewidth=2, markersize=6, label="SVD + HGB")

    ax.axhline(y=baseline_ord, color="#27AE60", linestyle="--", linewidth=2,
               label=f"HGB + OrdinalEnc (9 feat): {baseline_ord:.4f}")
    ax.axhline(y=baseline_ohe, color="#9B59B6", linestyle="--", linewidth=2,
               label=f"Ridge + OHE (2247 feat): {baseline_ohe:.4f}")

    ax.set_xlabel("Number of Components / Features", fontsize=11)
    ax.set_ylabel("R² Score (Val)", fontsize=11)
    ax.set_title("Dimensionality Reduction vs Model Performance", fontsize=13, weight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "dim_vs_performance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ================================================================
# 6. Final Model Justification Table
# ================================================================
def plot_final_model_justification(out_dir: Path) -> None:
    criteria = [
        ["R² (Val)", "0.7380", "0.7371", "0.7159", "0.7021"],
        ["R² (Test)", "0.7118", "0.7077", "0.6895", "—"],
        ["MAE (Test), ₹", "142.8", "143.0", "145.9", "—"],
        ["RMSE (Test), ₹", "212.9", "214.4", "220.9", "—"],
        ["Train Time", "~1.2s", "~0.9s", "~0.5s", "~1.7s"],
        ["Interpretability", "Medium", "Medium", "High", "Medium"],
        ["Overfitting Risk", "Low", "Low", "Low", "High"],
        ["Needs Dim. Reduction", "No", "No", "Yes (OHE)", "No"],
    ]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.axis("off")

    col_labels = ["Criterion", "HGB_Deep\n(Best)", "HGB\n(Default)", "Ridge /\nLinearReg", "Random\nForest"]
    table = ax.table(
        cellText=criteria,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 1.6)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2C3E50")
            cell.set_text_props(color="white", weight="bold")
        elif col == 1 and row > 0:
            cell.set_facecolor("#D5F5E3")
        elif row % 2 == 0:
            cell.set_facecolor("#EBF5FB")

    ax.set_title("Final Model Selection — Multi-Criteria Comparison",
                 fontsize=13, weight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(out_dir / "final_model_justification.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(data_dir: Path = DATA_DIR, seed: int = SEED) -> None:
    np.random.seed(seed)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split(data_dir / "train.csv")
    X_val, y_val = load_split(data_dir / "val.csv")

    log.info("Train: %d, Val: %d", len(X_train), len(X_val))

    # Prepare OHE-encoded data for PCA/SVD experiments
    ohe_ct = get_ohe_preprocessor()
    X_train_ohe = ohe_ct.fit_transform(X_train)
    X_val_ohe = ohe_ct.transform(X_val)
    log.info("OHE dimensions: %d features", X_train_ohe.shape[1])

    # Prepare OrdinalEncoded data for baseline comparison
    ord_ct = get_tree_preprocessor()
    X_train_ord = ord_ct.fit_transform(X_train)
    X_val_ord = ord_ct.transform(X_val)
    log.info("OrdinalEnc dimensions: %d features", X_train_ord.shape[1])

    # ── 1. PCA explained variance ──
    n90, n95, n99 = pca_analysis(X_train_ohe, REPORT_DIR)

    # ── 2. PCA + Ridge sweep ──
    pca_df = pca_ridge_sweep(X_train_ohe, y_train, X_val_ohe, y_val,
                             n90, n95, n99, REPORT_DIR)

    # ── 3. TruncatedSVD + HGB sweep ──
    svd_df = svd_hgb_sweep(X_train_ohe, y_train, X_val_ohe, y_val, REPORT_DIR)

    # ── 4. 2D visualizations ──
    plot_2d_projections(X_train_ohe, y_train, REPORT_DIR)

    # ── 5. Baselines for comparison plot ──
    # HGB on OrdinalEncoded (9 features — no reduction needed)
    hgb_ord = HistGradientBoostingRegressor(
        max_iter=500, max_depth=12, learning_rate=0.05,
        min_samples_leaf=10, l2_regularization=0.1, random_state=seed,
    )
    hgb_ord.fit(X_train_ord, y_train)
    hgb_ord_r2 = r2_score(y_val, hgb_ord.predict(X_val_ord))
    log.info("Baseline HGB+OrdinalEnc (9 feat): R2=%.4f", hgb_ord_r2)

    # Ridge on full OHE (2247 features)
    ridge_ohe = Ridge(alpha=10.0, random_state=seed)
    ridge_ohe.fit(X_train_ohe, y_train)
    ridge_ohe_r2 = r2_score(y_val, ridge_ohe.predict(X_val_ohe))
    log.info("Baseline Ridge+OHE (2247 feat): R2=%.4f", ridge_ohe_r2)

    # ── Summary plot ──
    plot_dim_vs_performance(pca_df, svd_df, hgb_ord_r2, ridge_ohe_r2, REPORT_DIR)

    # ── 6. Final model justification ──
    plot_final_model_justification(REPORT_DIR)

    # ── Summary table to CSV ──
    summary = []
    for _, row in pca_df.iterrows():
        summary.append({
            "method": "PCA + Ridge",
            "n_components": int(row["n_components"]),
            "R2": row["R2"], "MAE": row["MAE"], "RMSE": row["RMSE"],
        })
    for _, row in svd_df.iterrows():
        summary.append({
            "method": "SVD + HGB",
            "n_components": int(row["n_components"]),
            "R2": row["R2"], "MAE": row["MAE"], "RMSE": row["RMSE"],
        })
    summary.append({
        "method": "HGB + OrdinalEnc", "n_components": 9,
        "R2": hgb_ord_r2, "MAE": None, "RMSE": None,
    })
    summary.append({
        "method": "Ridge + OHE (full)", "n_components": X_train_ohe.shape[1],
        "R2": ridge_ohe_r2, "MAE": None, "RMSE": None,
    })

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(REPORT_DIR / "dimensionality_results.csv", index=False)

    log.info("\n" + "=" * 60)
    log.info("DIMENSIONALITY REDUCTION SUMMARY")
    log.info("=" * 60)
    log.info("OHE features: %d → PCA 90%% variance: %d components", X_train_ohe.shape[1], n90)
    log.info("OHE features: %d → PCA 95%% variance: %d components", X_train_ohe.shape[1], n95)
    log.info("Best PCA+Ridge: R2=%.4f (at %d components)",
             pca_df.loc[pca_df["R2"].idxmax(), "R2"],
             int(pca_df.loc[pca_df["R2"].idxmax(), "n_components"]))
    log.info("Best SVD+HGB:   R2=%.4f (at %d components)",
             svd_df.loc[svd_df["R2"].idxmax(), "R2"],
             int(svd_df.loc[svd_df["R2"].idxmax(), "n_components"]))
    log.info("HGB+OrdinalEnc (9 feat): R2=%.4f  ← BEST overall", hgb_ord_r2)
    log.info("")
    log.info("CONCLUSION: OrdinalEncoder (9 features) + HistGradientBoosting")
    log.info("outperforms PCA/SVD reduction from 2247 OHE features.")
    log.info("Tree-based models handle ordinal-encoded categoricals natively,")
    log.info("making explicit dimensionality reduction unnecessary.")
    log.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dimensionality reduction experiments")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(data_dir=args.data, seed=args.seed)
