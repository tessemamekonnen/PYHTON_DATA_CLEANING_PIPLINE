"""
Buenos Aires Apartment Prices: Predicting Price from Size and Location
======================================================================

End-to-end pipeline: load, clean, explore, model, evaluate, report.

Research questions
  Main: How accurately can apartment prices in Capital Federal (under USD 400,000)
        be predicted from size and location?
  RQ1.  What do the cleaned data look like, and how complete is the raw data?
  RQ2.  How much better than a mean-price baseline is a size-only model?
  RQ3.  Does adding location (coordinates, neighborhood) improve predictions?
  RQ4.  Do Ridge or Lasso penalties improve on plain linear regression?
  RQ5.  Which features are most strongly associated with price?

Usage
  python buenos_aires_price_prediction.py --data-dir data --out-dir outputs
"""
# Setup: import libraries and define settings.
# Outcome: tools and constants ready to use.
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "price_aprox_usd"
SIZE = "surface_covered_in_m2"
NUMERIC = [SIZE, "lat", "lon"]
FEATURES = NUMERIC + ["neighborhood"]
MAX_PRICE = 400_000
SEED = 42


# ---------- 1. Load and clean ----------
# Read the CSVs, filter to mid-sized Capital Federal apartments, build features.
# Outcome: a clean table with fewer rows than the raw data.
def load_raw(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.glob("buenos-aires-real-estate-*.csv"))
    if not files:
        raise FileNotFoundError(f"No Buenos Aires CSV files found in {data_dir}")
    return pd.concat(map(pd.read_csv, files), ignore_index=True)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[raw["place_with_parent_names"].str.contains("Capital Federal", na=False)
             & (raw["property_type"] == "apartment")
             & (raw[TARGET] < MAX_PRICE)]
    # Remove the smallest and largest 10% of apartments by covered area
    df = df[df[SIZE].between(*df[SIZE].quantile([0.1, 0.9]))].copy()
    df[["lat", "lon"]] = df["lat-lon"].str.split(",", expand=True).astype(float)
    df["neighborhood"] = df["place_with_parent_names"].str.split("|").str[3]
    df["neighborhood"] = df["neighborhood"].replace("", np.nan)
    # Selecting columns also excludes price-derived fields, which would leak the target
    return df[[TARGET] + FEATURES].dropna()


# ---------- 2. Modelling ----------
# Compare a baseline, linear, Ridge and Lasso models; pick the simplest near-best one.
# Outcome: error scores per model and a champion.
def build_model(estimator, features):
    """Preprocessing inside the pipeline, so it is fitted on training folds only."""
    numeric = [f for f in features if f in NUMERIC]
    steps = [("num", StandardScaler(), numeric)]
    if "neighborhood" in features:
        steps.append(("cat", OneHotEncoder(handle_unknown="ignore"), ["neighborhood"]))
    return make_pipeline(ColumnTransformer(steps), estimator)


def candidates():
    """Name -> (estimator, features), listed from simplest to most complex."""
    return {
        "Baseline (mean price)": (DummyRegressor(), [SIZE]),
        "Linear, size only": (LinearRegression(), [SIZE]),
        "Linear, size + location": (LinearRegression(), FEATURES),
        "Ridge, size + location": (RidgeCV(alphas=np.logspace(-2, 4, 100)), FEATURES),
        "Lasso, size + location": (LassoCV(alphas=np.logspace(-2, 3, 100),
                                           max_iter=50_000), FEATURES),
    }


def evaluate(X_train, X_test, y_train, y_test):
    rows, models = {}, {}
    for name, (estimator, features) in candidates().items():
        model = build_model(estimator, features)
        cv = -cross_val_score(model, X_train, y_train, cv=5,
                              scoring="neg_root_mean_squared_error").mean()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows[name] = {
            "cv_rmse": cv,
            "train_rmse": root_mean_squared_error(y_train, model.predict(X_train)),
            "test_rmse": root_mean_squared_error(y_test, pred),
            "test_mae": mean_absolute_error(y_test, pred),
            "test_r2": r2_score(y_test, pred),
        }
        models[name] = model
    return pd.DataFrame(rows).T, models


def pick_champion(results):
    """Simplest model within 1% of the best cross-validated error (test set unused)."""
    close = results["cv_rmse"] <= results["cv_rmse"].min() * 1.01
    return results.index[close][0]


def coefficients(model):
    names = model[0].get_feature_names_out()
    names = [n.split("__")[1] for n in names]
    return pd.Series(model[-1].coef_, index=names, name="coefficient_usd")


# ---------- 3. Visualisation ----------
# Chart missing values, data patterns, model errors and top coefficients.
# Outcome: four PNG files.
def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_data(raw, df, out: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    raw.isna().mean().mul(100).sort_values().plot.barh(ax=ax)
    ax.set(title="Missing values in raw data", xlabel="Percent")
    save(fig, out / "01_missing_values.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(df[TARGET], bins=30, ax=axes[0])
    sns.scatterplot(df, x=SIZE, y=TARGET, alpha=0.3, ax=axes[1])
    sns.heatmap(df[[TARGET] + NUMERIC].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1, ax=axes[2])
    save(fig, out / "02_exploration.png")


def plot_model(model, name, X_test, y_test, out: Path):
    pred = model.predict(X_test[FEATURES])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, pred, alpha=0.4)
    axes[0].axline((y_test.mean(), y_test.mean()), slope=1, color="red", ls="--")
    axes[0].set(title=f"{name}: predicted vs actual", xlabel="Actual (USD)",
                ylabel="Predicted (USD)")
    axes[1].scatter(pred, y_test - pred, alpha=0.4)
    axes[1].axhline(0, color="red", ls="--")
    axes[1].set(title="Residuals", xlabel="Predicted (USD)", ylabel="Actual - predicted")
    save(fig, out / "03_model_diagnostics.png")


def plot_coefficients(coefs, out: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    coefs.sort_values(key=abs).tail(10).plot.barh(ax=ax)
    ax.set(title="Ten largest Lasso coefficients", xlabel="USD")
    save(fig, out / "04_top_features.png")


# ---------- 4. Report ----------
# Run the whole pipeline and summarize the findings.
# Outcome: results.md and a printed report.
def main():
    parser = argparse.ArgumentParser(description="Buenos Aires price prediction")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    raw = load_raw(args.data_dir)
    df = clean(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=SEED)

    results, models = evaluate(X_train, X_test, y_train, y_test)
    champion = pick_champion(results)
    lasso = coefficients(models["Lasso, size + location"])

    plot_data(raw, df, args.out_dir)
    plot_model(models[champion], champion, X_test, y_test, args.out_dir)
    plot_coefficients(lasso, args.out_dir)

    improvement = 1 - (results.loc[champion, "test_rmse"]
                       / results.loc["Baseline (mean price)", "test_rmse"])
    report = "\n\n".join([
        f"# Results\n\nRaw rows: {len(raw):,} | Clean rows: {len(df):,}",
        f"## RQ1. Data summary\n\n```\n{df.describe().round(2).to_string()}\n```",
        f"## RQ2-RQ4. Model comparison\n\n```\n{results.round(3).to_string()}\n```",
        f"## RQ5. Ten largest Lasso coefficients\n\n```\n"
        f"{lasso.sort_values(key=abs, ascending=False).head(10).round(0).to_string()}\n```\n\n"
        f"Lasso set {(lasso == 0).sum()} of {len(lasso)} coefficients to zero. "
        "Numeric coefficients are per standard deviation.",
        f"## Main answer\n\nChampion: {champion}. Test RMSE USD "
        f"{results.loc[champion, 'test_rmse']:,.0f}, {improvement:.0%} below the baseline.",
    ])
    (args.out_dir / "results.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
