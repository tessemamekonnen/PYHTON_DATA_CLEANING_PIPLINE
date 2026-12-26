"""
Mexico Real Estate: Does Size or Location Drive Price?
======================================================

End-to-end analysis: load, clean, explore, answer, report.

Research questions
  Main: Are property prices in Mexico more influenced by size or by location?
  RQ1.  How are property prices and sizes distributed?
  RQ2.  How do prices differ by property type and by state?
  RQ3.  How strong is the area-price relationship (nationally, by state, by type)?
  RQ4.  How does price per m2 vary by state and type, and with property size?
  RQ5.  How much price variation is explained by size, by location, and by both?

Usage
  python mexico_housing_analysis.py --data-dir data --out-dir outputs
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

MXN_PER_USD = 19      # fixed conversion rate used for file 2
MIN_GROUP_SIZE = 30   # smallest group that gets its own statistic
COLUMNS = ["property_type", "state", "lat", "lon", "area_m2", "price_usd"]


# 1. DATA PREPARATION: Standardize three CSV layouts and remove incomplete records.
# Outcome: one dataset with comparable USD prices, locations, and price per m2.
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Bring any of the three source layouts to one tidy schema."""
    df = raw.copy()
    if "price_mxn" in df:
        df["price_usd"] = df["price_mxn"] / MXN_PER_USD
    if "lat-lon" in df:
        df[["lat", "lon"]] = df["lat-lon"].str.split(",", expand=True).astype(float)
    if "place_with_parent_names" in df:
        df["state"] = df["place_with_parent_names"].str.split("|").str[2]
    if not pd.api.types.is_numeric_dtype(df["price_usd"]):
        df["price_usd"] = df["price_usd"].str.replace(r"[$,]", "", regex=True).astype(float)
    return df[COLUMNS].dropna()


def load_data(data_dir: Path) -> pd.DataFrame:
    files = [data_dir / f"mexico-real-estate-{i}.csv" for i in (1, 2, 3)]
    df = pd.concat([clean(pd.read_csv(f)) for f in files], ignore_index=True)
    return df.assign(price_per_m2=df["price_usd"] / df["area_m2"])


# 2. SUMMARY ANALYSIS: Compare groups, correlations, and adjusted R-squared.
# Outcome: evidence of how size, state, and property type relate to prices.
def group_stats(df, by, value):
    """Count, mean and median of `value`, keeping only reasonably large groups."""
    stats = df.groupby(by)[value].agg(["count", "mean", "median"])
    return stats[stats["count"] >= MIN_GROUP_SIZE].sort_values("median", ascending=False)


def correlation_by(df, by):
    """Area-price correlation within each large-enough group."""
    r = {name: g["area_m2"].corr(g["price_usd"])
         for name, g in df.groupby(by) if len(g) >= MIN_GROUP_SIZE}
    return pd.Series(r, name="r", dtype=float).sort_values(ascending=False)


def r_squared(df, target, numeric=(), categorical=()):
    """Adjusted R-squared of a least-squares model with an intercept."""
    parts = [pd.Series(1.0, index=df.index, name="intercept")]
    parts += [df[c] for c in numeric]
    parts += [pd.get_dummies(df[c], drop_first=True, dtype=float) for c in categorical]
    X = pd.concat(parts, axis=1).to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=float)
    residuals = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1 - residuals.var() / y.var()
    return 1 - (1 - r2) * (len(y) - 1) / (len(y) - np.linalg.matrix_rank(X))


def compare_models(df):
    specs = {
        "Size only": (["area_m2"], []),
        "State only": ([], ["state"]),
        "Size + state": (["area_m2"], ["state"]),
        "Size + state + type": (["area_m2"], ["state", "property_type"]),
    }
    return pd.DataFrame({
        target: {name: r_squared(df, target, *spec) for name, spec in specs.items()}
        for target in ("price_usd", "price_per_m2")
    })


# 3. VISUALIZATION: Plot distributions, group differences, and size-price patterns.
# Outcome: four PNG figures showing the main trends and relationships.
def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_figures(df, out: Path):
    top_states = df["state"].value_counts().head(3).index

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["price_usd", "area_m2", "price_per_m2"]):
        sns.histplot(df[col], bins=30, ax=ax)
        ax.axvline(df[col].median(), color="red", ls="--", label="median")
        ax.legend()
    save(fig, out / "01_distributions.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.boxplot(df, x="price_usd", y="property_type", ax=axes[0])
    sns.boxplot(df[df["state"].isin(top_states)], x="price_usd", y="state", ax=axes[1])
    save(fig, out / "02_price_by_type_and_state.png")

    # Trim extremes for readability only; all statistics use the full data
    low, high = df["price_usd"].quantile([0.05, 0.90])
    trimmed = df[df["price_usd"].between(low, high)
                 & (df["area_m2"] < df["area_m2"].quantile(0.90))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, state in zip(axes, top_states):
        sns.regplot(data=trimmed[trimmed["state"] == state], x="area_m2", y="price_usd",
                    scatter_kws={"alpha": 0.4}, line_kws={"color": "red"}, ax=ax)
        ax.set_title(state)
    save(fig, out / "03_size_vs_price_top_states.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.heatmap(df[["area_m2", "price_usd", "price_per_m2", "lat", "lon"]].corr(),
                annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0])
    sns.scatterplot(df, x="area_m2", y="price_per_m2", alpha=0.4, ax=axes[1])
    save(fig, out / "04_correlations_and_unit_price.png")


# 4. REPORTING: Summarize research questions and compare explanatory models.
# Outcome: a Markdown report identifying whether size or state explains more variation.
def build_report(df):
    models = compare_models(df)
    size, location = models.loc[["Size only", "State only"], "price_usd"]
    winner = "size" if size > location else "location (state)"
    sections = {
        "RQ1. Distributions": df[["price_usd", "area_m2"]].describe(),
        "RQ2. Price by property type": group_stats(df, "property_type", "price_usd"),
        "RQ2. Price by state": group_stats(df, "state", "price_usd"),
        "RQ3. Area-price correlation, national":
            f"r = {df['area_m2'].corr(df['price_usd']):.3f}",
        "RQ3. Correlation by property type": correlation_by(df, "property_type"),
        "RQ3. Correlation by state": correlation_by(df, "state"),
        "RQ4. Price per m2 by state": group_stats(df, "state", "price_per_m2"),
        "RQ4. Price per m2 by property type": group_stats(df, "property_type", "price_per_m2"),
        "RQ4. Price per m2 by state and type":
            group_stats(df, ["state", "property_type"], "price_per_m2"),
        "RQ4. Correlation of area with price per m2":
            f"r = {df['area_m2'].corr(df['price_per_m2']):.3f}",
        "RQ5. Variation explained (adjusted R-squared)": models,
        "Answer to the main question":
            f"For total price, {winner} explains more variation "
            f"(size {size:.1%} vs state {location:.1%}).",
    }
    body = "\n\n".join(
        f"## {title}\n\n```\n{result if isinstance(result, str) else result.round(3).to_string()}\n```"
        for title, result in sections.items())
    return f"# Results ({len(df):,} listings)\n\n{body}\n"


# 5. EXECUTION: Run the workflow and save cleaned data, figures, and findings.
# Outcome: clean_listings.csv, four charts, and results.md in the output folder.
def main():
    parser = argparse.ArgumentParser(description="Mexico real estate analysis")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = load_data(args.data_dir)
    df.to_csv(args.out_dir / "clean_listings.csv", index=False)
    make_figures(df, args.out_dir)
    report = build_report(df)
    (args.out_dir / "results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
