"""Figures. Each PNG gets a JSON sidecar saying what it was drawn from."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from .config import path  # noqa: E402
from .reporting import PAPER_RMSE, load_prediction, load_runs  # noqa: E402
from .train import folds_for  # noqa: E402

MODEL_ORDER = ["last_value", "seasonal_naive", "mean_28", "lasso", "lightgbm",
               "random_forest", "lstm"]


def save(cfg, fig, name: str, *, model: str, regime: str, source: str) -> None:
    out = path(cfg, "figures")
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    manifest = path(cfg, "artifacts") / "manifests" / "data_manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8"))
    info = {"figure": f"{name}.png",
            "dataset_versions": {r["file"]: r["sha256"][:16] for r in records},
            "cutoff_date": cfg["split"]["test_end"], "horizon_days": 1,
            "seed": cfg["training"]["seed"], "model": model, "feature_regime": regime,
            "source_artifact": source}
    (out / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")


def boxes(ax, items: dict, links: list[tuple]) -> None:
    for x, y, text in items.values():
        ax.add_patch(FancyBboxPatch((x, y), 2.6, 0.8, boxstyle="round,pad=0.05",
                                    facecolor="#e8eef7", edgecolor="#335"))
        ax.text(x + 1.3, y + 0.4, text, ha="center", va="center", fontsize=8)
    for a, b in links:
        ax.annotate("", xy=(items[b][0], items[b][1] + 0.4),
                    xytext=(items[a][0] + 2.6, items[a][1] + 0.4),
                    arrowprops={"arrowstyle": "->", "color": "#335"})
    ax.set_xlim(-0.2, max(x for x, _, _ in items.values()) + 2.8)
    ax.set_ylim(-0.3, max(y for _, y, _ in items.values()) + 1.1)
    ax.axis("off")


def data_figures(cfg: dict, panel: dict) -> None:
    """Figures 1 to 6."""
    dates = pd.to_datetime(panel["dates"])
    sales, price, priced = panel["sales"], panel["price"], panel["priced"]
    total = sales.sum(0)
    macro = dict(zip(panel["macro_names"], panel["macro"].T))
    source = "data/processed/panel.npz"

    fig, ax = plt.subplots(figsize=(10, 3.4))
    boxes(ax, {
        "sales": (0, 2.4, f"Sales (wide)\n{len(sales):,} series"),
        "cal": (0, 1.2, "Calendar, events, SNAP"),
        "mac": (0, 0, "ALFRED snapshots\nTSI, CPI, ICS, UNRATE"),
        "days": (3.4, 0.6, "Daily table\njoin on date"),
        "long": (6.8, 1.6, "Sales + calendar + price\njoin store, item, week"),
        "model": (10.2, 1.6, "Series x day panel\nlag and rolling features")},
        [("cal", "days"), ("mac", "days"), ("days", "long"), ("sales", "long"), ("long", "model")])
    save(cfg, fig, "figure_01_data_integration_workflow", model="none", regime="all",
         source="src/retail_demand_forecasting/merge_sources.py")

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(dates, total, lw=0.8, label="daily")
    ax.plot(dates, pd.Series(total).rolling(28).mean(), lw=2, label="28-day mean")
    ax.set_ylabel("units sold, all series")
    ax.legend()
    save(cfg, fig, "figure_02_aggregate_sales_trend", model="none", regime="all", source=source)

    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(dates, pd.Series(total).rolling(28, min_periods=1).mean(), color="#1f4e79")
    ax.set_ylabel("sales, 28-day mean", color="#1f4e79")
    other = ax.twinx()
    other.step(dates, macro["tsi"], where="post", color="#c0504d")
    other.set_ylabel("Freight TSI as published then", color="#c0504d")
    save(cfg, fig, "figure_03_tsi_and_sales_trend", model="none", regime="tsi_only",
         source=source)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, key, title in zip(axes, (dates.day_of_week, dates.month), ("weekday", "month")):
        mean = pd.Series(total).groupby(np.asarray(key)).mean()
        ax.bar(mean.index, mean.values)
        ax.set_title(f"mean daily units by {title}")
    save(cfg, fig, "figure_04_calendar_seasonality", model="none", regime="all", source=source)

    # price relative to the item's own median, against sales relative to its own mean
    rng = np.random.default_rng(cfg["training"]["seed"])
    chosen = rng.choice(len(sales), min(3000, len(sales)), replace=False)
    seen = np.where(priced[chosen], price[chosen], np.nan)
    with np.errstate(invalid="ignore"):
        relative_price = seen / np.nanmedian(seen, axis=1, keepdims=True)
    relative_sales = sales[chosen] / np.maximum(sales[chosen].mean(1, keepdims=True), 1e-6)
    keep = np.isfinite(relative_price) & (relative_price > 0.5) & (relative_price < 1.5)
    bins = np.linspace(0.5, 1.5, 21)
    which = np.digitize(relative_price[keep], bins)
    grouped = pd.Series(relative_sales[keep]).groupby(which)
    mean = grouped.mean()[grouped.size() >= min(500, grouped.size().max())]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(bins[mean.index - 1] + 0.025, mean.values, marker="o")
    ax.set_xlabel("price / item median price")
    ax.set_ylabel("sales / series mean sales")
    ax.set_title("Association only, not a price elasticity")
    save(cfg, fig, "figure_05_price_demand_relationship", model="none", regime="all",
         source=source + ", up to 3,000 sampled series")

    series = pd.Series(sales[int(np.argmax(sales.sum(1)))])
    window = slice(-120, None)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(dates[window], series[window], lw=0.8, label="sales")
    ax.plot(dates[window], series.shift(7)[window], lw=0.8, label="lag 7")
    for days in (7, 28):
        ax.plot(dates[window], series.shift(1).rolling(days).mean()[window],
                label=f"{days}-day mean of earlier days")
    ax.legend(ncol=4, fontsize=8)
    save(cfg, fig, "figure_06_lag_rolling_features", model="none", regime="all",
         source=source + ", highest-volume series")


def run_figures(cfg: dict, panel: dict, importance: dict) -> None:
    """Figures 7 to 14."""
    runs = load_runs(cfg)
    seed, split = cfg["training"]["seed"], folds_for(cfg, panel)[-1]
    fold = split["fold"]

    def pick(model, regime, at=fold):
        return next(r for r in runs if (r["model"], r["regime"], r["fold"]) ==
                    (model, regime, at) and r["seed"] in (seed, 0))

    main = pick("lstm", "macro")
    config = main["params"]
    hidden = config["hidden_dims"]
    fig, ax = plt.subplots(figsize=(11, 1.9))
    boxes(ax, {
        "in": (0, 0, f"{cfg['forecast']['history_window']} days x {main['step_features']} "
                     "features\n+ identifier embeddings"),
        "l1": (3.3, 0, f"LSTM {hidden[0]}\ndropout {config['dropout']}"),
        "l2": (6.6, 0, f"LSTM {hidden[1]}\ndropout {config['dropout']}"),
        "out": (9.9, 0, "Linear, 1 output\nnext-day units")},
        [("in", "l1"), ("l1", "l2"), ("l2", "out")])
    save(cfg, fig, "figure_07_lstm_architecture", model="lstm", regime="macro",
         source="artifacts/metrics/lstm__macro")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, regime in zip(axes, ("no_macro", "macro")):
        history = pd.DataFrame(pick("lstm", regime)["history"])
        ax.plot(history.epoch, history.train_rmse, marker="o", label="train (sampled rows)")
        ax.plot(history.epoch, history.val_rmse, marker="o", label="validation")
        ax.set_title(regime)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("RMSE")
    axes[0].legend()
    save(cfg, fig, "figure_08_training_validation_loss", model="lstm", regime="no_macro, macro",
         source=f"artifacts/metrics/lstm__*__fold{fold}__seed{seed}.json")

    pred = load_prediction(cfg, main)
    actual = panel["sales"][:, split["test"]]
    dates = pd.to_datetime(panel["dates"][split["test"]])
    order = np.argsort(panel["sales"][:, split["train"]].sum(1))[::-1]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(dates, actual.sum(0), label="actual")
    axes[0].plot(dates, pred.sum(0), label="forecast")
    axes[0].set_title("all series summed (one step ahead)")
    for ax, series in zip(axes[1:], (order[0], order[len(order) // 10])):
        ax.plot(dates, actual[series])
        ax.plot(dates, pred[series])
        ax.set_title(f"{panel['labels_item'][panel['static'][series, 0]]} at "
                     f"{panel['labels_store'][panel['static'][series, 1]]}")
    axes[0].legend()
    save(cfg, fig, "figure_09_actual_vs_predicted", model="lstm", regime="macro",
         source="artifacts/predictions/lstm__macro")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    axes[0].hist(np.clip((pred - actual).ravel(), -8, 8), bins=81)
    axes[0].set_yscale("log")
    axes[0].set_title("forecast minus actual (clipped at 8)")
    axes[1].hexbin(pred.ravel(), actual.ravel(), gridsize=60, bins="log", extent=(0, 30, 0, 30))
    axes[1].set_xlabel("forecast")
    axes[1].set_ylabel("actual")
    save(cfg, fig, "figure_10_residual_distribution", model="lstm", regime="macro",
         source="artifacts/predictions/lstm__macro")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    width = 0.38
    for offset, regime in ((-width / 2, "no_macro"), (width / 2, "macro")):
        values = [pick(m, regime if m in PAPER_RMSE else "no_macro")["test"]["rmse"]
                  for m in MODEL_ORDER]
        axes[0].bar(np.arange(len(MODEL_ORDER)) + offset, values, width, label=regime)
        axes[1].bar(np.arange(4) + offset,
                    [PAPER_RMSE[m][regime == "macro"] for m in PAPER_RMSE], width)
    axes[0].set_xticks(range(len(MODEL_ORDER)), MODEL_ORDER, rotation=35, ha="right")
    axes[1].set_xticks(range(4), list(PAPER_RMSE), rotation=35, ha="right")
    axes[0].set_title("recomputed test RMSE (naive rows use no macro)")
    axes[1].set_title("article Table 1 (conditions not stated)")
    axes[0].legend()
    save(cfg, fig, "figure_11_rmse_model_comparison", model="all", regime="no_macro, macro",
         source="tables/table_09_test_metrics.csv, table_12_paper_vs_recomputed.csv")

    errors = pd.read_csv(path(cfg, "tables") / "table_10_error_by_store_state_product.csv")
    chosen = errors[(errors.model == "lstm") & (errors.regime == "macro")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, level in zip(axes, ("store", "state", "category")):
        part = chosen[chosen.level == level]
        ax.bar(part.key.astype(str), part.rmse)
        ax.set_title(f"test RMSE by {level}")
        ax.tick_params(axis="x", rotation=60)
    save(cfg, fig, "figure_12_error_by_store_state", model="lstm", regime="macro",
         source="tables/table_10_error_by_store_state_product.csv")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    folds = list(range(1, cfg["split"]["folds"] + 1))
    for model, color in zip(("mean_28", "lasso", "lightgbm", "random_forest", "lstm"),
                            ("#999999", "#1f77b4", "#2ca02c", "#9467bd", "#d62728")):
        for regime, style in (("no_macro", "--"), ("macro", "-")):
            if model == "mean_28" and regime == "macro":
                continue
            values = [pick(model, regime, k)["test"]["rmse"] for k in folds]
            ax.plot(folds, values, style, color=color, marker="o", label=f"{model} {regime}")
    ax.set_xticks(folds)
    ax.set_xlabel("rolling-origin fold (later to the right)")
    ax.set_ylabel("test RMSE")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    save(cfg, fig, "figure_13_rolling_origin_performance", model="all",
         regime="no_macro, macro", source="tables/table_13_rolling_origin_metrics.csv")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    groups = sorted(importance, key=importance.get)
    ax.barh(groups, [importance[g] for g in groups])
    ax.set_xlabel("rise in test RMSE when the group is shuffled")
    save(cfg, fig, "figure_14_feature_permutation_or_ablation", model="lightgbm",
         regime="macro", source=f"tables/permutation_importance.csv, fold {fold}")
