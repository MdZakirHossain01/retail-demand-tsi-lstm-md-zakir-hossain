"""Command line: prepare, validate, train, evaluate, experiments, report."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import load_config, path
from .merge_sources import build_panel, load_panel
from .splits import assert_chronological, sequence_metadata
from .train import NAIVE, TABULAR, fit_lstm, fit_naive, fit_tabular, folds_for, run_name

MODELS = NAIVE + TABULAR + ("lstm",)


def prepare(cfg, _args) -> None:
    """Download the sources and build the panel."""
    from .data import download_all

    download_all(cfg)
    build_panel(cfg)
    print("panel written to", path(cfg, "processed") / "panel.npz")


def validate(cfg, _args) -> None:
    """Check the panel and the splits, then write tables 1 to 6."""
    from .reporting import data_tables

    ds = cfg["data"]
    panel = load_panel(cfg)
    n, t = panel["sales"].shape
    audit = pd.read_csv(path(cfg, "artifacts") / "manifests" / "feature_availability.csv")
    checks = {
        "series": n == ds["expected_products"] * ds["expected_stores"],
        "products": len(panel["labels_item"]) == ds["expected_products"],
        "stores": len(panel["labels_store"]) == ds["expected_stores"],
        "days": t == ds["recent_days"],
        "no_negative_sales": bool((panel["sales"] >= 0).all()),
        "no_missing_macro": bool(np.isfinite(panel["macro"]).all()),
        "no_future_snapshot": int(audit.rows_using_future_snapshot.sum()) == 0,
    }
    splits = folds_for(cfg, panel)
    for split in splits:
        assert_chronological(split)
    last = splits[-1]
    checks["split_boundaries_match_config"] = [
        str(panel["dates"][last[p][-1]]) for p in ("train", "val", "test")] == [
        str(cfg["split"][f"{k}_end"]) for k in ("train", "validation", "test")]
    series = np.arange(min(n, 200))
    example = sequence_metadata(panel, series, np.full(len(series), last["test"][0]),
                                cfg["forecast"]["history_window"])
    checks["target_after_last_input"] = bool((example.target_date > example.forecast_origin).all())
    example.to_csv(path(cfg, "artifacts") / "manifests" / "sequence_metadata_example.csv",
                   index=False)
    data_tables(cfg, panel)
    print(json.dumps(checks, indent=1))
    if not all(checks.values()):
        raise SystemExit("validation failed")


def done(cfg, model, regime, fold, seed) -> bool:
    name = f"{run_name(model, regime, fold, seed)}.json"
    return (path(cfg, "artifacts") / "metrics" / name).exists()


def run(cfg, panel, model, regime, fold, seed, force=False) -> None:
    if model in NAIVE:
        regime, seed = "no_macro", 0
    if done(cfg, model, regime, fold, seed) and not force:
        print("skip", run_name(model, regime, fold, seed))
        return
    if model in NAIVE:
        fit_naive(cfg, panel, model, fold)
    elif model == "lstm":
        fit_lstm(cfg, panel, regime, fold, seed)
    else:
        fit_tabular(cfg, panel, model, regime, fold, seed)


def train(cfg, args) -> None:
    """Train and test one model on one fold."""
    seed = cfg["training"]["seed"] if args.seed is None else args.seed
    run(cfg, load_panel(cfg), args.model, args.regime, args.fold or cfg["split"]["folds"],
        seed, args.force)


def plan(cfg) -> list[tuple]:
    """Every run behind the tables, latest fold first."""
    seed, folds = cfg["training"]["seed"], cfg["split"]["folds"]
    jobs = [(m, "no_macro", f, 0) for f in range(1, folds + 1) for m in NAIVE]
    for fold in [folds, *range(1, folds)]:
        jobs += [(m, r, fold, seed) for r in ("no_macro", "macro")
                 for m in ("lstm", "lightgbm", "lasso", "random_forest")]
        jobs.append(("lightgbm", "tsi_only", fold, seed))
    jobs.append(("lstm", "tsi_only", folds, seed))
    jobs += [("lstm", r, folds, s) for s in (seed + 1, seed + 2) for r in ("no_macro", "macro")]
    return jobs


def experiments(cfg, _args) -> None:
    """Run everything that is not finished yet."""
    panel = load_panel(cfg)
    for job in plan(cfg):
        run(cfg, panel, *job)


def evaluate(cfg, args) -> None:
    """Recompute test metrics from the saved predictions."""
    from .evaluate import metrics
    from .reporting import load_prediction, load_runs

    panel = load_panel(cfg)
    folds = folds_for(cfg, panel)
    names = ("rmse", "mae", "mape", "smape", "wape", "r2", "bias")
    for record in load_runs(cfg):
        if record["model"] != args.model:
            continue
        actual = panel["sales"][:, folds[record["fold"] - 1]["test"]]
        result = metrics(actual, load_prediction(cfg, record))
        print(f"{record['regime']:9s} fold {record['fold']} seed {record['seed']}: "
              + " ".join(f"{k}={result[k]:.4f}" for k in names))


def importance(cfg, panel) -> dict:
    """Permutation importance of the macro LightGBM model on the latest test days."""
    from .explain import permutation_importance

    file = path(cfg, "tables") / "permutation_importance.csv"
    if file.exists():
        stored = pd.read_csv(file)
        return dict(zip(stored.group, stored.rmse_increase))
    split = folds_for(cfg, panel)[-1]
    _, model, builder = fit_tabular(cfg, panel, "lightgbm", "macro", split["fold"],
                                    cfg["training"]["seed"], keep_model=True)
    result = permutation_importance(model, builder, panel, split["test"], "macro")
    pd.DataFrame({"group": list(result), "rmse_increase": list(result.values())}).to_csv(
        file, index=False, float_format="%.6g")
    return result


def report(cfg, _args) -> None:
    """Regenerate tables and figures from saved runs."""
    from .plots import data_figures, run_figures
    from .reporting import data_tables, run_tables

    panel = load_panel(cfg)
    data_tables(cfg, panel)
    run_tables(cfg, panel)
    data_figures(cfg, panel)
    run_figures(cfg, panel, importance(cfg, panel))
    print("tables and figures written")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="retail_demand_forecasting", description=__doc__)
    sub = parser.add_subparsers(required=True)

    def command(func):
        item = sub.add_parser(func.__name__, help=func.__doc__)
        item.add_argument("--config", default="configs/models.yaml")
        item.set_defaults(func=func)
        return item

    command(prepare)
    command(validate)
    one = command(train)
    one.add_argument("--model", choices=MODELS, default="lstm")
    one.add_argument("--regime", choices=("no_macro", "tsi_only", "macro"), default="macro")
    one.add_argument("--fold", type=int)
    one.add_argument("--seed", type=int)
    one.add_argument("--force", action="store_true")
    command(evaluate).add_argument("--model", choices=MODELS, default="lstm")
    command(experiments)
    command(report)
    args = parser.parse_args(argv)
    args.func(load_config(args.config), args)


if __name__ == "__main__":
    main()
