"""Tables, all built from the manifests and the saved run files."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import path
from .evaluate import metrics
from .train import folds_for

# Table 1 of the article (RMSE), without and with macro variables
PAPER_RMSE = {"lasso": (3.50, 3.49), "lightgbm": (2.88, 2.84),
              "random_forest": (2.59, 2.50), "lstm": (1.34, 1.22)}
KEYS = ["model", "regime", "fold", "seed"]


def write(cfg: dict, name: str, frame: pd.DataFrame) -> None:
    frame.to_csv(path(cfg, "tables") / name, index=False, float_format="%.6g")


def load_runs(cfg: dict) -> list[dict]:
    files = sorted((path(cfg, "artifacts") / "metrics").glob("*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def load_prediction(cfg: dict, record: dict, part: str = "test") -> np.ndarray:
    name = "{model}__{regime}__fold{fold}__seed{seed}.npz".format(**record)
    with np.load(path(cfg, "artifacts") / "predictions" / name) as stored:
        return stored[part]


def metric_table(runs: list[dict], part: str) -> pd.DataFrame:
    return pd.DataFrame([
        {**{k: r[k] for k in KEYS}, "split": part, "from": r[f"{part}_dates"][0],
         "to": r[f"{part}_dates"][1], "horizon_days": 1, **r[part]} for r in runs])


def data_tables(cfg: dict, panel: dict) -> None:
    """Tables 1 to 6: provenance, schema, merge, coverage, availability, splits."""
    artifacts = path(cfg, "artifacts") / "manifests"
    manifest = json.loads((artifacts / "data_manifest.json").read_text(encoding="utf-8"))
    frame = pd.DataFrame(manifest)
    write(cfg, "table_01_data_provenance.csv",
          frame[["file", "url", "retrieved_utc", "bytes", "sha256", "vintage"]])
    schema = frame[["file", "rows", "column_count", "first_date", "last_date", "columns"]]
    write(cfg, "table_02_source_schema_and_ranges.csv",
          schema.assign(columns=schema["columns"].map(";".join)))
    write(cfg, "table_03_merge_audit.csv", pd.read_csv(artifacts / "merge_audit.csv"))

    static, sales = panel["static"], panel["sales"]
    coverage = []
    for code, store in enumerate(panel["labels_store"]):
        rows = static[:, 1] == code
        coverage.append({
            "store_id": store, "state": panel["labels_state"][static[rows, 4][0]],
            "products": int(rows.sum()), "days": sales.shape[1],
            "units_sold": float(sales[rows].sum()),
            "zero_sales_share": float((sales[rows] == 0).mean()),
            "priced_share": float(panel["priced"][rows].mean())})
    write(cfg, "table_04_product_store_coverage.csv", pd.DataFrame(coverage))
    write(cfg, "table_05_feature_availability_audit.csv",
          pd.read_csv(artifacts / "feature_availability.csv"))

    rows = []
    for split in folds_for(cfg, panel):
        for part in ("train", "val", "test"):
            days = split[part]
            rows.append({"fold": split["fold"], "partition": part,
                         "first_target": panel["dates"][days[0]],
                         "last_target": panel["dates"][days[-1]], "days": len(days),
                         "series": len(sales), "targets": len(days) * len(sales)})
    write(cfg, "table_06_split_summary.csv", pd.DataFrame(rows))


def paper_comparison(runs: list[dict], last_fold: int) -> pd.DataFrame:
    rows = []
    for model, values in PAPER_RMSE.items():
        for regime, paper in zip(("no_macro", "macro"), values):
            found = [r["test"]["rmse"] for r in runs
                     if (r["model"], r["regime"], r["fold"]) == (model, regime, last_fold)]
            rows.append({
                "model": model, "feature_regime": regime, "paper_rmse": paper,
                "recomputed_rmse": float(np.mean(found)) if found else np.nan,
                "split": f"fold {last_fold} test (latest 28 days)", "horizon": 1,
                "seed": f"{len(found)} seed(s), mean",
                "notes": "paper gives no split, horizon or LSTM settings; not a replication"})
    return pd.DataFrame(rows)


def macro_comparison(runs: list[dict]) -> pd.DataFrame:
    """RMSE by regime on identical targets; negative change means the macro inputs helped."""
    frame = metric_table(runs, "test")
    frame = frame[~frame.model.isin(["last_value", "seasonal_naive", "mean_28"])]
    wide = frame.pivot_table(index=["model", "fold", "seed"], columns="regime", values="rmse")
    for regime in ("tsi_only", "macro"):
        if regime in wide:
            wide[f"{regime}_minus_no_macro"] = wide[regime] - wide["no_macro"]
    return wide.reset_index()


def rolling_table(runs: list[dict], seed: int) -> pd.DataFrame:
    frame = metric_table(runs, "test")
    frame = frame[frame.seed.isin([seed, 0])]
    grouped = frame.groupby(["model", "regime"])[["rmse", "mae", "wape", "bias"]]
    out = grouped.agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["folds"] = grouped.size()
    return out.reset_index()


def group_errors(cfg: dict, panel: dict, runs: list[dict]) -> pd.DataFrame:
    """Latest fold, one seed. Product rows are written for the macro LSTM only."""
    split = folds_for(cfg, panel)[-1]
    actual = panel["sales"][:, split["test"]]
    static = panel["static"]
    levels = {"store": (1, "store"), "state": (4, "state"), "category": (3, "category"),
              "department": (2, "dept"), "product": (0, "item")}
    rows = []
    for record in runs:
        if record["fold"] != split["fold"] or record["seed"] not in (0, cfg["training"]["seed"]):
            continue
        keys = {k: record[k] for k in KEYS}
        pred = load_prediction(cfg, record)
        for level, (column, label) in levels.items():
            codes = static[:, column]
            if level == "product":
                if (record["model"], record["regime"]) != ("lstm", "macro"):
                    continue
                square = np.bincount(codes, ((pred - actual) ** 2).sum(1))
                count = np.bincount(codes) * actual.shape[1]
                rows += [{**keys, "level": level, "key": key, "rmse": value}
                         for key, value in zip(panel["labels_item"], np.sqrt(square / count))]
                continue
            for code, key in enumerate(panel[f"labels_{label}"]):
                chosen = codes == code
                result = metrics(actual[chosen], pred[chosen])
                rows.append({**keys, "level": level, "key": key,
                             **{m: result[m] for m in ("rmse", "mae", "wape", "bias")}})
        per_day = np.sqrt(((pred - actual) ** 2).mean(0))
        rows += [{**keys, "level": "target_date", "key": panel["dates"][day], "rmse": value}
                 for day, value in zip(split["test"], per_day)]
    return pd.DataFrame(rows)


def inventory_examples(cfg: dict, panel: dict, runs: list[dict], count: int = 10) -> pd.DataFrame:
    """Order-up-to illustration for the busiest series: forecast plus 1.645 residual SDs."""
    split = folds_for(cfg, panel)[-1]
    wanted = ("lstm", "macro", split["fold"], cfg["training"]["seed"])
    record = next(r for r in runs if tuple(r[k] for k in KEYS) == wanted)
    val, test = load_prediction(cfg, record, "val"), load_prediction(cfg, record)
    sales = panel["sales"]
    busiest = np.argsort(sales[:, split["train"]].mean(1))[::-1][:count]
    static, day = panel["static"], split["test"][0]
    rows = []
    for series in busiest:
        spread = float(np.std(sales[series, split["val"]] - val[series]))
        forecast = float(test[series, 0])
        rows.append({
            "item_id": panel["labels_item"][static[series, 0]],
            "store_id": panel["labels_store"][static[series, 1]],
            "target_date": panel["dates"][day], "forecast_units": forecast,
            "safety_stock": 1.645 * spread,
            "order_up_to": int(np.ceil(forecast + 1.645 * spread)),
            "actual_units": float(sales[series, day])})
    return pd.DataFrame(rows)


def run_tables(cfg: dict, panel: dict) -> list[dict]:
    """Tables 7 to 14."""
    runs = load_runs(cfg)
    if not runs:
        raise SystemExit("no runs found; run `experiments` first")
    seed, last = cfg["training"]["seed"], cfg["split"]["folds"]
    config = [{**{k: r[k] for k in KEYS}, "params": json.dumps(r.get("params", {})),
               "chosen": json.dumps(r["info"]), "train_rows": r.get("train_rows", ""),
               "fit_seconds": r.get("fit_seconds", ""), "parameters": r.get("parameters", "")}
              for r in runs]
    write(cfg, "table_07_model_configuration.csv", pd.DataFrame(config))
    write(cfg, "table_08_validation_metrics.csv", metric_table(runs, "val"))
    write(cfg, "table_09_test_metrics.csv", metric_table(runs, "test"))
    write(cfg, "table_10_error_by_store_state_product.csv", group_errors(cfg, panel, runs))
    write(cfg, "table_11_baseline_vs_enriched_macro_features.csv", macro_comparison(runs))
    write(cfg, "table_12_paper_vs_recomputed.csv", paper_comparison(runs, last))
    write(cfg, "table_13_rolling_origin_metrics.csv", rolling_table(runs, seed))
    write(cfg, "table_14_inventory_examples.csv", inventory_examples(cfg, panel, runs))
    return runs
