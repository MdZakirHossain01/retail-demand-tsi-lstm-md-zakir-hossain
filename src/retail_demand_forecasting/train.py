"""Fit one model on one fold, choose it on validation, then forecast validation and test."""

from __future__ import annotations

import json
import platform
import random
import time

import numpy as np

from .baselines import Tabular, grid_rows, make_tabular_model, naive, sample_rows
from .config import path
from .evaluate import metrics
from .splits import assert_chronological, make_folds

NAIVE = ("last_value", "seasonal_naive", "mean_28")
TABULAR = ("lasso", "lightgbm", "random_forest")


def run_name(model: str, regime: str, fold: int, seed: int) -> str:
    return f"{model}__{regime}__fold{fold}__seed{seed}"


def folds_for(cfg: dict, panel: dict) -> list[dict]:
    split = cfg["split"]
    return make_folds(panel["dates"], split["test_end"], split["window_days"], split["folds"],
                      cfg["forecast"]["history_window"])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def save_run(cfg: dict, name: str, panel: dict, split: dict, pred: dict, record: dict) -> dict:
    """Sales cannot be negative, so every model's forecast is clipped at zero the same way."""
    out = path(cfg, "artifacts")
    (out / "predictions").mkdir(exist_ok=True)
    (out / "metrics").mkdir(exist_ok=True)
    pred = {part: np.clip(values, 0, None).astype(np.float32) for part, values in pred.items()}
    np.savez_compressed(out / "predictions" / f"{name}.npz", val=pred["val"], test=pred["test"],
                        val_days=split["val"], test_days=split["test"])
    for part in ("val", "test"):
        record[part] = metrics(panel["sales"][:, split[part]], pred[part])
        record[f"{part}_dates"] = [str(panel["dates"][split[part][0]]),
                                   str(panel["dates"][split[part][-1]])]
    record["train_dates"] = [str(panel["dates"][split["train"][0]]),
                             str(panel["dates"][split["train"][-1]])]
    record["python"] = platform.python_version()
    (out / "metrics" / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"{name}: test rmse {record['test']['rmse']:.4f}", flush=True)
    return record


def fit_naive(cfg, panel, model: str, fold: int) -> dict:
    split = folds_for(cfg, panel)[fold - 1]
    pred = {part: naive(panel, split[part], model) for part in ("val", "test")}
    record = {"model": model, "regime": "no_macro", "fold": fold, "seed": 0, "info": {}}
    return save_run(cfg, run_name(model, "no_macro", fold, 0), panel, split, pred, record)


def fit_tabular(cfg, panel, model: str, regime: str, fold: int, seed: int,
                builder: Tabular | None = None, keep_model: bool = False):
    set_seed(seed)
    split = folds_for(cfg, panel)[fold - 1]
    assert_chronological(split)
    builder = builder or Tabular(panel, cfg["features"])
    config = cfg["models"]
    n = len(panel["sales"])
    rows = config.get(model, {}).get("train_rows", config["tabular"]["train_rows"])
    series, days = sample_rows(n, split["train"], rows, seed)
    x, names = builder.build(series, days, regime)
    y = panel["sales"][series, days]
    v_series, v_days = sample_rows(n, split["val"], 200_000, seed)
    x_val, _ = builder.build(v_series, v_days, regime)
    y_val = panel["sales"][v_series, v_days]
    started = time.time()
    fitted = make_tabular_model(model, config, seed).fit(x, y, x_val, y_val, names)
    seconds = time.time() - started
    del x, y
    pred = {}
    for part in ("val", "test"):
        g_series, g_days = grid_rows(n, split[part])
        out = np.empty(len(g_series), np.float32)
        for start in range(0, len(out), 200_000):
            stop = start + 200_000
            block, _ = builder.build(g_series[start:stop], g_days[start:stop], regime)
            out[start:stop] = fitted.predict(block)
        pred[part] = out.reshape(n, len(split[part]))
    record = {"model": model, "regime": regime, "fold": fold, "seed": seed,
              "features": names, "train_rows": len(series), "fit_seconds": round(seconds, 1),
              "info": fitted.info, "params": config[model]}
    record = save_run(cfg, run_name(model, regime, fold, seed), panel, split, pred, record)
    return (record, fitted, builder) if keep_model else record


def forecast_lstm(model, store, days: np.ndarray, n_series: int) -> np.ndarray:
    import torch

    series, targets = grid_rows(n_series, days)
    series = torch.from_numpy(series).to(store.device)
    targets = torch.from_numpy(targets).to(store.device)
    out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(series), 4096):
            steps, static, _ = store.batch(series[start:start + 4096],
                                           targets[start:start + 4096])
            out.append(model(steps, static).float().cpu())
    return torch.cat(out).numpy().reshape(n_series, len(days)) * store.target_scale


def fit_lstm(cfg, panel, regime: str, fold: int, seed: int, device: str | None = None) -> dict:
    import torch

    from .lstm_model import PanelLSTM, SequenceStore

    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = cfg["models"]["lstm"]
    split = folds_for(cfg, panel)[fold - 1]
    assert_chronological(split)
    store = SequenceStore(panel, cfg["features"], regime, split["train"],
                          cfg["forecast"]["history_window"], device)
    cardinalities = [int(panel["static"][:, i].max()) + 1 for i in range(panel["static"].shape[1])]
    model = PanelLSTM(store.step_dim, cardinalities, config).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    n = len(panel["sales"])
    name = run_name("lstm", regime, fold, seed)
    checkpoint = path(cfg, "artifacts") / "checkpoints" / f"{name}.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    history, best, stale = [], float("inf"), 0
    started = time.time()
    for epoch in range(1, config["epochs"] + 1):
        series, days = sample_rows(n, split["train"], config["samples_per_epoch"], seed + epoch)
        series = torch.from_numpy(series).to(device)
        days = torch.from_numpy(days).to(device)
        model.train()
        total = 0.0
        for start in range(0, len(series), config["batch_size"]):
            stop = start + config["batch_size"]
            steps, static, target = store.batch(series[start:stop], days[start:stop])
            loss = torch.nn.functional.mse_loss(model(steps, static), target)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimiser.step()
            total += loss.item() * len(target)
        forecast = np.clip(forecast_lstm(model, store, split["val"], n), 0, None)
        val_rmse = metrics(panel["sales"][:, split["val"]], forecast)["rmse"]
        history.append({"epoch": epoch, "train_rmse": float(np.sqrt(total / len(series)))
                        * store.target_scale, "val_rmse": val_rmse})
        print(f"  epoch {epoch:02d} train {history[-1]['train_rmse']:.4f} val {val_rmse:.4f}",
              flush=True)
        if val_rmse < best - 1e-4:
            best, stale = val_rmse, 0
            torch.save({"state_dict": model.state_dict(), "step_dim": store.step_dim,
                        "cardinalities": cardinalities, "config": config}, checkpoint)
        else:
            stale += 1
            if stale >= config["early_stopping_patience"]:
                break
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
    pred = {part: forecast_lstm(model, store, split[part], n) for part in ("val", "test")}
    record = {"model": "lstm", "regime": regime, "fold": fold, "seed": seed, "history": history,
              "fit_seconds": round(time.time() - started, 1), "params": config,
              "step_features": store.step_dim, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
              "parameters": sum(p.numel() for p in model.parameters()),
              "info": {"best_epoch": int(np.argmin([h["val_rmse"] for h in history])) + 1}}
    return save_run(cfg, name, panel, split, pred, record)


def load_lstm(cfg, panel, regime: str, fold: int, seed: int, device: str):
    import torch

    from .lstm_model import PanelLSTM, SequenceStore

    file = path(cfg, "artifacts") / "checkpoints" / f"{run_name('lstm', regime, fold, seed)}.pt"
    saved = torch.load(file, map_location=device, weights_only=True)
    split = folds_for(cfg, panel)[fold - 1]
    store = SequenceStore(panel, cfg["features"], regime, split["train"],
                          cfg["forecast"]["history_window"], device)
    model = PanelLSTM(saved["step_dim"], saved["cardinalities"], saved["config"]).to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval(), store, split
