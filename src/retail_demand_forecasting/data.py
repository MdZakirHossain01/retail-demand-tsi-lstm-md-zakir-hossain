"""Download the sources, record provenance, and load them."""

from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import path

M5_FILES = ("sales_train_validation.csv", "calendar.csv", "sell_prices.csv")
# ALFRED stalls requests that pose as a browser, so the client names itself
USER_AGENT = "retail-demand-research/0.1"
M5_FIRST_DAY = pd.Timestamp("2011-01-29")


def fetch(url: str, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError as error:
            missing = isinstance(error, urllib.error.HTTPError) and error.code == 404
            if missing or attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    raise AssertionError("unreachable")


def sha256(file: Path) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(file: Path, url: str, frame: pd.DataFrame, date_column: str | None,
             note: str) -> dict:
    stamp = datetime.fromtimestamp(file.stat().st_mtime, timezone.utc)
    record = {
        "file": file.name, "url": url,
        "retrieved_utc": stamp.isoformat(timespec="seconds"),
        "bytes": file.stat().st_size, "sha256": sha256(file), "rows": int(len(frame)),
        "columns": list(map(str, frame.columns[:12])), "column_count": int(frame.shape[1]),
        "first_date": None, "last_date": None, "vintage": note,
    }
    if date_column:
        record["first_date"] = str(frame[date_column].min())[:10]
        record["last_date"] = str(frame[date_column].max())[:10]
    return record


def parse_vintage(content: bytes, vintage: str) -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(content))
    frame.columns = ["observation_date", "value"]
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame.insert(0, "vintage_date", vintage)
    return frame.dropna()


def backfill_vintage(first: pd.DataFrame, vintage: str, release: dict) -> pd.DataFrame:
    """Stand-in for a week older than the archive: the first real snapshot, cut down to the
    months that had already been released by then. Values may carry later revisions."""
    released = pd.to_datetime(first.observation_date) + pd.DateOffset(**release)
    frame = first[released <= pd.Timestamp(vintage)].copy()
    frame["vintage_date"] = vintage
    frame["reconstructed"] = 1
    return frame


def fetch_vintages(cfg: dict, series: str) -> pd.DataFrame:
    """One ALFRED snapshot per week: the values as they were published on that day."""
    ds = cfg["data"]
    dates = pd.date_range(ds["snapshot_start"], ds["snapshot_end"],
                          freq=ds["snapshot_frequency"]).strftime("%Y-%m-%d")

    cache = path(cfg, "raw") / "alfred_cache"
    cache.mkdir(exist_ok=True)

    def one(vintage: str) -> pd.DataFrame | None:
        stored = cache / f"{series}_{vintage}.csv"
        if not stored.exists():
            try:
                content = fetch(ds["alfred_url"].format(series=series, vintage=vintage))
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                return None  # the archive holds no snapshot this early
            parse_vintage(content, vintage)  # reject error pages before caching
            stored.write_bytes(content)
            print("fetched", series, vintage, flush=True)
        return parse_vintage(stored.read_bytes(), vintage).assign(reconstructed=0)

    with ThreadPoolExecutor(2) as pool:
        frames = list(pool.map(one, dates))
    first = next((i for i, frame in enumerate(frames) if frame is not None), None)
    if first is None or any(frame is None for frame in frames[first:]):
        raise ValueError(f"{series}: snapshots are missing inside the archived period")
    for i in range(first):
        frames[i] = backfill_vintage(frames[first], dates[i], ds["backfill_release"])
    return pd.concat(frames, ignore_index=True)


def download_all(cfg: dict) -> None:
    raw = path(cfg, "raw")
    ds = cfg["data"]
    archive = raw / "m5.zip"
    if not archive.exists():
        archive.write_bytes(fetch(ds["m5_url"]))
    with zipfile.ZipFile(archive) as bundle:
        for name in M5_FILES:
            if not (raw / name).exists():
                (raw / name).write_bytes(bundle.read(name))
    michigan = raw / "michigan_ics.csv"
    if not michigan.exists():
        michigan.write_bytes(fetch(ds["michigan_url"]))
    for name, series in ds["macro_series"].items():
        target = raw / f"alfred_{name}.csv"
        if not target.exists():
            fetch_vintages(cfg, series).to_csv(target, index=False)
    write_manifest(cfg)


def write_manifest(cfg: dict) -> list[dict]:
    raw = path(cfg, "raw")
    ds = cfg["data"]
    records = []
    calendar = pd.read_csv(raw / "calendar.csv", parse_dates=["date"])
    for name, date_column in (("sales_train_validation.csv", None), ("calendar.csv", "date"),
                              ("sell_prices.csv", None)):
        frame = calendar if name == "calendar.csv" else pd.read_csv(raw / name)
        records.append(describe(raw / name, ds["m5_url"], frame, date_column,
                                "M5 accuracy files as mirrored by Nixtla"))
    for name, series in ds["macro_series"].items():
        frame = pd.read_csv(raw / f"alfred_{name}.csv")
        records.append(describe(
            raw / f"alfred_{name}.csv", ds["alfred_url"].format(series=series, vintage="<date>"),
            frame, "observation_date",
            f"ALFRED weekly snapshots {frame.vintage_date.min()} to {frame.vintage_date.max()}"))
    michigan = pd.read_csv(raw / "michigan_ics.csv")
    records.append(describe(raw / "michigan_ics.csv", ds["michigan_url"], michigan, None,
                            "current values; reference only, not a model input"))
    out = path(cfg, "artifacts") / "manifests" / "data_manifest.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(records, indent=1), encoding="utf-8")
    return records


def load_calendar(cfg: dict) -> pd.DataFrame:
    calendar = pd.read_csv(path(cfg, "raw") / "calendar.csv", parse_dates=["date"])
    if calendar.date.duplicated().any():
        raise ValueError("calendar keys are not unique")
    if (calendar.date.diff().dropna() != pd.Timedelta(days=1)).any():
        raise ValueError("calendar has gaps")
    if "d" not in calendar:
        # the Nixtla mirror drops the day key; d_1 is the first day of the M5 data
        if calendar.date.iloc[0] != M5_FIRST_DAY:
            raise ValueError("calendar does not start on the first M5 day")
        calendar["d"] = [f"d_{i}" for i in range(1, len(calendar) + 1)]
    if calendar.d.duplicated().any():
        raise ValueError("calendar keys are not unique")
    return calendar


def load_sales(cfg: dict) -> pd.DataFrame:
    sales = pd.read_csv(path(cfg, "raw") / "sales_train_validation.csv")
    if sales.duplicated(["item_id", "store_id"]).any():
        raise ValueError("duplicate item-store rows in sales")
    return sales


def load_prices(cfg: dict) -> pd.DataFrame:
    prices = pd.read_csv(path(cfg, "raw") / "sell_prices.csv")
    if prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        raise ValueError("duplicate price keys")
    return prices


def load_vintages(cfg: dict, name: str) -> pd.DataFrame:
    return pd.read_csv(path(cfg, "raw") / f"alfred_{name}.csv",
                       parse_dates=["vintage_date", "observation_date"])
