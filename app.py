"""Local page showing saved test forecasts for one item and store.

Usage: python app.py  (needs `prepare` and `experiments` to have run)
"""

from __future__ import annotations

import argparse
import html
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402

from retail_demand_forecasting.config import load_config, path  # noqa: E402
from retail_demand_forecasting.merge_sources import load_panel  # noqa: E402

DISCLAIMER = ("Academic research output. Not a guaranteed business decision; review with "
              "current operational data before any inventory use.")


def find_series(panel: dict, item: str, store: str) -> int:
    static = panel["static"]
    match = np.flatnonzero((panel["labels_item"][static[:, 0]] == item)
                           & (panel["labels_store"][static[:, 1]] == store))
    if len(match) != 1:
        raise KeyError(f"unknown item/store: {item} {store}")
    return int(match[0])


def table(panel: dict, pred: np.ndarray, days: np.ndarray, series: int) -> str:
    rows = "".join(
        f"<tr><td>{panel['dates'][d]}</td><td>{panel['sales'][series, d]:.0f}</td>"
        f"<td>{pred[series, k]:.2f}</td></tr>" for k, d in enumerate(days))
    return f"<table border=1 cellpadding=4><tr><th>date<th>actual<th>forecast</tr>{rows}</table>"


def page(body: str, item: str, store: str) -> str:
    return ("<!doctype html><meta charset=utf-8><title>Demand forecasts</title>"
            "<body style='font-family:sans-serif;margin:2rem'><h1>Saved test forecasts</h1>"
            f"<p><b>{html.escape(DISCLAIMER)}</b></p><form>item "
            f"<input name=item value='{html.escape(item, quote=True)}'> store "
            f"<input name=store value='{html.escape(store, quote=True)}'>"
            f"<button>show</button></form>{body}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="lstm__macro__fold3__seed42")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    cfg = load_config()
    panel = load_panel(cfg)
    with np.load(path(cfg, "artifacts") / "predictions" / f"{args.run}.npz") as stored:
        pred, days = stored["test"], stored["test_days"]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = parse_qs(urlparse(self.path).query)
            item = query.get("item", [str(panel["labels_item"][0])])[0][:40]
            store = query.get("store", [str(panel["labels_store"][0])])[0][:10]
            try:
                body, code = table(panel, pred, days, find_series(panel, item, store)), 200
            except KeyError:
                body, code = "<p>Unknown item or store.</p>", 404
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(page(body, item, store).encode())

    print(f"http://127.0.0.1:{args.port}  ({DISCLAIMER})")
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
