# Retail demand forecasting with freight TSI and macro variables

Daily item-store demand forecasting on the Walmart M5 data, with the Freight Transportation
Services Index, consumer prices, consumer sentiment and unemployment as external inputs.

Maintained by **Md Zakir Hossain**.

## The article

Tuan Ngoc Nguyen, Md Munsur Khan, Md Zakir Hossain, Kazi Shaharair Sharif, Radha Das and
Md Sabbirul Haque, "Product Demand Forecasting for Inventory Management with Freight
Transportation Services Index Using Advanced Neural Networks Algorithm", *American Journal of
Computing and Engineering*, 2024, 7(4):50-58, https://doi.org/10.47672/ajce.2432 (CC BY 4.0).

The article is joint work of its six authors. This repository is an independent implementation
written from its description. It is not the original experiment code and is not a replication of
the article's numbers.

> These forecasts are academic research outputs. They are not guaranteed business decisions and
> should be reviewed with current operational data before use in inventory planning.

## What is included

- Downloader with checksums for M5 and for as-published macro snapshots from ALFRED
- Audited joins, lag and rolling features built from past days only
- Chronological split and three rolling-origin folds
- Models: last value, seasonal naive, 28-day mean, Lasso, LightGBM, Random Forest, two-layer LSTM
- Metrics (RMSE, MAE, MAPE, sMAPE, WAPE, bias, R2), tables, figures and permutation importance
- A small local forecast page (`app.py`) and unit and integration tests on synthetic data

Model result files are **not** part of this repository. The commands below create them.
`tables/` holds the data audit tables (1 to 6) made from the real data.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

For GPU training, install the CUDA build of PyTorch first (see https://pytorch.org).

## Run

```bash
python -m retail_demand_forecasting.cli prepare       # download data, build the panel
python -m retail_demand_forecasting.cli validate      # checks and tables 1 to 6
python -m retail_demand_forecasting.cli experiments   # train every model; skips finished runs
python -m retail_demand_forecasting.cli report        # tables 7 to 14 and figures 1 to 14
python -m retail_demand_forecasting.cli evaluate --model lstm
python app.py                                         # local page on 127.0.0.1
pytest -q
```

One model on one fold:

```bash
python -m retail_demand_forecasting.cli train --model lstm --config configs/models.yaml
```

`experiments` needs roughly 8 GB of free memory and a few GB of free disk.

## Data

| Input | Source | Note |
|---|---|---|
| Sales, calendar, weekly prices | [Nixtla mirror of M5](https://github.com/Nixtla/m5-forecasts) | 30,490 item-store series, last 600 days |
| `TSIFRGHT`, `CPIAUCSL`, `UMCSENT`, `UNRATE` | [ALFRED](https://alfred.stlouisfed.org) | weekly snapshots, so only already-published values are used |
| Sentiment table | [University of Michigan](https://www.sca.isr.umich.edu) | reference only, not a model input |

Raw data is not committed. Retrieval dates, sizes and SHA-256 digests are in
`artifacts/manifests/data_manifest.json`. Each source keeps its own terms of use.

## Splits

| Fold | Train | Validation | Test |
|---|---|---|---|
| 1 | 2014-10-01 to 2016-01-03 | 2016-01-04 to 2016-01-31 | 2016-02-01 to 2016-02-28 |
| 2 | 2014-10-01 to 2016-01-31 | 2016-02-01 to 2016-02-28 | 2016-02-29 to 2016-03-27 |
| 3 | 2014-10-01 to 2016-02-28 | 2016-02-29 to 2016-03-27 | 2016-03-28 to 2016-04-24 |

Forecast horizon is one day. Feature lists, lags and model settings are in `configs/`.

## Article values

RMSE as printed in the article's Table 1. It does not state the split, horizon or LSTM settings,
so these should not be compared directly with results from this code.

| Model | No macro | With macro |
|---|---|---|
| Lasso | 3.50 | 3.49 |
| LightGBM | 2.88 | 2.84 |
| Random Forest | 2.59 | 2.50 |
| LSTM | 1.34 | 1.22 |

Assumptions, differences from the article and limitations are in
[reports/reproducibility_notes.md](reports/reproducibility_notes.md).

## Licence

Code: MIT. The article and the datasets keep their own licences.
