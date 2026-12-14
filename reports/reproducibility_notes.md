# Reproducibility notes

Article: Tuan Ngoc Nguyen, Md Munsur Khan, Md Zakir Hossain, Kazi Shaharair Sharif, Radha Das and
Md Sabbirul Haque, "Product Demand Forecasting for Inventory Management with Freight
Transportation Services Index Using Advanced Neural Networks Algorithm", *American Journal of
Computing and Engineering*, 2024, 7(4):50-58, https://doi.org/10.47672/ajce.2432 (CC BY 4.0).

This repository is an independent implementation written from the article's description. It is not
the code that produced the article's numbers, and its results are not a replication of them.

## What the article states

- Walmart (M5) daily sales: 3,049 products, 10 stores, 1,913 days, with calendar and price data.
- The most recent 600 days are used.
- External variables: Freight Transportation Services Index (TSI), Consumer Price Index,
  consumer sentiment and unemployment.
- Lag and rolling features are built from past sales and prices.
- A multilayer LSTM is compared with Lasso, LightGBM and Random Forest by RMSE.

| Model | Article RMSE, no macro | Article RMSE, with macro |
|---|---|---|
| Lasso | 3.50 | 3.49 |
| LightGBM | 2.88 | 2.84 |
| Random Forest | 2.59 | 2.50 |
| LSTM | 1.34 | 1.22 |

## What the article does not state

| Missing detail | Choice made here |
|---|---|
| Train, validation and test periods | Chronological: train to 2016-02-28, validation to 2016-03-27, test to 2016-04-24; three rolling-origin folds of 28 days |
| Forecast horizon | One day ahead |
| LSTM layers, width, window, optimiser, epochs | 128 and 64 units, 28-day window, Adam, early stopping (`configs/models.yaml`) |
| Baseline hyperparameters | `configs/models.yaml`; Lasso alpha chosen on validation |
| Random seeds | 42, plus 43 and 44 for the LSTM on the latest fold |
| TSI series and vintage | `TSIFRGHT` from ALFRED |
| How monthly or annual values become daily values | Newest value already published before the target day, held forward |
| Scaling and encoding | Statistics from training days only; identifier embeddings in the LSTM |

## Differences from the article

1. **CPI and unemployment.** The article cites the World Bank's World Development Indicators,
   which are annual. An annual value is almost constant over 600 days, so this code uses the monthly
   BLS series `CPIAUCSL` and `UNRATE`.
2. **Real-time vintages.** Macro values are read from weekly ALFRED snapshots, so a forecast only
   sees what had been published at that time, including later-revised figures in their first form.
   The `TSIFRGHT` archive starts in October 2014, after the 600-day window opens. For the weeks
   before it, the first real snapshot is cut down to the months already released by that week
   (release taken as month start plus two months and 14 days). Those values may include later
   revisions. All affected days are in the training period; they are counted in
   `feature_availability.csv` as `rows_using_reconstructed_snapshot`.
3. **Consumer sentiment.** `UMCSENT` from ALFRED is the model input. The University of Michigan
   table is downloaded for reference only, because it holds current values, not dated snapshots.
4. **Price frequency.** The article describes daily prices; the M5 price file is weekly.
5. **Data source.** The M5 files come from the Nixtla mirror. Checksums are in
   `artifacts/manifests/data_manifest.json`.

## Points in the article that need the authors' confirmation

- The literature review expands TSI as "Total Sales Index"; elsewhere it is the Freight
  Transportation Services Index.
- The source of the TSI series is not given.
- The LSTM's reported RMSE is less than half that of every baseline, and the conditions that would
  explain the gap (split, horizon, feature set per model) are not given. The article's RMSE values
  should not be compared with the values here as if the settings were the same.

## Leakage controls

- Splits are by date; no random row splitting.
- Lags and rolling statistics for day *t* use days before *t* only.
- A macro snapshot dated on or after the target day is never used
  (`artifacts/manifests/feature_availability.csv` counts violations).
- The price of the target week and the calendar are treated as known in advance. That holds when
  prices are planned ahead; if they are not, remove the price features before operational use.
- Scalers are fitted on training days.

## Limitations

- M5 sales are recorded sales, not demand. A stock-out looks like zero demand.
- Items not yet on sale have no price; those rows are kept with a flag.
- Seeds fix sampling and initialisation, but GPU arithmetic can still differ slightly between runs.
- Baselines are trained on a random sample of training rows to fit in memory; the sample size is in
  `configs/models.yaml`.
- The safety-stock table is an illustration from validation residuals, not an inventory policy.
