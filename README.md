# Freight rate prediction

Predicts the posted rate of a truckload from its lane, distance, equipment, weight, date and
market index. The labelled data (`data/train_test.csv`) covers January to October 2025. The
12,000 loads to predict (`data/validation.csv`) are all from November and December 2025.

## Result

Every model is tested on four time-ordered windows. Each window trains on everything up to a
month and is scored on the two months after it, the same way the final model trains on
January-October and predicts November-December.

| Model | MAE ($) | RMSE ($) | MAPE |
|---|---|---|---|
| **LightGBM, two-part (final)** | **31.71** | **45.99** | **1.35%** |
| Random forest, two-part | 33.76 | 49.33 | 1.43% |
| Polynomial ridge | 35.29 | 51.73 | 1.49% |

The average rate is about $2,350, and the final model's bias stays within 0.3% in every test window.

## Run it

Tested with Python 3.13 (pandas 3.1, numpy 2.5, scikit-learn 1.9, lightgbm 4.7, matplotlib 3.11).
Also run from blank copies of the provided files on pandas 2.3, the range the scorer's own
requirements pin, with identical final predictions.

```
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Put the four provided files in `data/`. The three large ones are not committed.
`data/december_chart_inputs.csv` is committed with its `predicted_rate` column filled in, and
`compare.py` fills it the same way from a blank copy.

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

Then run the scripts in order. The whole run takes about three minutes.

```
python clean.py                  # checks, fixes and features -> cleaned_*.csv
python train_polynomial.py       # each training script tests on the four windows,
python train_random_forest.py    # then retrains on all the data and predicts
python train_lightgbm.py
python compare.py                # picks the best model -> validation_predictions.csv, and fills
                                 # predicted_rate in data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`score.py` is the scorer provided with the assessment, unchanged. It validates both prediction
files and draws `scorer_results/candidate_december.png`.

Optional, each runs after `clean.py`:

```
python explore.py                # the patterns behind the features -> calendar_effects.png
python ablation.py               # what each modelling decision is worth -> ablation.csv
python check_unseen_cities.py    # cost of a city the model has never seen
python make_report.py            # run last: rebuilds report.pdf from all of the above
```

## Files

| File | What it does |
|---|---|
| `clean.py` | Data checks, fixes, outlier removal and feature engineering |
| `model.py` | The two-part model and the four test windows, shared by the training scripts |
| `train_*.py` | One candidate model each: test windows, final fit, predictions |
| `compare.py` | Compares the candidates and writes the final prediction files |
| `score.py` | The provided scorer: validates both prediction files and draws the December chart |
| `explore.py`, `ablation.py`, `check_unseen_cities.py` | Evidence behind the decisions |
| `validation_predictions.csv` | The 12,000 predictions (`load_id,predicted_rate`) |
| `data/december_chart_inputs.csv` | The 31 December rows for the fixed lane, `predicted_rate` filled in |
| `scorer_results/candidate_december.png` | The December chart drawn by `score.py` |
| `report.pdf` | Validation approach and the December chart |

## Data issues and what was done

| Issue | Where | Action |
|---|---|---|
| Negative weights | 292 training rows, 145 validation rows | Sign error (same size range as the rest), so the absolute value is used |
| Missing weight | 300 / 165 rows | Filled with the training median for that equipment type |
| Missing market index | 374 / 249 rows | Filled with the average of the same day |
| Corrupted rates | 677 training rows (1.4%) | Removed. Each is under half or over twice the typical rate for its distance and equipment. Every other row is within 27% of it |
| `quote_signal` | Every row | Not used. It copies rate per mile in five months, is its mirror image in four, and is unrelated in August. In validation it is unrelated to distance, so it carries nothing there |
| Cities missing from training | 8 cities, 12% of validation rows | Geography goes in as coordinates, not city names. A check that hides eight training cities at a time costs about $2 per load |
| Distance 78 times the straight line | 3 validation rows between Allentown and New York | Harmless for trees. The polynomial model does not use that ratio |

## What drives the rate

- **Distance.** A fixed cost plus a per-mile cost: $2.89 per mile under 150 miles, $1.94 over 1,800.
- **Equipment.** Reefer about 13% and flatbed about 8% above dry van.
- **Region.** About 3% below average around the Great Lakes and upstate New York, about 2.5% above in Texas and Oklahoma.
- **Market index.** The day's market level moves rates more (1.8% per 0.1) than a load's own difference from that level (1.3% per 0.1), so the index is split into the two parts.
- **Quarter end.** Rates climb about 4% through the last 30 days of March, June and September and reset the next day. Flatbed climbs most. December is the next quarter end.
- **Drift.** Rates drift upward through the year and the drift speeds up: about 5.5% above January by October.

## The model

The target is the log of rate per mile. The prediction is multiplied by distance to get dollars.

1. **A straight-line model** carries everything tied to the calendar: the curved drift, the
   quarter-end rise, the market level and the day of the week. Trees cannot predict past the dates
   they were trained on, and every validation load is later than every training load.
2. **LightGBM** is trained on what the line gets wrong. It learns the regional effects and the
   interactions (flatbed's steeper quarter-end rise, the market mattering more on long hauls) and
   never sees the date itself.

## What each decision was worth

Measured by `ablation.py` on the same four windows. Rows 1 to 3 each add one change to the row
above. Rows 4 to 6 all start from row 3.

| Row | Step | MAE ($) | MAPE | Largest window bias |
|---|---|---|---|---|
| 1 | Trees only, date given to the trees as a number | 65.93 | 2.76% | +4.59% |
| 2 | + days to quarter end | 43.43 | 1.84% | +1.51% |
| 3 | + straight-line trend under the trees | 34.29 | 1.45% | +0.74% |
| 4 | Row 3 + market index split only | 34.79 | 1.47% | -0.82% |
| 5 | Row 3 + curved trend only | 34.37 | 1.47% | +0.96% |
| 6 | **Row 3 + market index split and curved trend (final)** | **31.71** | **1.35%** | **+0.26%** |

Neither the market split nor the curved trend helps alone. One under-predicts the later months and
the other over-predicts them. Together the bias falls to 0.3%.

## Limits

- The drift is extrapolated two months past the training data. It held to within 0.3% on all four
  test windows, but it is still the largest assumption in the predictions.
- December as a quarter end is inferred from March, June and September. There is no earlier
  December in the data to confirm it.
- About 1.4% of training rates are corrupted. If the validation labels contain the same kind of
  rows, no model can predict them and the measured error will be higher than the figures above.
