"""The two-part model and the time-ordered test windows shared by the training scripts."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# The target is the log of rate per mile. The prediction is turned back into dollars
# by multiplying by distance.
#
# Part 1 is a straight-line model for everything that changes with the calendar. Trees
# cannot predict past the dates they were trained on, and every validation load is later
# than every training load, so the time trend has to come from a model that extrapolates.
#
# Part 2 is a tree model trained on what the line gets wrong. It never sees the date
# itself, only inputs whose validation values fall inside the range seen in training.
#
# quote_signal is left out of both on purpose: its link to the rate flips month to month.
line_features = [
    "years", "years_sq", "market_day", "market_dev", "quarter_end_ramp", "quarter_end_ramp_sq",
    "dow_0", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5",
    "log_distance", "inv_distance", "eq_reefer", "eq_flatbed", "weight",
]
tree_features = [
    "distance", "eq_reefer", "eq_flatbed", "weight", "market_index", "market_day",
    "day_of_week", "days_to_quarter_end", "distance_ratio",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
]

# Each window trains on everything up to a month and is tested on the two months after it,
# the same way the final model trains on January-October and predicts November-December.
windows = [(5, [6, 7]), (6, [7, 8]), (7, [8, 9]), (8, [9, 10])]


def fit_two_part(rows, trees):
    target = np.log(rows["rate_per_mile"])
    line = LinearRegression().fit(rows[line_features], target)
    trees.fit(rows[tree_features], target - line.predict(rows[line_features]))
    return line, trees


def predict_two_part(model, rows):
    line, trees = model
    return np.exp(line.predict(rows[line_features]) + trees.predict(rows[tree_features])) * rows["distance"]


def test_windows(name, train, fit_model, predict):
    results = []
    for last_month, test_months in windows:
        fit = train[train["month"] <= last_month]
        hold = train[train["month"].isin(test_months)]
        error = predict(fit_model(fit), hold) - hold["posted_rate"]
        results.append({
            "model": name, "test_months": "-".join(str(m) for m in test_months),
            "mae": error.abs().mean(), "rmse": np.sqrt((error ** 2).mean()),
            "mape": (error.abs() / hold["posted_rate"]).mean() * 100,
            "bias_pct": (error / hold["posted_rate"]).mean() * 100,
        })
        print(f"train months 1-{last_month} ({len(fit)} rows), test months {test_months} ({len(hold)} rows)")
        print("  MAE by month:", error.abs().groupby(hold["month"]).mean().round(2).to_dict())
        print("  MAE by equipment:", error.abs().groupby(hold["equipment"]).mean().round(2).to_dict())

    results = pd.DataFrame(results)
    print(f"\n{name} results by test window:")
    print(results.round(2).to_string(index=False))
    print(f"\n{name} average  MAE: {results['mae'].mean():.2f}  RMSE: {results['rmse'].mean():.2f}  MAPE: {results['mape'].mean():.2f}%")
    results.to_csv(f"results/{name}.csv", index=False)
    return results
