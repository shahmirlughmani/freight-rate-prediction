"""What each modelling decision is worth on the time-ordered test windows. Run after clean.py."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression

from model import line_features, tree_features, windows

train = pd.read_csv("cleaned_train_test.csv")
target = np.log(train["rate_per_mile"])

static = ["distance", "eq_reefer", "eq_flatbed", "weight", "distance_ratio", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
line_static = ["log_distance", "inv_distance", "eq_reefer", "eq_flatbed", "weight", "dow_0", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5"]
ramp = ["quarter_end_ramp", "quarter_end_ramp_sq"]

# (line features, tree features). An empty line means trees only. Rows 1-3 each add one change
# to the row above. Rows 4-6 all start from row 3: the market split alone, the curve alone, then both.
before_split = static + ["market_index", "day_of_week", "days_to_quarter_end"]
steps = {
    "1 trees only, date given to the trees as a number": ([], static + ["market_index", "day_of_week", "years"]),
    "2 + days to quarter end": ([], static + ["market_index", "day_of_week", "years", "days_to_quarter_end"]),
    "3 + straight-line trend under the trees": (line_static + ramp + ["market_index", "years"], before_split),
    "4 row 3 + market index split only": ([f for f in line_features if f != "years_sq"], tree_features),
    "5 row 3 + curved trend only": (line_static + ramp + ["market_index", "years", "years_sq"], before_split),
    "6 row 3 + market index split and curved trend (final)": (line_features, tree_features),
}

rows = []
for step, (line_cols, tree_cols) in steps.items():
    for last_month, test_months in windows:
        fit = train["month"] <= last_month
        hold = train["month"].isin(test_months)
        line_fit = line_hold = 0
        if line_cols:
            line = LinearRegression().fit(train.loc[fit, line_cols], target[fit])
            line_fit, line_hold = line.predict(train.loc[fit, line_cols]), line.predict(train.loc[hold, line_cols])
        trees = LGBMRegressor(
            n_estimators=1000, learning_rate=0.03, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
        ).fit(train.loc[fit, tree_cols], target[fit] - line_fit)
        pred = np.exp(line_hold + trees.predict(train.loc[hold, tree_cols])) * train.loc[hold, "distance"]
        error = pred - train.loc[hold, "posted_rate"]
        rows.append({
            "step": step, "test_months": "-".join(str(m) for m in test_months), "mae": error.abs().mean(),
            "mape": (error.abs() / train.loc[hold, "posted_rate"]).mean() * 100,
            "bias_pct": (error / train.loc[hold, "posted_rate"]).mean() * 100,
        })
    print(step, "done", flush=True)

rows = pd.DataFrame(rows)
summary = rows.groupby("step")[["mae", "mape"]].mean()
summary["largest_window_bias_pct"] = rows.groupby("step")["bias_pct"].agg(lambda b: b[b.abs().idxmax()])
print("\naverage over the four test windows:")
print(summary.round(2).to_string())
print("\nMAE by test window:")
print(rows.pivot(index="step", columns="test_months", values="mae").round(2).to_string())
summary.round(3).to_csv("ablation.csv")
