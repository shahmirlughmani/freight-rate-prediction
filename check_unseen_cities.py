"""Validation has eight cities that never appear in training (12% of its loads).

This check hides eight random training cities at a time, trains on the loads that do not
touch them and scores loads that do. The same loads are then scored by a model that was
allowed to see the other half of the hidden cities' loads, to show what an unseen city costs.
Run after clean.py.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from model import fit_two_part, predict_two_part

train = pd.read_csv("cleaned_train_test.csv")
cities = np.array(sorted(set(train["pickup"]) | set(train["delivery"])))
rng = np.random.default_rng(42)


def trees():
    # same settings as train_lightgbm.py
    return LGBMRegressor(
        n_estimators=1000, learning_rate=0.03, num_leaves=31, min_child_samples=30,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
    )


results = []
for repeat in range(4):
    hidden = rng.choice(cities, 8, replace=False)
    touches = train["pickup"].isin(hidden) | train["delivery"].isin(hidden)
    known, hidden_rows = train[~touches], train[touches]
    half = rng.random(len(hidden_rows)) < 0.5
    scored = hidden_rows[~half]

    unseen_error = predict_two_part(fit_two_part(known, trees()), scored) - scored["posted_rate"]
    seen_error = predict_two_part(fit_two_part(pd.concat([known, hidden_rows[half]]), trees()), scored) - scored["posted_rate"]
    results.append({
        "hidden_cities": ", ".join(hidden[:3]) + ", ...", "loads_scored": len(scored),
        "mae_city_unseen": round(unseen_error.abs().mean(), 2), "mae_city_seen": round(seen_error.abs().mean(), 2),
        "mape_city_unseen": round((unseen_error.abs() / scored["posted_rate"]).mean() * 100, 2),
        "mape_city_seen": round((seen_error.abs() / scored["posted_rate"]).mean() * 100, 2),
    })
    print(pd.Series(results[-1]).to_dict(), flush=True)

results = pd.DataFrame(results)
print("\naverage over the four repeats:")
print(results.drop(columns="hidden_cities").mean().round(2))
results.to_csv("unseen_cities_check.csv", index=False)
