from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor

from model import fit_two_part, line_features, predict_two_part, test_windows, tree_features

name = "lightgbm"
train = pd.read_csv("cleaned_train_test.csv")
val = pd.read_csv("cleaned_validation.csv")
dec = pd.read_csv("cleaned_december.csv")
template = pd.read_csv("data/validation_predictions_template.csv")
dec_out = pd.read_csv("data/december_chart_inputs.csv")
Path("predictions").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
assert (template["load_id"] == val["load_id"]).all()


def fit_model(rows):
    trees = LGBMRegressor(
        n_estimators=1000, learning_rate=0.03, num_leaves=31, min_child_samples=30,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    return fit_two_part(rows, trees)


test_windows(name, train, fit_model, predict_two_part)

model = fit_model(train)
line, trees = model
print(f"\nfinal model trained on all {len(train)} rows")
print("\nstraight-line part (effect on log rate per mile):")
print(pd.Series(line.coef_, index=line_features).round(4))

importance = pd.Series(trees.booster_.feature_importance(importance_type="gain"), index=tree_features)
importance = (importance / importance.sum()).sort_values(ascending=False)
print("\ntree part, feature importance (share of gain):")
print(importance.round(4))

template["predicted_rate"] = predict_two_part(model, val).round(2)
template.to_csv(f"predictions/validation_{name}.csv", index=False)
dec_out["predicted_rate"] = predict_two_part(model, dec).round(2)
dec_out.to_csv(f"predictions/december_{name}.csv", index=False)

print(f"\nsaved predictions/validation_{name}.csv and predictions/december_{name}.csv")
print("validation predictions by month:", template["predicted_rate"].groupby(val["month"]).mean().round(2).to_dict())
print("december predictions:", dec_out["predicted_rate"].min(), "-", dec_out["predicted_rate"].max())
