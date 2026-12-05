from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from model import fit_two_part, predict_two_part, test_windows, tree_features

name = "random_forest"
train = pd.read_csv("cleaned_train_test.csv")
val = pd.read_csv("cleaned_validation.csv")
dec = pd.read_csv("cleaned_december.csv")
template = pd.read_csv("data/validation_predictions_template.csv")
dec_out = pd.read_csv("data/december_chart_inputs.csv")
Path("predictions").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
assert (template["load_id"] == val["load_id"]).all()


def fit_model(rows):
    trees = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42)
    return fit_two_part(rows, trees)


test_windows(name, train, fit_model, predict_two_part)

model = fit_model(train)
importance = pd.Series(model[1].feature_importances_, index=tree_features).sort_values(ascending=False)
print("\ntree part, feature importance:")
print(importance.round(4))

template["predicted_rate"] = predict_two_part(model, val).round(2)
template.to_csv(f"predictions/validation_{name}.csv", index=False)
dec_out["predicted_rate"] = predict_two_part(model, dec).round(2)
dec_out.to_csv(f"predictions/december_{name}.csv", index=False)

print(f"\nsaved predictions/validation_{name}.csv and predictions/december_{name}.csv")
print("december predictions:", dec_out["predicted_rate"].min(), "-", dec_out["predicted_rate"].max())
