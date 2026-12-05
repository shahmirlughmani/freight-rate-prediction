from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from model import test_windows

name = "polynomial"
train = pd.read_csv("cleaned_train_test.csv")
val = pd.read_csv("cleaned_validation.csv")
dec = pd.read_csv("cleaned_december.csv")
template = pd.read_csv("data/validation_predictions_template.csv")
dec_out = pd.read_csv("data/december_chart_inputs.csv")
Path("predictions").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
assert (template["load_id"] == val["load_id"]).all()

# One linear model with no trees. Polynomial terms are only built from inputs whose
# validation values stay close to the training range. distance_ratio is not used here:
# three validation loads have a ratio of 78 (training maximum 9.6) and a cubic term
# would blow up on them. quote_signal is left out on purpose, as in the other models.
poly_features = [
    "log_distance", "eq_reefer", "eq_flatbed", "weight", "market_day", "quarter_end_ramp",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
]
plain_features = [
    "years", "years_sq", "market_dev", "quarter_end_ramp_sq", "inv_distance",
    "dow_0", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5",
]
features = poly_features + plain_features


def fit_model(rows):
    model = make_pipeline(
        ColumnTransformer([
            ("poly", make_pipeline(StandardScaler(), PolynomialFeatures(degree=3, include_bias=False)), poly_features),
            ("plain", "passthrough", plain_features),
        ]),
        StandardScaler(),
        Ridge(alpha=10.0),
    )
    return model.fit(rows[features], np.log(rows["rate_per_mile"]))


def predict(model, rows):
    return np.exp(model.predict(rows[features])) * rows["distance"]


test_windows(name, train, fit_model, predict)

model = fit_model(train)
print("number of model terms:", model[-1].coef_.shape[0])

template["predicted_rate"] = predict(model, val).round(2)
template.to_csv(f"predictions/validation_{name}.csv", index=False)
dec_out["predicted_rate"] = predict(model, dec).round(2)
dec_out.to_csv(f"predictions/december_{name}.csv", index=False)

print(f"\nsaved predictions/validation_{name}.csv and predictions/december_{name}.csv")
print("validation predictions range:", template["predicted_rate"].min(), "-", template["predicted_rate"].max())
print("december predictions:", dec_out["predicted_rate"].min(), "-", dec_out["predicted_rate"].max())
