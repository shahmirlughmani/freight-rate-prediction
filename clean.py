import numpy as np
import pandas as pd

train = pd.read_csv("data/train_test.csv")
val = pd.read_csv("data/validation.csv")
dec = pd.read_csv("data/december_chart_inputs.csv")

print("train rows at start:", len(train), "| dates", train["date"].min(), "to", train["date"].max())
print("validation rows:", len(val), "| dates", val["date"].min(), "to", val["date"].max())

train = train.drop_duplicates(subset=[c for c in train.columns if c != "load_id"]).copy()
print("after dropping duplicate loads:", len(train))

print("\nnegative weights  train:", (train["weight"] < 0).sum(), "| validation:", (val["weight"] < 0).sum())
print("zero weights      train:", (train["weight"] == 0).sum(), "| validation:", (val["weight"] == 0).sum())
print("missing weight    train:", train["weight"].isna().sum(), "| validation:", val["weight"].isna().sum())
print("missing market    train:", train["market_index"].isna().sum(), "| validation:", val["market_index"].isna().sum())

for df in [train, val]:
    df["weight"] = df["weight"].abs()

weight_median = train.groupby("equipment")["weight"].median()
market_median = train["market_index"].median()

for df in [train, val]:
    df["weight"] = df["weight"].fillna(df["equipment"].map(weight_median))
    daily_market = df.groupby("date")["market_index"].transform("mean")
    df["market_index"] = df["market_index"].fillna(daily_market).fillna(market_median)

print("missing after filling  train:", train.isna().sum().sum(), "| validation:", val.isna().sum().sum())

# Rate per mile falls as distance grows, so each load is compared with loads of
# similar distance and the same equipment before deciding it is an outlier.
train["rate_per_mile"] = train["posted_rate"] / train["distance"]
log_rpm = np.log(train["rate_per_mile"])
distance_band = pd.qcut(train["distance"], 20)
typical = log_rpm.groupby([distance_band, train["equipment"]], observed=True).transform("median")
gap = log_rpm - typical
q1, q3 = gap.quantile([0.25, 0.75])
iqr = q3 - q1
keep = gap.between(q1 - 3 * iqr, q3 + 3 * iqr)
print("\nrate kept if between", round(np.exp(q1 - 3 * iqr), 2), "and", round(np.exp(q3 + 3 * iqr), 2), "times the typical rate for its distance and equipment")
print("outlier rows removed:", (~keep).sum(), "| too low:", (~keep & (gap < 0)).sum(), "| too high:", (~keep & (gap > 0)).sum())
print("closest removed rows are", round(np.exp(gap[~keep & (gap < 0)].max()), 2), "and", round(np.exp(gap[~keep & (gap > 0)].min()), 2), "times typical")
print(train.loc[~keep, ["pickup", "delivery", "distance", "equipment", "posted_rate", "rate_per_mile"]].head(10))
train = train[keep].copy()

coords = pd.concat([
    train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    val[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
    val[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
])
print("\ncities with more than one set of coordinates:", (coords.groupby("city")[["lat", "lon"]].nunique() > 1).any(axis=1).sum())
coords = coords.groupby("city")[["lat", "lon"]].median()

train_cities = set(train["pickup"]) | set(train["delivery"])
new_cities = (set(val["pickup"]) | set(val["delivery"])) - train_cities
touches_new = val["pickup"].isin(new_cities) | val["delivery"].isin(new_cities)
print("validation cities never seen in training:", sorted(new_cities))
print("validation rows touching one of them:", touches_new.sum(), f"({touches_new.mean():.1%})")

# The December chart file has no coordinates or market index, so both are looked up:
# coordinates by city name, market index from the same dates in validation.csv.
dec["pickup_lat"] = dec["pickup"].map(coords["lat"])
dec["pickup_lon"] = dec["pickup"].map(coords["lon"])
dec["delivery_lat"] = dec["delivery"].map(coords["lat"])
dec["delivery_lon"] = dec["delivery"].map(coords["lon"])
dec["market_index"] = dec["date"].map(val.groupby("date")["market_index"].mean())
dec = dec.drop(columns=["predicted_rate"])

start = pd.Timestamp("2025-01-01")
for df in [train, val, dec]:
    date = pd.to_datetime(df["date"])
    df["month"] = date.dt.month
    df["day_of_week"] = date.dt.day_of_week
    for day in range(6):
        df[f"dow_{day}"] = (df["day_of_week"] == day).astype(int)

    # Rates drift upward through the year and the drift gets faster, so time goes in
    # as years since 1 January and its square.
    df["years"] = (date - start).dt.days / 365
    df["years_sq"] = df["years"] ** 2

    # Rates climb through the last 30 days of every quarter and reset on the first day
    # of the next one, so the model is told how far each load is from the quarter end.
    quarter_end = date + pd.offsets.QuarterEnd(0)
    df["days_to_quarter_end"] = (quarter_end - date).dt.days
    df["quarter_end_ramp"] = (1 - df["days_to_quarter_end"] / 30).clip(lower=0)
    df["quarter_end_ramp_sq"] = df["quarter_end_ramp"] ** 2

    # The day's market level moves rates more than a load's own difference from it,
    # so market_index is split into the two parts.
    df["market_day"] = df.groupby("date")["market_index"].transform("mean")
    df["market_dev"] = df["market_index"] - df["market_day"]

    df["log_distance"] = np.log(df["distance"])
    df["inv_distance"] = 100 / df["distance"]
    lat1, lon1 = np.radians(df["pickup_lat"]), np.radians(df["pickup_lon"])
    lat2, lon2 = np.radians(df["delivery_lat"]), np.radians(df["delivery_lon"])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    df["haversine"] = 3958.8 * 2 * np.arcsin(np.sqrt(a))
    df["distance_ratio"] = np.where(df["haversine"] > 0, df["distance"] / df["haversine"].replace(0, np.nan), np.nan)

    for eq in ["Dry Van", "Reefer", "Flatbed"]:
        df["eq_" + eq.lower().replace(" ", "_")] = (df["equipment"] == eq).astype(int)

print("\ndistance / straight line distance ratio (train):")
print(train["distance_ratio"].describe().round(2))

# quote_signal copies the rate per mile in some months, is its mirror image in others
# and is unrelated to it in August. It is kept out of every model.
print("\ncorrelation of quote_signal with rate per mile, by month (train):")
print(train.groupby("month")[["quote_signal", "rate_per_mile"]].corr().iloc[0::2, 1].droplevel(1).round(2).to_dict())
print("correlation of quote_signal with distance, by month (rate per mile always falls with distance):")
print("train:     ", train.groupby("month")[["quote_signal", "distance"]].corr().iloc[0::2, 1].droplevel(1).round(2).to_dict())
print("validation:", val.groupby("month")[["quote_signal", "distance"]].corr().iloc[0::2, 1].droplevel(1).round(2).to_dict())

train.to_csv("cleaned_train_test.csv", index=False)
val.to_csv("cleaned_validation.csv", index=False)
dec.to_csv("cleaned_december.csv", index=False)

print("\n===== saved =====")
print("cleaned_train_test.csv", train.shape)
print("cleaned_validation.csv", val.shape)
print("cleaned_december.csv  ", dec.shape)

print("\nremaining missing  train:", train.isna().sum().sum(), "| validation:", val.isna().sum().sum(), "| december:", dec.isna().sum().sum())
print("\ntrain summary:")
print(train[["distance", "weight", "market_index", "quote_signal", "posted_rate", "rate_per_mile"]].describe().round(2))
print("\ndecember inputs filled from validation:")
print(dec[["date", "pickup_lat", "delivery_lat", "market_day", "days_to_quarter_end"]].head(10))
