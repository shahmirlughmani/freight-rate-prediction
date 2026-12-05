from pathlib import Path

import pandas as pd

results = pd.concat([pd.read_csv(p) for p in sorted(Path("results").glob("*.csv"))])
summary = results.groupby("model")[["mae", "rmse", "mape"]].mean().sort_values("mae")
print("average error over the time-ordered test windows:")
print(summary.round(2))
print("\nMAE by test window:")
print(results.pivot(index="model", columns="test_months", values="mae").loc[summary.index].round(2))

best = summary.index[0]
print("\nbest model:", best)

final = pd.read_csv(f"predictions/validation_{best}.csv")
template = pd.read_csv("data/validation_predictions_template.csv")
assert list(final.columns) == ["load_id", "predicted_rate"]
assert len(final) == len(template) and (final["load_id"] == template["load_id"]).all()
assert final["predicted_rate"].notna().all() and (final["predicted_rate"] > 0).all()
final.to_csv("validation_predictions.csv", index=False, lineterminator="\n")
print("saved validation_predictions.csv:", len(final), "rows,",
      "predicted rates from", final["predicted_rate"].min(), "to", final["predicted_rate"].max())

# The assessment asks for the December predictions to be filled into the provided file itself.
december = pd.read_csv(f"predictions/december_{best}.csv")
blank = pd.read_csv("data/december_chart_inputs.csv")
assert list(december.columns) == list(blank.columns) and (december["date"] == blank["date"]).all()
assert december["predicted_rate"].notna().all() and (december["predicted_rate"] > 0).all()
december.to_csv("data/december_chart_inputs.csv", index=False, lineterminator="\n")
print("filled predicted_rate in data/december_chart_inputs.csv:", len(december), "rows")
