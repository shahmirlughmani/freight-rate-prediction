"""The patterns in the training data that shaped the features. Run after clean.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from model import line_features

train = pd.read_csv("cleaned_train_test.csv", parse_dates=["date"])
val = pd.read_csv("cleaned_validation.csv")
log_rpm = np.log(train["rate_per_mile"])

print("rate per mile by distance (a fixed cost is spread over fewer miles on short hauls):")
print(train.groupby(pd.cut(train["distance"], [0, 150, 400, 900, 1800, 3500]), observed=True)["rate_per_mile"].mean().round(2))
print("\nrate per mile by equipment:")
print(train.groupby("equipment")["rate_per_mile"].mean().round(2))

# The straight-line part of the model, fitted here to read its effects one at a time.
line = LinearRegression().fit(train[line_features], log_rpm)
coef = pd.Series(line.coef_, index=line_features)
left = log_rpm - line.predict(train[line_features])
print("\nstraight-line effects on log rate per mile:")
print(coef.round(4))
print("\nmarket: a 0.1 rise in the day's market level moves rates by", f"{coef['market_day'] * 10:.2f}%,",
      "a load 0.1 above its day's level by", f"{coef['market_dev'] * 10:.2f}%")

drift = (coef["years"] * train["years"] + coef["years_sq"] * train["years_sq"] + left) * 100
print("\nupward drift by month, % above 1 January (it speeds up):")
print(drift.groupby(train["month"]).mean().round(2).to_dict())

ramp = (coef["quarter_end_ramp"] * train["quarter_end_ramp"] + coef["quarter_end_ramp_sq"] * train["quarter_end_ramp_sq"] + left) * 100
last_week = train["days_to_quarter_end"] <= 6
print("\nquarter-end rise in the last week of each quarter, %:")
print(ramp[last_week].groupby(train.loc[last_week, "month"]).mean().round(2).to_dict())
print("the same rise by equipment (flatbed climbs most, which the tree part picks up):")
print(ramp[last_week].groupby(train.loc[last_week, "equipment"]).mean().round(2).to_dict())

city = pd.concat([left.groupby(train["pickup"]).mean(), left.groupby(train["delivery"]).mean()], axis=1).mean(axis=1) * 100
print("\nregional effect, % vs average. lowest five cities:", city.nsmallest(5).round(1).to_dict())
print("highest five cities:", city.nlargest(5).round(1).to_dict())

print("\nquote_signal against rate per mile, correlation by month:")
print(train.groupby("month")[["quote_signal", "rate_per_mile"]].corr().iloc[0::2, 1].droplevel(1).round(2).to_dict())
print("quote_signal against distance in validation (would be -0.7 or +0.7 if it carried the rate):")
print(val.groupby("month")[["quote_signal", "distance"]].corr().iloc[0::2, 1].droplevel(1).round(2).to_dict())

# ---- figure: the two calendar effects that a model has to carry into November-December
blue, orange, aqua = "#257de0", "#f47230", "#00b894"
ink, grey, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
fig, (left_ax, right_ax) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)

for quarter, colour, label in [(3, blue, "Jan-Mar"), (6, orange, "Apr-Jun"), (9, aqua, "Jul-Sep")]:
    rows = (train["month"] > quarter - 3) & (train["month"] <= quarter) & (train["days_to_quarter_end"] <= 60)
    by_day = ramp[rows].groupby(train.loc[rows, "days_to_quarter_end"]).mean()
    left_ax.plot(by_day.index, by_day.values, color=colour, linewidth=2, label=label, solid_capstyle="round")
left_ax.invert_xaxis()
left_ax.set_xlabel("days until the quarter ends", color=grey, fontsize=9)
left_ax.set_title("Rates climb about 4% in the last 30 days of each quarter", fontsize=11, color=ink, loc="left", fontweight="bold")
left_ax.legend(frameon=False, fontsize=9, labelcolor=grey, loc="upper left")

weekly = drift.groupby(train["date"].dt.to_period("W").dt.start_time).mean().iloc[1:-1]
right_ax.plot(weekly.index, weekly.values, linestyle="none", marker="o", markersize=5, color=blue,
              markeredgecolor="white", markeredgewidth=1)
days = pd.date_range("2025-01-01", "2025-12-31")
years = (days - pd.Timestamp("2025-01-01")).days / 365
curve = (coef["years"] * years + coef["years_sq"] * years ** 2) * 100
seen = days <= train["date"].max()
right_ax.plot(days[seen], curve[seen], color=ink, linewidth=1.5)
right_ax.plot(days[~seen], curve[~seen], color=ink, linewidth=1.5, linestyle=(0, (4, 3)))
right_ax.annotate("fitted curve", (days[150], curve[150]), xytext=(8, -14), textcoords="offset points", fontsize=9, color=grey)
right_ax.annotate("carried into\nNov-Dec", (days[340], curve[340]), xytext=(-62, 4), textcoords="offset points", fontsize=9, color=grey)
right_ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
right_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
right_ax.set_title("A steady upward drift that speeds up (weekly average)", fontsize=11, color=ink, loc="left", fontweight="bold")

for ax in (left_ax, right_ax):
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0%")
    ax.grid(axis="y", color=grid, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=grey, labelsize=9, length=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(axis)

fig.tight_layout(w_pad=3)
fig.savefig("calendar_effects.png", facecolor="white")
print("\nsaved calendar_effects.png")
