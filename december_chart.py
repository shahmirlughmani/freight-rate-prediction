import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

dec = pd.read_csv("december_chart_predictions.csv", parse_dates=["date"])
lane = dec.iloc[0]

blue, ink, grey, grid, axis = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

fig, ax = plt.subplots(figsize=(9, 4.6), dpi=200)
ax.plot(dec["date"], dec["predicted_rate"], color=blue, linewidth=2, marker="o", markersize=6,
        markeredgecolor="white", markeredgewidth=1.5, solid_capstyle="round", solid_joinstyle="round", clip_on=False)

first, last = dec.iloc[0], dec.iloc[-1]
ax.annotate(f"${first['predicted_rate']:,.0f}", (first["date"], first["predicted_rate"]), xytext=(0, -16),
            textcoords="offset points", ha="center", fontsize=9, color=ink)
ax.annotate(f"${last['predicted_rate']:,.0f}", (last["date"], last["predicted_rate"]), xytext=(0, 9),
            textcoords="offset points", ha="center", fontsize=9, color=ink)

ax.set_title(f"Predicted rate for each day of December 2025\n", fontsize=13, color=ink, loc="left", fontweight="bold")
ax.text(0, 1.03, f"{lane['pickup']} to {lane['delivery']}, {lane['distance']:.0f} miles, {lane['equipment']}, {lane['weight']:,.0f} lb",
        transform=ax.transAxes, fontsize=10, color=grey)

ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
ax.xaxis.set_major_formatter(mdates.DateFormatter("Mon %b %d"))
ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
low, high = dec["predicted_rate"].min(), dec["predicted_rate"].max()
ax.set_ylim(low - 0.12 * (high - low), high + 0.12 * (high - low))
ax.grid(axis="y", color=grid, linewidth=1)
ax.set_axisbelow(True)
ax.tick_params(colors=grey, labelsize=9, length=0)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(axis)

fig.tight_layout()
fig.savefig("december_chart.png", facecolor="white")
print("saved december_chart.png")
print(dec[["date", "predicted_rate"]].to_string(index=False))
