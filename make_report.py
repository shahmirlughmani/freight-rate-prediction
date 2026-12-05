"""Builds report.pdf from the result files. Run after compare.py, score.py, explore.py,
ablation.py and check_unseen_cities.py."""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

raw_train = pd.read_csv("data/train_test.csv")
raw_val = pd.read_csv("data/validation.csv")
train = pd.read_csv("cleaned_train_test.csv")
results = pd.concat([pd.read_csv(p) for p in sorted(Path("results").glob("*.csv"))])
summary = results.groupby("model")[["mae", "rmse", "mape"]].mean().sort_values("mae")
by_window = results.pivot(index="model", columns="test_months", values="mae").loc[summary.index]
bias = results.pivot(index="model", columns="test_months", values="bias_pct").loc[summary.index]
ablation = pd.read_csv("ablation.csv")
cities = pd.read_csv("unseen_cities_check.csv")
final = pd.read_csv("validation_predictions.csv")
december = pd.read_csv("data/december_chart_inputs.csv")
scorer_chart = "scorer_results/candidate_december.png"
chart_width, chart_height = ImageReader(scorer_chart).getSize()

best = summary.index[0]
names = {"lightgbm": "LightGBM, two-part", "random_forest": "Random forest, two-part", "polynomial": "Polynomial ridge"}
month = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
window_order = ["6-7", "7-8", "8-9", "9-10"]


def window_label(key):
    a, b = (int(m) for m in key.split("-"))
    return f"{month[a]}-{month[b]}"


ink, grey, rule, shade = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#d9d9d9"), colors.HexColor("#f3f3f3")
title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=ink, spaceAfter=2)
sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=10, leading=14, textColor=grey, spaceAfter=10)
h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=ink, spaceBefore=13, spaceAfter=5)
body = ParagraphStyle("body", fontName="Helvetica", fontSize=9.8, leading=14.2, textColor=ink, spaceAfter=6)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)
cell = ParagraphStyle("cell", fontName="Helvetica", fontSize=8.8, leading=11.6, textColor=ink)
head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold")
caption = ParagraphStyle("caption", fontName="Helvetica", fontSize=8.6, leading=11.5, textColor=grey, spaceBefore=3, spaceAfter=8)


def table(rows, widths):
    data = [[Paragraph(str(c), head) for c in rows[0]]] + [[Paragraph(str(c), cell) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), shade), ("LINEBELOW", (0, 0), (-1, -1), 0.5, rule),
        ("LINEABOVE", (0, 0), (-1, 0), 0.5, rule), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    t.setStyle(TableStyle(style))
    return t


neg_t, neg_v = (raw_train["weight"] < 0).sum(), (raw_val["weight"] < 0).sum()
miss_w_t, miss_w_v = raw_train["weight"].isna().sum(), raw_val["weight"].isna().sum()
miss_m_t, miss_m_v = raw_train["market_index"].isna().sum(), raw_val["market_index"].isna().sum()
removed = len(raw_train) - len(train)
train_cities = set(raw_train["pickup"]) | set(raw_train["delivery"])
new_cities = (set(raw_val["pickup"]) | set(raw_val["delivery"])) - train_cities
touch = (raw_val["pickup"].isin(new_cities) | raw_val["delivery"].isin(new_cities)).mean()
unseen, seen = cities["mae_city_unseen"].mean(), cities["mae_city_seen"].mean()
b = summary.loc[best]
worst_bias = bias.loc[best].abs().max()
first, straight, split_only, curve_only, last = (ablation.iloc[i] for i in [0, 2, 3, 4, 5])

story = [
    Paragraph("Freight rate prediction", title),
    Paragraph("Validation approach and December prediction chart &nbsp;|&nbsp; ML Engineer assessment &nbsp;|&nbsp; Shahmir Lughmani", sub),

    Paragraph(
        f"The model predicts the log of rate per mile and multiplies by distance. The final model is a straight-line "
        f"model for the calendar effects with LightGBM trained on its errors. On four time-ordered test windows its "
        f"mean absolute error is <b>${b['mae']:.2f}</b> (<b>{b['mape']:.2f}%</b>) against an average rate of about "
        f"${train['posted_rate'].mean():,.0f}, and its bias stays within {worst_bias:.1f}% in every window. "
        f"<font name='Courier'>validation_predictions.csv</font> holds its predictions for all {len(final):,} validation loads.", body),

    Paragraph("1. Validating the data", h2),
    Paragraph(
        "Before modelling I checked both files for duplicates, missing and impossible values, label outliers, "
        "consistent city coordinates, and differences between the training and validation files. "
        "There were no duplicate loads, no zero or negative distances or rates, and every city has one set of coordinates. "
        "The issues that did turn up:", body),
    table([
        ["Issue", "Where", "Action"],
        ["Negative weights", f"{neg_t} training rows, {neg_v} validation rows",
         "A sign error: the sizes match the positive weights. Absolute value used."],
        ["Missing weight", f"{miss_w_t} / {miss_w_v} rows", "Filled with the training median for that equipment type."],
        ["Missing market index", f"{miss_m_t} / {miss_m_v} rows", "Filled with the average of the same day."],
        ["Corrupted rates", f"{removed} training rows ({removed / len(raw_train):.1%})",
         "Removed. Each is under half or over twice the typical rate for its distance and equipment. Every other row is "
         "within 27% of it. Rate per mile falls with distance, so the rule compares a load with loads of similar length."],
        ["quote_signal", "Every row",
         "Not used. It copies rate per mile in five months, is its mirror image in four, and is unrelated to it in August. "
         "Its sign cannot be known for a future month. In validation it has no correlation with distance (0.02), which "
         "rate per mile always has, so it carries nothing there."],
        ["Cities missing from training", f"{len(new_cities)} cities, {touch:.0%} of validation rows",
         "Geography enters as coordinates, not city names, so a new city is priced from its neighbours."],
    ], [1.45, 1.75, 3.7]),

    Paragraph("2. Splitting and validating", h2),
    Paragraph(
        "The training file covers 1 January to 31 October 2025 and the validation file 1 November to 31 December. "
        "Every prediction is a forecast of later dates, so the data is split by time, never at random. A random split "
        "puts loads from the same days on both sides. The model is then scored on days whose market level, drift and "
        "position in the quarter it has already seen, which says nothing about November and December.", body),
    Paragraph(
        "I used four expanding windows. Each trains on everything up to a month and is tested on the two months after it, "
        "the same shape as training on January-October and predicting November-December. Three of the four test blocks "
        "contain a quarter-end month, as December is. Model and feature choices were made on the average over the windows, "
        "and the chosen model was then retrained on all ten months. Errors are in dollars on rows that passed the outlier check.", body),
]

rows = [["Model"] + [f"Train Jan-{month[int(k.split('-')[0]) - 1]}<br/>Test {window_label(k)}" for k in window_order] + ["Average", "RMSE", "MAPE"]]
for m in summary.index:
    rows.append([f"<b>{names[m]}</b>" if m == best else names[m]] + [f"${by_window.loc[m, k]:.2f}" for k in window_order]
                + [f"<b>${summary.loc[m, 'mae']:.2f}</b>" if m == best else f"${summary.loc[m, 'mae']:.2f}",
                   f"${summary.loc[m, 'rmse']:.2f}", f"{summary.loc[m, 'mape']:.2f}%"])
story += [
    KeepTogether([
        table(rows, [1.5, 0.94, 0.94, 0.94, 0.94, 0.64, 0.5, 0.5]),
        Paragraph("Mean absolute error by test window, then the averages over the four windows. The final model is in bold. "
                  "Its error is the same size in every window.", caption),
    ]),
    Paragraph("Two further checks covered what the windows cannot:", body),
    Paragraph(
        f"<b>Unseen cities.</b> I hid eight random training cities at a time, trained on loads that do not touch them and "
        f"scored loads that do. Error on those loads was ${unseen:.2f}, against ${seen:.2f} when the model had seen the "
        f"cities. A new city costs about ${unseen - seen:.0f} a load.", bullet, bulletText="-"),
    Paragraph(
        "<b>Calendar effects.</b> The windows only reward a model that carries two patterns forward in time (figure below). "
        "Rates climb about 4% through the last 30 days of March, June and September and reset the next day. "
        "Rates also drift upward all year and the drift speeds up. Trees cannot predict past their training dates, "
        "so both patterns are carried by the straight-line part of the model.", bullet, bulletText="-"),
    Image("calendar_effects.png", width=6.9 * inch, height=6.9 * inch * 4.2 / 11),
    Paragraph(
        "Left: rate against days to quarter end, one line per quarter, other effects removed. "
        "Right: weekly average drift with the fitted curve, extended over the validation months.", caption),
]

rows = [["Row", "Step", "MAE", "MAPE", "Largest window bias"]]
for _, r in ablation.iterrows():
    step = r["step"][2].upper() + r["step"][3:]
    rows.append([r["step"][0], step, f"${r['mae']:.2f}", f"{r['mape']:.2f}%", f"{r['largest_window_bias_pct']:+.2f}%"])
story += [
    KeepTogether([
        Paragraph("What each decision was worth", h2),
        Paragraph(
            f"Rows 1 to 3 each add one change to the row above, scored on the same four windows. The last three rows "
            f"all start from row 3. Together the changes take the error from ${first['mae']:.2f} to ${last['mae']:.2f}.", body),
        table(rows, [0.5, 3.3, 0.8, 0.8, 1.5]),
        Paragraph(
            f"Neither the market split (${split_only['mae']:.2f}) nor the curved trend (${curve_only['mae']:.2f}) beats row 3 "
            f"(${straight['mae']:.2f}) alone: one under-predicts by up to {abs(split_only['largest_window_bias_pct']):.1f}%, "
            f"the other over-predicts by up to {abs(curve_only['largest_window_bias_pct']):.1f}%. Together the bias falls to "
            f"{abs(last['largest_window_bias_pct']):.1f}% and the error to ${last['mae']:.2f}.", caption),
    ]),

    KeepTogether([
        Paragraph("3. December prediction chart", h2),
        Image(scorer_chart, width=6.9 * inch, height=6.9 * inch * chart_height / chart_width),
        Paragraph(
            f"<font name='Courier'>candidate_december.png</font>, produced by the provided <font name='Courier'>score.py</font> "
            f"from the completed <font name='Courier'>data/december_chart_inputs.csv</font>. The scorer validated both prediction "
            f"files. The predicted rate goes from ${december['predicted_rate'].iloc[0]:,.0f} on 1 December to "
            f"${december['predicted_rate'].iloc[-1]:,.0f} on 31 December.", caption),
    ]),
    Paragraph(
        "The chart inputs have no coordinates or market index. Coordinates are looked up by city name, and each day's "
        "market index is the average of that day's loads in the validation file. The line shows the three calendar "
        "effects the model has learned: the weekly cycle of the market index, which peaks on Thursdays, the upward "
        "drift, and the quarter-end rise into 31 December, which is smaller for dry van than for flatbed or reefer.", body),

    Paragraph("4. Limits", h2),
    Paragraph(
        f"The drift is extrapolated two months past the training data. It held to within {worst_bias:.1f}% on all four "
        f"windows, but it is the largest assumption in the predictions.", bullet, bulletText="-"),
    Paragraph(
        "December as a quarter end is inferred from March, June and September. There is no earlier December in the data to confirm it.",
        bullet, bulletText="-"),
    Paragraph(
        f"{removed / len(raw_train):.1%} of training rates are corrupted. If the validation labels contain the same kind of rows, "
        f"no model can predict them and the measured error will be higher than the figures above.", bullet, bulletText="-"),
]

SimpleDocTemplate(
    "report.pdf", pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch, topMargin=0.65 * inch, bottomMargin=0.65 * inch,
    title="Freight rate prediction: validation approach and December prediction chart", author="Shahmir Lughmani",
).build(story)
print("saved report.pdf")
