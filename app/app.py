from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Anomaly Meter Detection", layout="wide")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "flagged_meters.csv"


@st.cache_data(ttl=300)
def load_data():
    if not DATA_PATH.is_file():
        return None
    return pd.read_csv(DATA_PATH, parse_dates=["date"])


df = load_data()
if df is None:
    st.title("Anomaly Meter Detection")
    st.info("No model results found yet. Add the required input tables to data/, then run the feature and training scripts.")
    st.code("python src/feature_engineering.py\npython src/train_model.py\nstreamlit run app/app.py", language="bash")
    st.stop()

required_columns = {
    "deployment_id", "date", "total_kwh", "zero_hours", "night_ratio",
    "baseline_dev", "anomaly_score", "is_flagged",
}
missing_columns = required_columns.difference(df.columns)
if missing_columns:
    st.error(f"Results file is missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()
if df.empty:
    st.info("The results file contains no meter-day records.")
    st.stop()

st.title("Anomaly Meter Detection")
st.caption("Usage-pattern monitoring to help prioritize meter reviews. An anomaly is a signal for investigation, not proof of theft.")

with st.sidebar:
    st.header("Filters")
    filtered = df.copy()
    if "Region" in filtered.columns:
        regions = st.multiselect("Region", sorted(filtered["Region"].dropna().unique()))
        if regions:
            filtered = filtered[filtered["Region"].isin(regions)]
    if "Household type" in filtered.columns:
        household_types = st.multiselect("Household type", sorted(filtered["Household type"].dropna().unique()))
        if household_types:
            filtered = filtered[filtered["Household type"].isin(household_types)]
    date_min = filtered["date"].min().date()
    date_max = filtered["date"].max().date()
    date_range = st.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
        filtered = filtered[filtered["date"].dt.date.between(start_date, end_date)]

if filtered.empty:
    st.warning("No meter-day records match these filters. Adjust a filter to continue.")
    st.stop()

n_records = len(filtered)
n_meters = filtered["deployment_id"].nunique()
flagged_days = int(filtered["is_flagged"].sum())
flag_rate = flagged_days / n_records
avg_daily_kwh = filtered["total_kwh"].mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Meter-days analyzed", f"{n_records:,}", border=True)
k2.metric("Meters in view", f"{n_meters:,}", border=True)
k3.metric("Flagged meter-days", f"{flagged_days:,}", border=True)
k4.metric("Flag rate", f"{flag_rate:.1%}", border=True)

st.caption(f"Average consumption in the selected view: {avg_daily_kwh:.2f} kWh per meter-day")

left, right = st.columns(2)
with left:
    st.subheader("Flagged meter-days by region")
    if "Region" in filtered.columns:
        region_counts = (
            filtered.groupby("Region", dropna=False)["is_flagged"]
            .sum().rename("Flagged meter-days").reset_index()
            .sort_values("Flagged meter-days", ascending=False)
        )
        fig_region = px.bar(region_counts, x="Region", y="Flagged meter-days", color="Region", color_discrete_sequence=["#4F46E5", "#0F766E", "#D97706", "#7C3AED", "#0284C7"])
        fig_region.update_layout(showlegend=False, margin=dict(l=8, r=8, t=12, b=8))
        st.plotly_chart(fig_region, width="stretch", alt="Flagged meter-day counts across the selected regions")
    else:
        st.info("Region data is not available in the results file.")

with right:
    st.subheader("Records by household type")
    if "Household type" in filtered.columns:
        type_counts = filtered.groupby("Household type", dropna=False).size().rename("Meter-days").reset_index()
        type_counts["Household type"] = type_counts["Household type"].fillna("Unknown")
        fig_type = px.bar(type_counts, x="Household type", y="Meter-days", color="Household type", color_discrete_sequence=["#0F766E", "#4F46E5", "#D97706", "#7C3AED", "#0284C7"])
        fig_type.update_layout(showlegend=False, margin=dict(l=8, r=8, t=12, b=8))
        st.plotly_chart(fig_type, width="stretch", alt="Meter-day record counts by household type")
    else:
        st.info("Household type is not available in the results file.")

st.subheader("Consumption trend")
monthly = filtered.assign(month=filtered["date"].dt.to_period("M").dt.to_timestamp()).groupby("month").agg(
    average_kwh=("total_kwh", "mean"), flagged_days=("is_flagged", "sum")
).reset_index()
fig_trend = px.line(monthly, x="month", y="average_kwh", markers=True, color_discrete_sequence=["#4F46E5"])
fig_trend.update_traces(name="Average daily consumption", showlegend=True)
fig_trend.update_layout(xaxis_title="Month", yaxis_title="Average kWh per meter-day", margin=dict(l=8, r=8, t=12, b=8))
st.plotly_chart(fig_trend, width="stretch", alt="Average daily electricity consumption over time for the selected filters")

st.subheader("Meters with the most flagged days")
meter_summary = (
    filtered.groupby("deployment_id")
    .agg(flagged_days=("is_flagged", "sum"), avg_score=("anomaly_score", "mean"))
    .sort_values(["flagged_days", "avg_score"], ascending=False)
    .reset_index()
)
st.dataframe(meter_summary.head(10), hide_index=True, alt="Top ten meters ranked by flagged days and average anomaly score")

st.subheader("Compare a meter with its usual usage")
selected_meter = st.selectbox("Select a meter", meter_summary["deployment_id"].tolist())
meter_df = filtered[filtered["deployment_id"] == selected_meter].sort_values("date").copy()
range_col, tolerance_col = st.columns(2)
with range_col:
    lookback = st.slider("Baseline history (prior readings)", min_value=3, max_value=14, value=7)
with tolerance_col:
    tolerance_pct = st.slider("Normal-range tolerance (%)", min_value=5, max_value=50, value=20, step=5)

meter_df["normal_center"] = meter_df["total_kwh"].shift(1).rolling(window=lookback, min_periods=3).mean()
margin = tolerance_pct / 100
meter_df["normal_lower"] = (meter_df["normal_center"] * (1 - margin)).clip(lower=0)
meter_df["normal_upper"] = meter_df["normal_center"] * (1 + margin)
meter_df["outside_normal"] = (
    (meter_df["total_kwh"] < meter_df["normal_lower"])
    | (meter_df["total_kwh"] > meter_df["normal_upper"])
) & meter_df["normal_center"].notna()

outside_count = int(meter_df["outside_normal"].sum())
st.metric("Readings outside the selected normal range", outside_count)
st.caption(f"Reference band = prior {lookback} available readings ±{tolerance_pct}%. It is a configurable comparison, not a validated theft threshold.")

fig_usage = px.line(meter_df, x="date", y="total_kwh", markers=True, color_discrete_sequence=["#0F766E"])
fig_usage.add_scatter(x=meter_df["date"], y=meter_df["normal_lower"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip", name="Normal range lower bound")
fig_usage.add_scatter(x=meter_df["date"], y=meter_df["normal_upper"], mode="lines", line=dict(color="rgba(79,70,229,0.65)", dash="dash"), fill="tonexty", fillcolor="rgba(79,70,229,0.12)", name=f"Normal range (±{tolerance_pct}%)")
fig_usage.add_scatter(x=meter_df["date"], y=meter_df["normal_center"], mode="lines", line=dict(color="#D97706", dash="dot"), name=f"Prior {lookback}-reading average")
outside_points = meter_df[meter_df["outside_normal"]]
fig_usage.add_scatter(x=outside_points["date"], y=outside_points["total_kwh"], mode="markers", marker=dict(color="#D97706", size=10, symbol="circle-open"), name="Outside normal range")
flagged_points = meter_df[meter_df["is_flagged"]]
fig_usage.add_scatter(x=flagged_points["date"], y=flagged_points["total_kwh"], mode="markers", marker=dict(color="#7C3AED", size=11, symbol="x"), name="Model flagged")
fig_usage.update_layout(xaxis_title="Date", yaxis_title="Daily consumption (kWh)", margin=dict(l=8, r=8, t=12, b=8))
st.plotly_chart(fig_usage, width="stretch", alt=f"Daily consumption for meter {selected_meter}, with a configurable normal band and flagged readings")

with st.expander("Review feature values"):
    st.dataframe(meter_df[["date", "total_kwh", "zero_hours", "night_ratio", "baseline_dev", "anomaly_score", "is_flagged", "outside_normal"]], hide_index=True, alt="Consumption features, model scores, and normal-range comparison for the selected meter")
