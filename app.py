import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------------------------------
# PAGE CONFIG
# ---------------------------------
st.set_page_config(page_title="AI Business Intelligence System", layout="wide")
st.title("📊 AI-Powered Business Intelligence System")
st.sidebar.subheader("📂 Upload Sales Data (Optional)")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])


# ---------------------------------
# LOAD DATA
# ---------------------------------
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df["date"] = pd.to_datetime(df["date"])
    df["revenue"] = df["sales"] * df["price"]
    return df

if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    df = load_data("data/sales.csv")


# ---------------------------------
# SIDEBAR FILTERS
# ---------------------------------
st.sidebar.header("🔍 Filters")

product_filter = st.sidebar.selectbox(
    "Select Product",
    ["All"] + sorted(df["product"].unique().tolist())
)

region_filter = st.sidebar.selectbox(
    "Select Region",
    ["All"] + sorted(df["region"].unique().tolist())
)

if product_filter != "All":
    df = df[df["product"] == product_filter]

if region_filter != "All":
    df = df[df["region"] == region_filter]
model_choice = st.sidebar.selectbox(
    "Select Forecast Model",
    ["Linear Regression"]
)


# ---------------------------------
# BUSINESS KPIs (DAY 1)
# ---------------------------------
total_revenue = int(df["revenue"].sum())
total_sales = int(df["sales"].sum())
avg_daily_sales = int(df.groupby("date")["sales"].sum().mean())

col1, col2, col3 = st.columns(3)
col1.metric("💰 Total Revenue", f"₹ {total_revenue}")
col2.metric("📦 Total Units Sold", total_sales)
col3.metric("📊 Avg Daily Sales", avg_daily_sales)

# ---------------------------------
# SALES TREND (DAY 1)
# ---------------------------------
st.subheader("📈 Sales Trend Over Time")

daily_sales = df.groupby("date")["sales"].sum().reset_index()
fig = px.line(daily_sales, x="date", y="sales", markers=True)
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------
# PRODUCT PERFORMANCE (DAY 2)
# ---------------------------------
st.subheader("🏆 Product Performance")

product_perf = df.groupby("product")["sales"].sum().reset_index()
fig2 = px.bar(product_perf, x="product", y="sales", color="product")
st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------
# REGION PERFORMANCE (DAY 2)
# ---------------------------------
st.subheader("🌍 Region Performance")

region_perf = df.groupby("region")["sales"].sum().reset_index()
fig3 = px.bar(region_perf, x="region", y="sales", color="region")
st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------
# AI-LIKE BUSINESS INSIGHTS (DAY 2)
# ---------------------------------
st.subheader("🧠 Automated Business Insights")

trend = daily_sales["sales"].pct_change().mean()

top_product = product_perf.sort_values("sales", ascending=False).iloc[0]["product"]
top_region = region_perf.sort_values("sales", ascending=False).iloc[0]["region"]

if trend > 0:
    st.success(
        f"📈 Overall sales are increasing.\n\n"
        f"👉 Top product: **{top_product}**\n\n"
        f"👉 Best performing region: **{top_region}**\n\n"
        f"💡 Recommendation: Consider increasing inventory and marketing spend."
    )
else:
    st.warning(
        f"📉 Overall sales are declining.\n\n"
        f"👉 Top product: **{top_product}**\n\n"
        f"👉 Best performing region: **{top_region}**\n\n"
        f"💡 Recommendation: Review pricing strategy and promotions."
    )
# ---------------------------------
# ADVANCED FORECASTING MODULE 
# ---------------------------------
st.subheader("🔮 Advanced Demand Forecast (Next 7 Days)")

forecast_df = df.groupby("date")["sales"].sum().reset_index()
forecast_df["day_number"] = np.arange(len(forecast_df))

X = forecast_df[["day_number"]]
y = forecast_df["sales"]

# Train model
# Train model
model = LinearRegression()
model.fit(X, y)

# Create future days
future_days = np.arange(len(df), len(df) + 30).reshape(-1, 1)
future_predictions = model.predict(future_days)

# Create forecast dataframe
future_df = pd.DataFrame({
    "Day": future_days.flatten(),
    "Predicted_Sales": future_predictions
})

st.subheader("📊 Forecast Output")
st.write(future_df)

# 🔽 PASTE DOWNLOAD BUTTON RIGHT HERE
st.download_button(
    label="📥 Download Forecast CSV",
    data=future_df.to_csv(index=False),
    file_name="forecast_output.csv",
    mime="text/csv"
)


# In-sample prediction (for error calculation)
y_pred_train = model.predict(X)

# Error Metrics
mae = mean_absolute_error(y, y_pred_train)
rmse = np.sqrt(mean_squared_error(y, y_pred_train))

col1, col2 = st.columns(2)
col1.metric("📉 MAE (Error)", round(mae, 2))
col2.metric("📊 RMSE (Error)", round(rmse, 2))

# Future prediction
future_days = 7
future_day_numbers = np.arange(len(forecast_df), len(forecast_df) + future_days).reshape(-1, 1)

future_predictions = model.predict(future_day_numbers)

last_date = forecast_df["date"].max()
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=future_days)

future_df = pd.DataFrame({
    "date": future_dates,
    "predicted_sales": future_predictions
})

# Combine actual + predicted
fig_forecast = px.line(forecast_df, x="date", y="sales", title="Actual vs Forecast")
fig_forecast.add_scatter(
    x=future_df["date"],
    y=future_df["predicted_sales"],
    mode='lines+markers',
    name="Forecast"
)

st.plotly_chart(fig_forecast, use_container_width=True)

# ---------------------------------
# RISK & TREND ANALYSIS
# ---------------------------------
st.subheader("🧠 Forecast Intelligence Engine")

avg_future_sales = np.mean(future_predictions)
avg_past_sales = np.mean(y)

sales_volatility = np.std(y)

if avg_future_sales > avg_past_sales:
    trend_msg = "📈 Demand expected to increase."
else:
    trend_msg = "📉 Demand expected to decrease."

if sales_volatility > 40:
    risk_msg = "⚠ High volatility detected. Inventory risk is HIGH."
else:
    risk_msg = "✅ Stable demand pattern detected."

st.info(f"""
**Forecast Summary**

{trend_msg}

Average Past Sales: {round(avg_past_sales,2)}

Expected Future Sales: {round(avg_future_sales,2)}

Sales Volatility: {round(sales_volatility,2)}

{risk_msg}

💡 Manager Recommendation:
Adjust production and marketing strategy accordingly.
""")
