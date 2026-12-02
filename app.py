"""Streamlit GUI for Customer Segmentation & Sales Prediction System."""
from pathlib import Path
import calendar
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "outputs"
FIG = OUT / "figures"

st.set_page_config(page_title="Customer & Sales Analytics", page_icon="📊", layout="wide")

@st.cache_data

def read_csv(name):
    path = OUT / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

@st.cache_data

def load_segments():
    path = OUT / "customer_segments.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)

st.sidebar.title("📊 Business Analytics")
st.sidebar.caption("Customer Segmentation & Sales Prediction")
page = st.sidebar.radio("Navigation", ["Home Dashboard", "Customer Segmentation", "Sales Prediction", "Model Evaluation", "Dataset Explorer", "Project Information"])

profile = read_csv("dataset_profile.csv")
segments = load_segments()
summary = read_csv("segment_summary.csv")
monthly = read_csv("monthly_sales.csv")
metrics = read_csv("sales_model_comparison.csv")

if page == "Home Dashboard":
    st.title("Customer Segmentation & Sales Prediction System")
    st.write("A Machine Learning-Based Business Analytics Project |  AI")
    if not profile.empty:
        p = profile.iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("Completed item rows", f"{int(p['Completed item rows used']):,}")
        b.metric("Unique customers", f"{int(p['Unique customers segmented']):,}")
        c.metric("Monthly records", f"{int(p['Monthly sales observations']):,}")
        d.metric("Product categories", f"{int(p['Unique product categories']):,}")
    else:
        st.warning("Project outputs are missing. Run `python main.py` first.")
    st.subheader("Project modules")
    x, y = st.columns(2)
    with x:
        st.markdown("### 👥 Customer Segmentation")
        st.write("RFM analysis and K-Means clustering identify groups of customers based on purchasing behaviour.")
        if (FIG / "customer_segments.png").exists():
            st.image(str(FIG / "customer_segments.png"), use_container_width=True)
    with y:
        st.markdown("### 📈 Sales Prediction")
        st.write("Historical monthly sales are analyzed using Linear Regression and Decision Tree Regression.")
        if (FIG / "monthly_sales_trend.png").exists():
            st.image(str(FIG / "monthly_sales_trend.png"), use_container_width=True)
    if not monthly.empty:
        monthly["Month"] = pd.to_datetime(monthly["Month"])
        st.subheader("Historical sales trend")
        st.plotly_chart(px.line(monthly, x="Month", y="Sales", markers=True, title="Monthly Sales"), use_container_width=True)

elif page == "Customer Segmentation":
    st.title("👥 Customer Segmentation")
    if segments.empty:
        st.error("Customer segment results not found. Run `python main.py` first.")
    else:
        st.caption("Customers are grouped using Recency, Frequency and Monetary (RFM) features with K-Means.")
        st.metric("Customers segmented", f"{len(segments):,}")
        if not summary.empty:
            st.subheader("Segment summary")
            st.dataframe(summary, use_container_width=True, hide_index=True)
            fig = px.bar(summary, x="Segment", y="Customers", color="Segment", title="Customers in Each Segment", text_auto=True)
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("Customer cluster visualization")
        fig = px.scatter(segments, x="Frequency", y="Monetary", color="Segment", hover_data=["Customer ID", "Recency", "Cluster"], title="RFM Customer Segments")
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Find a customer")
        customer_id = st.number_input("Enter Customer ID", min_value=0, step=1)
        found = segments[segments["Customer ID"] == customer_id]
        if not found.empty:
            st.dataframe(found, use_container_width=True, hide_index=True)
        elif customer_id:
            st.info("This customer ID is not present in the segmented results.")
        st.download_button("Download customer segments CSV", segments.to_csv(index=False).encode("utf-8"), "customer_segments.csv", "text/csv")

elif page == "Sales Prediction":
    st.title("📈 Sales Prediction")
    if monthly.empty:
        st.error("Monthly sales data not found. Run `python main.py` first.")
    else:
        monthly["Month"] = pd.to_datetime(monthly["Month"])
        st.write("Choose a future month and a regression model to estimate sales from the historical monthly data.")
        model_name = st.selectbox("Select prediction model", ["Linear Regression", "Decision Tree Regression"])
        min_date = (monthly["Month"].max() + pd.offsets.MonthBegin(1)).date()
        chosen = st.date_input("Select forecast month", value=min_date, min_value=min_date)
        chosen_month = pd.Timestamp(chosen).replace(day=1)
        first_month = monthly["Month"].min()
        time_index = (chosen_month.year - first_month.year) * 12 + chosen_month.month - first_month.month
        X = monthly[["Time_Index", "Month_Number", "Year"]]
        y = monthly["Sales"]
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree Regression": DecisionTreeRegressor(max_depth=3, random_state=42)
        }
        model = models[model_name]
        model.fit(X, y)
        input_row = pd.DataFrame({"Time_Index": [time_index], "Month_Number": [chosen_month.month], "Year": [chosen_month.year]})
        prediction = max(0.0, float(model.predict(input_row)[0]))
        st.subheader("Prediction result")
        st.metric(f"Estimated sales for {calendar.month_name[chosen_month.month]} {chosen_month.year}", f"{prediction:,.2f}")
        st.info("This is an educational baseline forecast trained on the supplied historical data. It is not a guarantee of actual future sales.")
        st.subheader("Historical monthly sales")
        st.plotly_chart(px.line(monthly, x="Month", y="Sales", markers=True), use_container_width=True)
        st.download_button("Download forecast result", pd.DataFrame([{"Forecast_Month": chosen_month.strftime("%Y-%m"), "Selected_Model": model_name, "Predicted_Sales": prediction}]).to_csv(index=False).encode("utf-8"), "sales_forecast.csv", "text/csv")

elif page == "Model Evaluation":
    st.title("🧪 Model Evaluation & Comparison")
    if metrics.empty:
        st.error("Model evaluation results not found. Run `python main.py` first.")
    else:
        st.write("Regression models are compared using MAE, MSE, RMSE and R².")
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        metric_choice = st.selectbox("Compare metric", ["MAE", "RMSE", "R2", "MSE"])
        st.plotly_chart(px.bar(metrics, x="Model", y=metric_choice, color="Model", title=f"Model comparison: {metric_choice}", text_auto=".3s"), use_container_width=True)
        pred = read_csv("sales_test_predictions.csv")
        if not pred.empty:
            pred["Month"] = pd.to_datetime(pred["Month"])
            st.subheader("Actual vs predicted sales (test set)")
            long = pred.melt(
                              id_vars=["Month"],
                              var_name="Series",
                              value_name="Value"
                            )
            st.plotly_chart(px.line(long, x="Month", y="Value", color="Series", markers=True), use_container_width=True)
        st.warning("A negative R² means the model did not outperform predicting the test-set mean. Interpret forecasts cautiously.")

elif page == "Dataset Explorer":
    st.title("🗂️ Dataset Explorer")
    st.write("The full transaction dataset is stored in the data folder as a compressed ZIP. The tables below show the processed project outputs.")
    file_options = {
        "Customer Segments": "customer_segments.csv",
        "Monthly Sales": "monthly_sales.csv",
        "Segment Summary": "segment_summary.csv",
        "Model Comparison": "sales_model_comparison.csv",
        "K-Means Evaluation": "kmeans_k_evaluation.csv",
        "Cleaned Data Sample": "cleaned_data_sample.csv"
    }
    label = st.selectbox("Select a processed dataset", list(file_options))
    data = read_csv(file_options[label])
    if data.empty:
        st.info("This output is not available yet. Run `python main.py` to generate it.")
    else:
        st.write(f"Rows: {len(data):,} | Columns: {len(data.columns)}")
        st.dataframe(data.head(1000), use_container_width=True, hide_index=True)
        st.download_button("Download selected CSV", data.to_csv(index=False).encode("utf-8"), file_options[label], "text/csv")

else:
    st.title("ℹ️ Project Information")
    st.markdown("""
    **Project:** Customer Segmentation & Sales Prediction System  
    **Course:**  AI  
    **Semester:** 3rd Semester

    **Group Members**
    - Ghulam Mustafa — 74106
    - Muhammad Ali — 73852
    - Muhammad Ayaan — 74107

    **Machine Learning techniques**
    - Unsupervised Learning: K-Means Clustering
    - Supervised Learning: Linear Regression and Decision Tree Regression
    - RFM customer analysis, feature scaling, chronological train-test evaluation

    **Technologies:** Python, Pandas, NumPy, Scikit-learn, Streamlit and Plotly.

    **Dataset note:** The supplied Pakistan Largest Ecommerce Dataset supports both modules. The dataset's historical records end in 2018, so forecasts are extrapolations from historical data, not current market predictions.
    """)
    report = OUT / "final_project_report.txt"
    if report.exists():
        with st.expander("View final analytical report"):
            st.text(report.read_text(encoding="utf-8"))

st.sidebar.divider()
st.sidebar.caption("AI | 3rd Semester")
st.sidebar.caption("Machine Learning Business Analytics")
