"""Customer Segmentation & Sales Prediction System
AI | 3rd Semester

Run: python main.py
The program reads the supplied Pakistan Largest Ecommerce Dataset ZIP file,
performs RFM customer segmentation with K-Means, and compares regression
models for monthly sales prediction.
"""
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "pakistan_ecommerce_dataset.zip"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
RANDOM_STATE = 42
K_RANGE = range(2, 9)

REQUIRED_COLUMNS = [
    "status", "created_at", "price", "qty_ordered", "grand_total",
    "increment_id", "category_name_1", "payment_method", "Customer ID"
]


def load_and_clean_data():
    """Load the compressed CSV and perform basic cleaning."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}\nPlace the supplied ZIP in the data folder.")

    print("[1/7] Loading dataset (this may take a few minutes)...")
    df = pd.read_csv(DATA_PATH, compression="zip", usecols=REQUIRED_COLUMNS, low_memory=False)
    original_rows = len(df)
    df = df.dropna(how="all").copy()
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", format="%m/%d/%Y")
    for col in ["price", "qty_ordered", "grand_total", "Customer ID", "increment_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["status"] = df["status"].astype("string").str.strip().str.lower()
    df = df.dropna(subset=["created_at", "Customer ID", "increment_id", "grand_total"])
    df = df[(df["grand_total"] > 0) & (df["qty_ordered"].fillna(0) > 0)]

    # Completed orders are used to avoid treating cancelled/refunded orders as sales.
    valid = df[df["status"] == "complete"].copy()
    if valid.empty:
        raise ValueError("No rows with status='complete' were found in the dataset.")

    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df.head(1000).to_csv(OUTPUT_DIR / "cleaned_data_sample.csv", index=False)
    print(f"    Original rows: {original_rows:,}; usable completed item rows: {len(valid):,}")
    return valid


def customer_segmentation(df):
    """Build customer-level RFM features and cluster customers using K-Means."""
    print("[2/7] Creating customer RFM features...")
    snapshot_date = df["created_at"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("Customer ID").agg(
        Recency=("created_at", lambda x: (snapshot_date - x.max()).days),
        Frequency=("increment_id", "nunique"),
        Monetary=("grand_total", "sum")
    ).reset_index()
    rfm = rfm.replace([np.inf, -np.inf], np.nan).dropna()
    rfm = rfm[(rfm["Frequency"] > 0) & (rfm["Monetary"] > 0)].copy()
    if len(rfm) < 10:
        raise ValueError("Not enough customers for K-Means clustering.")

    # Log transform reduces the effect of highly skewed frequency and spending.
    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    features["Frequency"] = np.log1p(features["Frequency"])
    features["Monetary"] = np.log1p(features["Monetary"])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    print("[3/7] Testing K values (2 to 8)...")
    evaluation = []
    for k in K_RANGE:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(scaled)
        evaluation.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(scaled, labels, sample_size=min(10000, len(rfm)), random_state=RANDOM_STATE)})
    eval_df = pd.DataFrame(evaluation)
    eval_df.to_csv(OUTPUT_DIR / "kmeans_k_evaluation.csv", index=False)
    best_k = int(eval_df.loc[eval_df["silhouette"].idxmax(), "k"])

    final_model = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    rfm["Cluster"] = final_model.fit_predict(scaled)

    # Give clusters understandable names using relative RFM averages.
    means = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    recency_mid = means["Recency"].median()
    frequency_mid = means["Frequency"].median()
    monetary_mid = means["Monetary"].median()
    names = {}
    for cluster, row in means.iterrows():
        if row["Recency"] <= recency_mid and row["Frequency"] >= frequency_mid and row["Monetary"] >= monetary_mid:
            name = "Best Customers"
        elif row["Recency"] > recency_mid and row["Frequency"] < frequency_mid:
            name = "At Risk / Inactive"
        elif row["Frequency"] >= frequency_mid:
            name = "Loyal Customers"
        else:
            name = "Regular / New Customers"
        names[int(cluster)] = name
    rfm["Segment"] = rfm["Cluster"].map(names)
    rfm.to_csv(OUTPUT_DIR / "customer_segments.csv", index=False)
    summary = rfm.groupby(["Cluster", "Segment"]).agg(
        Customers=("Customer ID", "count"),
        Avg_Recency_Days=("Recency", "mean"),
        Avg_Orders=("Frequency", "mean"),
        Avg_Spending=("Monetary", "mean")
    ).reset_index()
    summary.to_csv(OUTPUT_DIR / "segment_summary.csv", index=False)

    # K selection plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(eval_df["k"], eval_df["inertia"], marker="o")
    axes[0].set(title="Elbow Method", xlabel="Number of clusters (k)", ylabel="Inertia")
    axes[1].plot(eval_df["k"], eval_df["silhouette"], marker="o")
    axes[1].set(title="Silhouette Score", xlabel="Number of clusters (k)", ylabel="Silhouette score")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "k_selection.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Segment", palette="tab10", alpha=0.75, ax=ax)
    ax.set(title=f"Customer Segments using K-Means (k={best_k})", xlabel="Number of Orders", ylabel="Total Customer Spending")
    fig.tight_layout(); fig.savefig(FIGURE_DIR / "customer_segments.png", dpi=160); plt.close(fig)

    print(f"    Customers segmented: {len(rfm):,}; selected k: {best_k}")
    return rfm, summary, best_k, float(eval_df.loc[eval_df["k"] == best_k, "silhouette"].iloc[0])


def sales_prediction(df):
    """Aggregate monthly sales and compare Linear and Decision Tree Regression."""
    print("[4/7] Preparing monthly sales data...")
    sales = df.set_index("created_at").resample("MS")["grand_total"].sum().reset_index()
    sales.columns = ["Month", "Sales"]
    sales = sales[sales["Sales"] > 0].copy().sort_values("Month")
    sales["Time_Index"] = np.arange(len(sales))
    sales["Month_Number"] = sales["Month"].dt.month
    sales["Year"] = sales["Month"].dt.year
    sales.to_csv(OUTPUT_DIR / "monthly_sales.csv", index=False)
    if len(sales) < 8:
        raise ValueError("Not enough monthly observations for a reliable train/test comparison.")

    X = sales[["Time_Index", "Month_Number", "Year"]]
    y = sales["Sales"]
    split_index = max(4, int(len(sales) * 0.8))
    if split_index >= len(sales):
        split_index = len(sales) - 1
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    print("[5/7] Training regression models (chronological 80/20 split)...")
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regression": DecisionTreeRegressor(max_depth=3, random_state=RANDOM_STATE)
    }
    results, predictions = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        results.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "MSE": mean_squared_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2": r2_score(y_test, pred) if len(y_test) > 1 else np.nan
        })
    metrics = pd.DataFrame(results).sort_values("RMSE")
    metrics.to_csv(OUTPUT_DIR / "sales_model_comparison.csv", index=False)

    pred_df = sales.iloc[split_index:][["Month", "Sales"]].copy()
    for name, pred in predictions.items():
        pred_df[name] = pred
    pred_df.to_csv(OUTPUT_DIR / "sales_test_predictions.csv", index=False)

    # Fit the best model on all observations to estimate the next month.
    best_name = str(metrics.iloc[0]["Model"])
    best_model = models[best_name]
    best_model.fit(X, y)
    next_date = sales["Month"].max() + pd.offsets.MonthBegin(1)
    next_x = pd.DataFrame({
        "Time_Index": [len(sales)],
        "Month_Number": [next_date.month],
        "Year": [next_date.year]
    })
    next_prediction = max(0.0, float(best_model.predict(next_x)[0]))
    pd.DataFrame([{"Forecast_Month": next_date.strftime("%Y-%m"), "Predicted_Sales": next_prediction, "Selected_Model": best_name}]).to_csv(OUTPUT_DIR / "next_month_sales_forecast.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sales["Month"], sales["Sales"], marker="o", label="Actual Monthly Sales")
    ax.set(title="Historical Monthly Sales", xlabel="Month", ylabel="Sales (dataset currency units)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURE_DIR / "monthly_sales_trend.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pred_df["Month"], pred_df["Sales"], marker="o", label="Actual")
    for name in predictions:
        ax.plot(pred_df["Month"], pred_df[name], marker="x", linestyle="--", label=name)
    ax.set(title="Actual vs Predicted Monthly Sales (Test Set)", xlabel="Month", ylabel="Sales")
    ax.legend(); fig.tight_layout(); fig.savefig(FIGURE_DIR / "actual_vs_predicted.png", dpi=160); plt.close(fig)

    print(f"    Monthly observations: {len(sales)}; best model by RMSE: {best_name}")
    return sales, metrics, best_name, next_date, next_prediction


def make_report(df, rfm, summary, best_k, silhouette, sales, metrics, best_model, next_date, next_prediction):
    """Write a concise results report and a dataset profile."""
    print("[6/7] Creating project report and summary...")
    profile = {
        "Completed item rows used": int(len(df)),
        "Unique customers segmented": int(rfm["Customer ID"].nunique()),
        "Date range start": str(df["created_at"].min().date()),
        "Date range end": str(df["created_at"].max().date()),
        "Unique product categories": int(df["category_name_1"].nunique()),
        "Unique payment methods": int(df["payment_method"].nunique()),
        "Monthly sales observations": int(len(sales))
    }
    pd.DataFrame([profile]).to_csv(OUTPUT_DIR / "dataset_profile.csv", index=False)
    lines = [
        "CUSTOMER SEGMENTATION & SALES PREDICTION SYSTEM",
        "AI | 3rd Semester",
        "=" * 58,
        "DATASET AND PREPROCESSING",
        f"Completed item rows used: {profile['Completed item rows used']:,}",
        f"Unique customers: {profile['Unique customers segmented']:,}",
        f"Date range: {profile['Date range start']} to {profile['Date range end']}",
        "Only records with status='complete' and positive grand_total were used for both analyses.",
        "Customer segmentation uses customer-level Recency, Frequency, and Monetary (RFM) features.",
        "Sales prediction uses monthly sums of grand_total.",
        "",
        "CUSTOMER SEGMENTATION",
        f"Selected K: {best_k} (highest silhouette score among k=2..8)",
        f"Silhouette score: {silhouette:.4f}",
        summary.to_string(index=False),
        "",
        "SALES PREDICTION MODEL COMPARISON",
        metrics.to_string(index=False),
        f"Selected model by lowest RMSE: {best_model}",
        f"Next-month forecast ({next_date.strftime('%Y-%m')}): {next_prediction:,.2f} dataset currency units",
        "",
        "LIMITATIONS",
        "The supplied dataset is Pakistan e-commerce transaction data, not the Mall Customers dataset named as an example in the proposal.",
        "The same transaction dataset supports RFM customer segmentation and monthly sales prediction because it contains Customer ID, order ID, date, and sales value.",
        "The source data ends in 2018; the next-month forecast is therefore September 2018, not a forecast for the current year.",
        "Both regression models have negative R2 on the chronological test period, so their predictions are weak and worse than a simple test-set mean baseline.",
        "The forecast is an educational baseline based on a short historical time series; it should not be treated as a business guarantee.",
        "The dataset does not specify a reliable currency column; amounts are reported in the dataset's original units.",
    ]
    (OUTPUT_DIR / "final_project_report.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    print("\nCUSTOMER SEGMENTATION & SALES PREDICTION SYSTEM\n")
    df = load_and_clean_data()
    rfm, summary, best_k, silhouette = customer_segmentation(df)
    sales, metrics, best_model, next_date, next_prediction = sales_prediction(df)
    make_report(df, rfm, summary, best_k, silhouette, sales, metrics, best_model, next_date, next_prediction)
    print("[7/7] Completed successfully!")
    print(f"\nAll tables, charts, and report are saved in: {OUTPUT_DIR}")
    print("Open outputs/final_project_report.txt for the result summary.")

if __name__ == "__main__":
    main()
