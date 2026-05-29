import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

pd.set_option("display.max_columns", None)


# =========================
# Paths
# =========================
DATA_PATH = Path("data/online_retail_analysis.parquet")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(exist_ok=True)


# =========================
# Visualization Functions
# =========================
def create_plot(x, y, xlabel, ylabel, title, save_name=None):
    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        x,
        y,
        width=0.3,
        color="steelblue",
        edgecolor="black"
    )

    ax.bar_label(
        bars,
        padding=5,
        fontsize=10,
        fontweight="bold",
        fmt="%.2f"
    )

    ax.set_xlabel(xlabel, fontsize=11, labelpad=10)
    ax.set_ylabel(ylabel, fontsize=11, labelpad=10)
    ax.set_title(title, fontsize=13, pad=15)

    ax.set_ylim(0, y.max() * 1.1)

    plt.tight_layout()

    if save_name:
        plt.savefig(OUTPUT_DIR / save_name, dpi=150, bbox_inches="tight")

    plt.show()
    plt.close()


def create_donut_chart(labels, customer_shares, revenue_shares, save_name=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    def show_pct(pct):
        return f"{pct:.1f}%" if pct >= 1 else ""

    wedges1, texts1, autotexts1 = ax1.pie(
        customer_shares,
        labels=None,
        autopct=show_pct,
        startangle=90,
        colors=colors,
        textprops={"color": "black", "fontsize": 11},
        pctdistance=0.75
    )

    ax1.legend(
        wedges1,
        labels,
        title="Clusters",
        loc="center left",
        bbox_to_anchor=(1, 0.5)
    )

    center_circle1 = plt.Circle(
        (0, 0),
        0.55,
        fc="white"
    )

    ax1.add_artist(center_circle1)
    ax1.set_title(
        "Customer Share by Cluster",
        fontsize=14,
        fontweight="bold",
        pad=20
    )
    ax1.axis("equal")

    plt.setp(
        autotexts1,
        size=10,
        weight="bold"
    )

    wedges2, texts2, autotexts2 = ax2.pie(
        revenue_shares,
        labels=None,
        autopct=show_pct,
        startangle=90,
        colors=colors,
        textprops={"color": "black", "fontsize": 11},
        pctdistance=0.75
    )

    ax2.legend(
        wedges2,
        labels,
        title="Clusters",
        loc="center left",
        bbox_to_anchor=(1, 0.5)
    )

    center_circle2 = plt.Circle(
        (0, 0),
        0.55,
        fc="white"
    )

    ax2.add_artist(center_circle2)
    ax2.set_title(
        "Revenue Share by Cluster",
        fontsize=14,
        fontweight="bold",
        pad=20
    )
    ax2.axis("equal")

    plt.setp(
        autotexts2,
        size=10,
        weight="bold"
    )

    plt.tight_layout()

    if save_name:
        plt.savefig(OUTPUT_DIR / save_name, dpi=150, bbox_inches="tight")

    plt.show()
    plt.close()


# =========================
# Load Dataset
# =========================
df = pd.read_parquet(DATA_PATH)

df["Quantity"] = df["Quantity"].astype(int)
df["Price"] = df["Price"].astype(float)
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])


# =========================
# Data Cleaning
# =========================
df = df[df["Customer ID"].notna()]
df = df[df["Quantity"] > 0]


# =========================
# Feature Engineering
# =========================
df["total_price"] = df["Price"] * df["Quantity"]

rfm = df.groupby("Customer ID").agg(
    Frequency=("Invoice", "nunique"),
    Monetary=("total_price", "sum"),
)

last_purchase = df.groupby("Customer ID")["InvoiceDate"].max()
latest_date = df["InvoiceDate"].max()

rfm["Recency"] = latest_date - last_purchase
rfm["Recency"] = rfm["Recency"].dt.days


# =========================
# Scaling
# =========================
scale_df = rfm[["Recency", "Frequency", "Monetary"]]

scaler = StandardScaler()
scaled_data = scaler.fit_transform(scale_df)


# =========================
# Elbow Method
# =========================
inertia_list = []
k_values = []

for k in range(1, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42
    )

    model.fit(scaled_data)

    k_values.append(k)
    inertia_list.append(model.inertia_)


# =========================
# Elbow Plot
# =========================
plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    inertia_list,
    "o-"
)

plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "elbow_plot.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()


# =========================
# Final KMeans Model
# =========================
km = KMeans(
    n_clusters=5,
    random_state=42
)

km.fit(scaled_data)

rfm["cluster"] = km.labels_


# =========================
# Cluster Naming
# =========================
cluster_names = {
    0: "Casual Customer",
    1: "Lost Customer",
    2: "VIP",
    3: "Ultra VIP",
    4: "Loyal"
}

rfm["cluster_name"] = rfm["cluster"].map(cluster_names)


# =========================
# Cluster Analysis
# =========================
clusters = rfm.groupby("cluster_name").agg(
    customer_count=("cluster_name", "count"),
    avg_frequency=("Frequency", "mean"),
    avg_monetary=("Monetary", "mean"),
    avg_recency=("Recency", "mean"),
    total_revenue=("Monetary", "sum")
).reset_index()


# =========================
# Share Metrics
# =========================
total_customer = clusters["customer_count"].sum()
clusters["customer_share_percent"] = (
    clusters["customer_count"] / total_customer * 100
)

total_revenue = clusters["total_revenue"].sum()
clusters["revenue_share_percent"] = (
    clusters["total_revenue"] / total_revenue * 100
)


# =========================
# Export Results
# =========================
clusters.to_csv(
    OUTPUT_DIR / "cluster_summary.csv",
    index=False
)

rfm.to_csv(
    OUTPUT_DIR / "rfm_with_clusters.csv"
)


# =========================
# Customer Count Plot
# =========================
clusters_sorted_by_customers = clusters.sort_values(
    "customer_count",
    ascending=False
)

create_plot(
    clusters_sorted_by_customers["cluster_name"],
    clusters_sorted_by_customers["customer_count"],
    "Cluster Name",
    "Customer Count",
    "Customer Count per Cluster",
    "customer_count_plot.png"
)


# =========================
# Average Monetary Plot
# =========================
clusters_sorted_by_monetary = clusters.sort_values(
    "avg_monetary",
    ascending=False
)

create_plot(
    clusters_sorted_by_monetary["cluster_name"],
    clusters_sorted_by_monetary["avg_monetary"],
    "Cluster Name",
    "Average Monetary",
    "Average Monetary per Cluster",
    "monetary_plot.png"
)


# =========================
# Average Recency Plot
# =========================
clusters_sorted_by_recency = clusters.sort_values(
    "avg_recency",
    ascending=False
)

create_plot(
    clusters_sorted_by_recency["cluster_name"],
    clusters_sorted_by_recency["avg_recency"],
    "Cluster Name",
    "Average Recency",
    "Average Recency per Cluster",
    "recency_plot.png"
)


# =========================
# Total Revenue Plot
# =========================
clusters_sorted_by_revenue = clusters.sort_values(
    "total_revenue",
    ascending=False
)

create_plot(
    clusters_sorted_by_revenue["cluster_name"],
    clusters_sorted_by_revenue["total_revenue"],
    "Cluster Name",
    "Total Revenue",
    "Total Revenue per Cluster",
    "revenue_plot.png"
)


# =========================
# Donut Share Plot
# =========================
create_donut_chart(
    labels=clusters["cluster_name"],
    customer_shares=clusters["customer_share_percent"],
    revenue_shares=clusters["revenue_share_percent"],
    save_name="revenue_and_customer_shares.png"
)


# =========================
# Print Final Summary
# =========================
print(clusters)