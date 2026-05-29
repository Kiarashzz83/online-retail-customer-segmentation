# Online Retail Customer Segmentation with KMeans

## Project Overview

This project analyzes an online retail dataset and segments customers based on their purchasing behavior using RFM analysis and KMeans clustering.

The goal of this project is to identify meaningful customer groups such as Casual Customers, Lost Customers, Loyal Customers, VIP Customers, and Ultra VIP Customers.

This project includes data cleaning, feature engineering, customer segmentation, clustering, visualization, and business insight generation.

---

## Project Goals

The main goals of this project are:

* Clean and prepare online retail transaction data
* Build RFM features:

  * Recency
  * Frequency
  * Monetary
* Scale numerical features before clustering
* Use the Elbow Method to select a suitable number of clusters
* Apply KMeans clustering
* Interpret customer segments from a business perspective
* Visualize customer distribution, revenue, and customer behavior by segment

---

## Dataset

The dataset contains online retail transaction data, including:

* Invoice number
* Stock code
* Product description
* Quantity
* Invoice date
* Price
* Customer ID
* Country

For this project, rows with missing customer IDs were removed because customer-level segmentation requires identifiable customers.

Transactions with negative quantity values were also removed because they usually represent returns or cancellations and were not useful for this segmentation analysis.

---

## Methodology

### 1. Data Cleaning

The data was cleaned by:

* Removing rows with missing Customer ID
* Removing rows with negative Quantity
* Converting Quantity, Price, and InvoiceDate to proper data types

---

### 2. Feature Engineering

A new column was created:

```python
total_price = Quantity * Price
```

Then RFM features were created for each customer:

* **Recency**: Number of days since the customer's last purchase
* **Frequency**: Number of unique invoices per customer
* **Monetary**: Total amount spent by each customer

---

### 3. Feature Scaling

Before applying KMeans, the RFM features were scaled using StandardScaler.

This step is important because KMeans is distance-based, and features with larger numeric ranges can dominate the clustering process if the data is not scaled.

---

### 4. Elbow Method

The Elbow Method was used to test different values of `k`.

Based on the inertia curve, 5 clusters were selected for the final KMeans model.

Output:

![Elbow Plot](outputs/elbow_plot.png)

---

### 5. KMeans Clustering

KMeans was applied to the scaled RFM features.

The final clusters were interpreted and labeled as:

| Cluster Name    | Description                                                        |
| --------------- | ------------------------------------------------------------------ |
| Casual Customer | Large group of average-value customers                             |
| Lost Customer   | Inactive customers with high recency                               |
| Loyal           | Active customers with strong revenue contribution                  |
| VIP             | Very valuable customers with high frequency and monetary value     |
| Ultra VIP       | Extremely valuable customers with very high average monetary value |

---

## Results

### Customer Count by Segment

![Customer Count Plot](outputs/customer_count_plot.png)

The largest segment is Casual Customers, followed by Lost Customers. VIP and Ultra VIP customers are very small groups.

---

### Average Monetary Value by Segment

![Average Monetary Plot](outputs/monetary_plot.png)

Ultra VIP customers have the highest average monetary value, followed by VIP and Loyal customers.

---

### Average Recency by Segment

![Average Recency Plot](outputs/recency_plot.png)

Lost Customers have the highest average recency, which means they have not purchased for a long time.

---

### Total Revenue by Segment

![Revenue Plot](outputs/revenue_plot.png)

Casual Customers and Loyal Customers contribute a large share of total revenue because of their larger customer count.

---

### Customer Share vs Revenue Share

![Customer and Revenue Share](outputs/revenue_and_customer_shares.png)

This comparison shows the difference between customer volume and revenue contribution.

Some small customer groups contribute a disproportionately high share of revenue.

---

## Business Insights

Key insights from the analysis:

* Casual Customers represent the largest share of the customer base and generate a large portion of total revenue.
* Lost Customers make up a large inactive group, which suggests a need for reactivation campaigns.
* Loyal Customers are fewer in number but contribute strongly to revenue.
* VIP and Ultra VIP customers are very small groups but have very high average monetary value.
* Ultra VIP customers have the highest average spending per customer, but their total revenue share is limited because the segment contains very few customers.
* The business should focus on both retention of high-value customers and reactivation of lost customers.

---

## Technologies Used

* Python
* Pandas
* Matplotlib
* Scikit-learn
* StandardScaler
* KMeans Clustering

---

## Project Outputs

The project generates the following outputs:

```text
outputs/
├── cluster_summary.csv
├── rfm_with_clusters.csv
├── elbow_plot.png
├── customer_count_plot.png
├── monetary_plot.png
├── recency_plot.png
├── revenue_plot.png
└── revenue_and_customer_shares.png
```

---

## What I Learned

Through this project, I practiced:

* Customer segmentation
* RFM analysis
* Data cleaning
* Feature engineering
* Feature scaling
* KMeans clustering
* Elbow Method
* Cluster interpretation
* Business insight generation
* Data visualization
* Exporting analysis results

---

## Final Note

This project was built as part of my learning path in data analysis and machine learning. It represents my first complete unsupervised machine learning project using real customer transaction data.
