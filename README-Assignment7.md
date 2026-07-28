# Customer Segmentation using K-Means Clustering and PCA

## Objective
Segment mall customers into distinct groups based on annual income and spending behavior using K-Means clustering, and visualize those clusters in two dimensions using Principal Component Analysis (PCA), so the mall's management can design targeted marketing campaigns per segment.

## Dataset
- Mall Customer Segmentation Data (Kaggle): https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python
- 200 customer records with `CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`.
- **Not included in this repo** — download `Mall_Customers.csv` from the Kaggle link above and place it alongside the notebook before running (per Kaggle's license terms).

## Libraries Used
- `pandas`, `numpy` — data handling
- `scikit-learn` — `StandardScaler`, `LabelEncoder`, `KMeans`, `PCA`
- `matplotlib`, `seaborn` — elbow curve, cluster scatter plots, PCA visualization

## Methodology
1. **Data Understanding** — Loaded the dataset, inspected structure (`.info()`, `.describe()`), and identified `Age`, `Annual Income (k$)`, `Spending Score (1-100)` as numerical features and `Gender` as the only categorical feature.
2. **Preprocessing** — Verified no missing values, dropped the non-informative `CustomerID` column, label-encoded `Gender` for reference, and standardized `Annual Income (k$)` and `Spending Score (1-100)` with `StandardScaler` (the two features used for clustering, per the problem statement).
3. **Modeling** — Ran the elbow method across K=1 to 10, selected **K=5** where the WCSS curve visibly flattens, trained the final `KMeans(n_clusters=5)` model, assigned cluster labels, and applied `PCA(n_components=2)` to project the (already 2D) feature space for visualization comparison.
4. **Visualization & Evaluation** — Plotted the elbow curve, a cluster scatter plot on the original income/spending axes with centroids marked, and the same clusters projected via PCA.

## Results

**Elbow method (WCSS by K):**

| K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| WCSS | 400.0 | 269.7 | 157.7 | 108.9 | **65.6** | 55.1 | 44.9 | 37.2 | 32.4 | 30.0 |

The curve flattens noticeably after K=5 → **K=5 chosen**.

**Cluster profiles** (mean values, cluster sizes in parentheses):

| Cluster | Age | Annual Income (k$) | Spending Score | Size | Interpretation |
|---|---|---|---|---|---|
| 0 | 42.7 | 55.3 | 49.5 | 81 | Average income, average spending — the largest, "typical" segment |
| 1 | 32.7 | 86.5 | 82.1 | 39 | High income, high spending — premium target customers |
| 2 | 25.3 | 25.7 | 79.4 | 22 | Low income, high spending — young, enthusiastic but price-sensitive shoppers |
| 3 | 41.1 | 88.2 | 17.1 | 35 | High income, low spending — financially capable but currently disengaged |
| 4 | 45.2 | 26.3 | 20.9 | 23 | Low income, low spending — minimal marketing ROI expected |

`PCA(n_components=2)` explained ~100% of the variance (50.5% + 49.5%) since only two standardized features were used — the PCA projection is essentially a rotation of the original income/spending plane, confirming no information was lost.

## Conclusion
This project applied K-Means clustering (K=5, chosen via the elbow method) to segment mall customers by annual income and spending score, then used PCA to project the results into two dimensions for visualization. The five segments — ranging from high-income/high-spending "premium" customers to low-income/low-spending customers with minimal purchasing activity — give the mall's marketing team a concrete, data-driven basis for targeted campaigns: for instance, loyalty rewards for high-value spenders, and re-engagement offers for high-income customers who currently spend little. In practice, this kind of segmentation directly supports personalized promotions, inventory planning by customer type, and prioritizing marketing budget toward the segments most likely to respond. A key limitation of K-Means is that it requires the number of clusters to be specified in advance and assumes roughly spherical, similarly-sized clusters, which can misrepresent real customer populations with more complex shapes. PCA's main advantage here is that it reduces dimensionality while preserving as much variance (information) as possible, making otherwise hard-to-visualize high-dimensional relationships interpretable in a simple 2D plot.
