
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load RFM dataset
rfm = pd.read_csv("outputs/rfm_data.csv")

# Create model directory
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/visualizations", exist_ok=True)

# Select RFM features
features = ["Recency", "Frequency", "Monetary"]
X = rfm[features]

# Log transformation to reduce skewness
X_log = np.log1p(X)

# Standardize RFM features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_log)

# --------------------------------
# 1. Elbow Method and Silhouette Score
# --------------------------------
inertia = []
silhouette_scores = []

for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)

    inertia.append(km.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, labels))

    print(f"K={k}, Inertia={km.inertia_:.2f}, "
          f"Silhouette Score={silhouette_scores[-1]:.4f}")

# Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(range(2, 7), inertia, marker="o")
plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.tight_layout()
plt.savefig("outputs/visualizations/elbow_curve.png")
plt.show()

# Silhouette Score Plot
plt.figure(figsize=(8, 5))
plt.plot(range(2, 7), silhouette_scores, marker="o")
plt.title("Silhouette Score for Different Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig("outputs/visualizations/silhouette_scores.png")
plt.show()

# --------------------------------
# 2. Final KMeans Model
# --------------------------------
# Use 4 clusters as the initial choice,
# matching the four business segments in the project.
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
rfm["Cluster"] = kmeans.fit_predict(X_scaled)

# --------------------------------
# 3. Interpret Customer Clusters
# --------------------------------
cluster_profile = rfm.groupby("Cluster")[features].mean()

print("\nCluster Profiles:")
print(cluster_profile)

# Identify high-value cluster:
# Low Recency + High Frequency + High Monetary
high_value_score = (
    cluster_profile["Frequency"].rank(pct=True) +
    cluster_profile["Monetary"].rank(pct=True) -
    cluster_profile["Recency"].rank(pct=True)
)

high_value_cluster = high_value_score.idxmax()

# Identify at-risk cluster:
# High Recency + Low Frequency + Low Monetary
at_risk_score = (
    cluster_profile["Recency"].rank(pct=True) -
    cluster_profile["Frequency"].rank(pct=True) -
    cluster_profile["Monetary"].rank(pct=True)
)

at_risk_cluster = at_risk_score.idxmax()

# Label remaining clusters
remaining = [
    c for c in cluster_profile.index
    if c not in [high_value_cluster, at_risk_cluster]
]

if len(remaining) == 2:
    remaining = sorted(
        remaining,
        key=lambda c: (
            cluster_profile.loc[c, "Frequency"] +
            cluster_profile.loc[c, "Monetary"] / max(cluster_profile["Monetary"].max(), 1)
        ),
        reverse=True
    )

segment_labels = {
    high_value_cluster: "High-Value",
    at_risk_cluster: "At-Risk"
}

if len(remaining) >= 1:
    segment_labels[remaining[0]] = "Regular"

if len(remaining) >= 2:
    segment_labels[remaining[1]] = "Occasional"

rfm["Segment"] = rfm["Cluster"].map(segment_labels)

print("\nCustomer Segment Counts:")
print(rfm["Segment"].value_counts())

# --------------------------------
# 4. Visualize Customer Clusters
# --------------------------------
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Monetary",
    hue="Segment",
    palette="Set2",
    s=40
)
plt.title("Customer Segmentation using KMeans")
plt.tight_layout()
plt.savefig("outputs/visualizations/customer_clusters.png")
plt.show()

# --------------------------------
# 5. Save Cluster Profiles
# --------------------------------
profile = rfm.groupby("Segment")[features].mean()
print("\nFinal Segment Profiles:")
print(profile)

# Save segmented customer data
rfm.to_csv("outputs/segmented_customers.csv", index=False)

# Save trained models
joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(segment_labels, "models/segment_labels.pkl")

print("\nClustering Completed Successfully!")
print("Models saved in models folder.")
