
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_online_retail.csv")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Reference date
latest_date = df["InvoiceDate"].max()

# Calculate RFM values
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (latest_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalAmount": "sum"
})

# Rename columns
rfm.columns = ["Recency", "Frequency", "Monetary"]

# Reset index
rfm = rfm.reset_index()

# Display RFM data
print("RFM Analysis Completed!")
print("\nFirst 5 Customers:")
print(rfm.head())

print("\nRFM Statistics:")
print(rfm[["Recency", "Frequency", "Monetary"]].describe())

# Save RFM dataset
os.makedirs("outputs/visualizations", exist_ok=True)
rfm.to_csv("outputs/rfm_data.csv", index=False)

# RFM Distribution Visualizations
sns.set_style("whitegrid")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

sns.histplot(rfm["Recency"], bins=30, ax=axes[0])
axes[0].set_title("Recency Distribution")

sns.histplot(rfm["Frequency"], bins=30, ax=axes[1])
axes[1].set_title("Frequency Distribution")

sns.histplot(rfm["Monetary"], bins=30, ax=axes[2])
axes[2].set_title("Monetary Distribution")

plt.tight_layout()
plt.savefig("outputs/visualizations/rfm_distributions.png")
plt.show()

print("\nRFM dataset saved successfully!")
print("Total Customers:", len(rfm))
