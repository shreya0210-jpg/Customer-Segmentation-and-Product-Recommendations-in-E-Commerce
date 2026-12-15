
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_online_retail.csv")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create visualization folder
os.makedirs("outputs/visualizations", exist_ok=True)

sns.set_style("whitegrid")

# --------------------------------
# 1. Transaction Volume by Country
# --------------------------------
country_sales = df.groupby("Country")["InvoiceNo"].nunique().sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))
country_sales.plot(kind="bar")
plt.title("Top 10 Countries by Transaction Volume")
plt.xlabel("Country")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/visualizations/country_transactions.png")
plt.show()

# --------------------------------
# 2. Top Selling Products
# --------------------------------
top_products = df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 6))
top_products.sort_values().plot(kind="barh")
plt.title("Top 10 Best-Selling Products")
plt.xlabel("Quantity Sold")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("outputs/visualizations/top_products.png")
plt.show()

# --------------------------------
# 3. Purchase Trends Over Time
# --------------------------------
df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_sales = df.groupby("Month")["InvoiceNo"].nunique()

plt.figure(figsize=(12, 6))
monthly_sales.plot(kind="line", marker="o")
plt.title("Monthly Purchase Trends")
plt.xlabel("Month")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/visualizations/monthly_trends.png")
plt.show()

# --------------------------------
# 4. Monetary Distribution per Transaction
# --------------------------------
transaction_amount = df.groupby("InvoiceNo")["TotalAmount"].sum()

plt.figure(figsize=(10, 5))
sns.histplot(transaction_amount, bins=50, kde=True)
plt.title("Monetary Distribution per Transaction")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/visualizations/transaction_distribution.png")
plt.show()

# --------------------------------
# 5. Monetary Distribution per Customer
# --------------------------------
customer_amount = df.groupby("CustomerID")["TotalAmount"].sum()

plt.figure(figsize=(10, 5))
sns.histplot(customer_amount, bins=50, kde=True)
plt.title("Monetary Distribution per Customer")
plt.xlabel("Total Customer Spending")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/visualizations/customer_distribution.png")
plt.show()

print("EDA Completed Successfully!")
print("\nTop 10 Countries:")
print(country_sales)

print("\nTop 10 Products:")
print(top_products)

print("\nTotal Unique Transactions:", df["InvoiceNo"].nunique())
print("Total Unique Customers:", df["CustomerID"].nunique())
