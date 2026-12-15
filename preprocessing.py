
import pandas as pd
import numpy as np
import os

# Load dataset
df = pd.read_csv("online_retail.csv")

print("Original Dataset Shape:", df.shape)

# Remove missing CustomerID
df = df.dropna(subset=["CustomerID"])

# Remove cancelled invoices
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove negative or zero quantities and prices
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

# Remove duplicate records
df = df.drop_duplicates()

# Convert InvoiceDate to datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create TotalAmount
df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

# Reset index
df.reset_index(drop=True, inplace=True)

# Save cleaned dataset
os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/cleaned_online_retail.csv", index=False)

print("\nData Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Records:", df.duplicated().sum())

print("\nFirst 5 Rows:")
print(df.head())
