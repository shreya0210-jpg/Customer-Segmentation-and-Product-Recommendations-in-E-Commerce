
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.neighbors import NearestNeighbors

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_online_retail.csv")

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/visualizations", exist_ok=True)

# Remove missing product descriptions
df = df.dropna(subset=["Description"])

# Create Customer-Product matrix
customer_product = df.pivot_table(
    index="CustomerID",
    columns="Description",
    values="Quantity",
    aggfunc="sum",
    fill_value=0
)

print("Customer-Product Matrix Shape:", customer_product.shape)

# Transpose matrix: products as rows, customers as columns
product_matrix = customer_product.T

# Train item-based collaborative filtering model
model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=6,
    n_jobs=-1
)

model.fit(product_matrix)

# --------------------------------
# 1. Product Recommendation Function
# --------------------------------
def recommend_products(product_name, n_recommendations=5):

    product_name = product_name.strip().upper()

    matching_products = [
        p for p in product_matrix.index
        if product_name in str(p).upper()
    ]

    if not matching_products:
        return []

    selected_product = matching_products[0]
    product_index = product_matrix.index.get_loc(selected_product)

    distances, indices = model.kneighbors(
        product_matrix.iloc[[product_index]],
        n_neighbors=min(n_recommendations + 1, len(product_matrix))
    )

    recommendations = []

    for idx in indices.flatten():
        recommended_product = product_matrix.index[idx]

        if recommended_product != selected_product:
            recommendations.append(recommended_product)

        if len(recommendations) == n_recommendations:
            break

    return recommendations


# --------------------------------
# 2. Test Recommendation System
# --------------------------------
test_product = product_matrix.index[0]

print("\nSelected Product:", test_product)
print("\nRecommended Products:")

for i, product in enumerate(recommend_products(test_product), 1):
    print(f"{i}. {product}")

# --------------------------------
# 3. Similarity Heatmap
# --------------------------------
# Select 15 popular products for visualization
popular_products = (
    df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(15)
    .index
)

sample_matrix = product_matrix.loc[popular_products]

# Calculate cosine similarity for selected products
from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(sample_matrix)

similarity_df = pd.DataFrame(
    similarity,
    index=popular_products,
    columns=popular_products
)

plt.figure(figsize=(14, 10))
sns.heatmap(
    similarity_df,
    cmap="YlGnBu",
    annot=False
)
plt.title("Product Similarity Heatmap")
plt.tight_layout()
plt.savefig("outputs/visualizations/product_similarity_heatmap.png")
plt.show()

# --------------------------------
# 4. Save Recommendation Model
# --------------------------------
joblib.dump(model, "models/recommendation_model.pkl")
joblib.dump(product_matrix, "models/product_matrix.pkl")
joblib.dump(list(product_matrix.index), "models/product_names.pkl")

print("\nRecommendation System Created Successfully!")
print("Total Products:", len(product_matrix))
print("Models saved successfully!")
