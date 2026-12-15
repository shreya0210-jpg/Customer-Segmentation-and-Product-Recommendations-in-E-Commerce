
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide"
)

# Load saved models
kmeans = joblib.load("models/kmeans_model.pkl")
scaler = joblib.load("models/scaler.pkl")
segment_labels = joblib.load("models/segment_labels.pkl")

recommendation_model = joblib.load("models/recommendation_model.pkl")
product_matrix = joblib.load("models/product_matrix.pkl")

st.title("🛍️ Shopper Spectrum")
st.write("Customer Segmentation and Product Recommendations")

tab1, tab2 = st.tabs([
    "Customer Segmentation",
    "Product Recommendations"
])

# Customer Segmentation
with tab1:
    st.header("Identify Customer Segment")

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Recency (days)", min_value=0, value=30
        )

    with col2:
        frequency = st.number_input(
            "Frequency (number of purchases)",
            min_value=1, value=5
        )

    with col3:
        monetary = st.number_input(
            "Monetary (total spending)",
            min_value=0.0, value=1000.0
        )

    if st.button("Predict Customer Segment"):
        customer_data = np.array([[
            recency, frequency, monetary
        ]])

        customer_data = np.log1p(customer_data)
        scaled_data = scaler.transform(customer_data)

        cluster = int(kmeans.predict(scaled_data)[0])
        segment = segment_labels[cluster]

        st.success(f"Customer Segment: {segment}")

# Product Recommendations
with tab2:
    st.header("Find Similar Products")

    product_name = st.text_input(
        "Enter a product name",
        placeholder="Example: PURPLE FLOCK DINNER CANDLES"
    )

    if st.button("Recommend Products"):
        if product_name.strip():
            matches = [
                product for product in product_matrix.index
                if product_name.strip().lower() in str(product).lower()
            ]

            if matches:
                selected_product = matches[0]
                product_index = product_matrix.index.get_loc(
                    selected_product
                )

                distances, indices = recommendation_model.kneighbors(
                    product_matrix.iloc[[product_index]],
                    n_neighbors=6
                )

                recommendations = []

                for idx in indices.flatten():
                    product = product_matrix.index[idx]

                    if product != selected_product:
                        recommendations.append(product)

                    if len(recommendations) == 5:
                        break

                st.success(f"Products similar to: {selected_product}")

                for i, product in enumerate(recommendations, 1):
                    st.write(f"{i}. {product}")

            else:
                st.warning("Product not found. Try another product name.")
        else:
            st.warning("Please enter a product name.")
