import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
st.title("🛍️ Customer Segmentation for a Boutique")

# Upload file
uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx"])
if uploaded_file:
    # Load data
    dataset = pd.read_excel(uploaded_file)
    st.subheader("Raw Data Sample")
    st.dataframe(dataset.head())

    # --- Data Preprocessing ---
    rfm_grouped = dataset.groupby('Customer_ID').agg({
            'Last_Visit_Date': 'max',
            'Total_Orders': 'sum',
            'Total_Spent_INR': 'sum'
    }).reset_index()

    rfm_grouped['Last_Visit_Date'] = pd.to_datetime(rfm_grouped['Last_Visit_Date'], errors='coerce')
    today = datetime.today()
    rfm_grouped['Recency'] = (today - rfm_grouped['Last_Visit_Date']).dt.days
    rfm_grouped.rename(columns={'Total_Orders': 'Frequency', 'Total_Spent_INR': 'Monetary'}, inplace=True)

    df = rfm_grouped[['Customer_ID', 'Recency', 'Frequency', 'Monetary']].copy()

    # Normalization
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df[['Recency', 'Frequency', 'Monetary']])

    # KMeans Clustering
    kmeans = KMeans(n_clusters=4, random_state=42)
    df['Cluster'] = kmeans.fit_predict(df_scaled)

    # Cluster Summary
    cluster_summary = df.groupby('Cluster').agg({
            'Recency': 'mean',
            'Frequency': 'mean',
            'Monetary': 'mean',
            'Customer_ID': 'count'
    }).rename(columns={'Customer_ID': 'Customer_Count'}).reset_index()

    st.subheader("📊 Cluster Summary")
    st.dataframe(cluster_summary)

    # Visualizations
    st.subheader("📈 Segment Visualizations")

    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots()
        sns.barplot(data=df, x='Cluster', y='Monetary', ci=None, palette='tab10', ax=ax1)
        ax1.set_title("Average Monetary Value per Cluster")
        st.pyplot(fig1)

    with col2:
        fig2, ax2 = plt.subplots()
        cluster_counts = df['Cluster'].value_counts().sort_index()
        ax2.pie(cluster_counts.values, labels=[f'Segment {i}' for i in cluster_counts.index],
                autopct='%1.1f%%', startangle=90, colors=sns.color_palette("tab10"))
        ax2.set_title("Customer Distribution by Segment")
        st.pyplot(fig2)

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=df, x='Frequency', y='Monetary', hue='Cluster', palette='tab10', ax=ax3)
    ax3.set_title("Frequency vs Monetary by Cluster")
    st.pyplot(fig3)

    # Business Insights
    st.subheader("📌 Business Insights & Marketing Ideas")

    insights = {
        0: {
            "title": "Loyal Customers",
            "insight": "Frequent and high-spending customers. Keep them loyal.",
            "ideas": [
                "Send exclusive offers and early product access.",
                "Start loyalty programs.",
                "Personalized thank-you messages."
            ]
        },
        1: {
            "title": "At-Risk Customers",
            "insight": "Haven't shopped recently and spend little.",
            "ideas": [
                "Launch win-back campaigns.",
                "Provide time-sensitive discount codes.",
                "Send surveys to understand drop-off."
            ]
        },
        2: {
            "title": "Potential Loyalists",
            "insight": "Moderate activity and spending. Can be nurtured.",
            "ideas": [
                "Upsell through recommendations.",
                "Offer reward points for more purchases.",
                "Engage with referral incentives."
            ]
        },
        3: {
            "title": "Champions",
            "insight": "Recent, frequent, and highest spenders.",
            "ideas": [
                "Invite to exclusive VIP programs.",
                "Priority service or concierge support.",
                "Preview upcoming collections."
            ]
        }
    }

    for cluster_id in sorted(insights.keys()):
        with st.expander(f"Segment {cluster_id}: {insights[cluster_id]['title']}"):
            st.markdown(f"**Insight:** {insights[cluster_id]['insight']}")
            st.markdown("**Marketing Ideas:**")
            for idea in insights[cluster_id]["ideas"]:
                st.markdown(f"- {idea}")
