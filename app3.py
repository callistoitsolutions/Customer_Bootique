#!pip install openpyxl
import openpyxl
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")
st.title("📊 Customer Segmentation Dashboard")

# Step 1: File Upload
uploaded_file = st.sidebar.file_uploader("Upload your Excel file", type=["xlsx"])
if uploaded_file is not None:
    dataset = pd.read_excel(uploaded_file)

    # RFM Calculation
    rfm = dataset.groupby('Customer_ID').agg({
        'Last_Visit_Date': 'max',
        'Total_Orders': 'sum',
        'Total_Spent_INR': 'sum'
    }).reset_index()

    rfm['Last_Visit_Date'] = pd.to_datetime(rfm['Last_Visit_Date'], errors='coerce')
    today = datetime.today()
    rfm['Recency'] = (today - rfm['Last_Visit_Date']).dt.days
    rfm.rename(columns={'Total_Orders': 'Frequency', 'Total_Spent_INR': 'Monetary'}, inplace=True)

    # Clustering
    rfm_data = rfm[['Recency', 'Frequency', 'Monetary']]
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_data)

    kmeans = KMeans(n_clusters=3, random_state=42)
    rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

    centers = pd.DataFrame(kmeans.cluster_centers_, columns=['Recency', 'Frequency', 'Monetary'])
    centers['Cluster'] = centers.index
    centers['Score'] = centers['Monetary'] + centers['Frequency'] - centers['Recency']
    sorted_centers = centers.sort_values(by='Score', ascending=False).reset_index(drop=True)

    segment_map = {0: 'High-Value', 1: 'Loyal', 2: 'At-Risk'}
    sorted_centers['Segment'] = sorted_centers.index.map(segment_map)
    cluster_to_segment = dict(zip(sorted_centers['Cluster'], sorted_centers['Segment']))
    rfm['Segment'] = rfm['Cluster'].map(cluster_to_segment)

    merged = pd.merge(rfm, dataset[['Customer_ID', 'Name', 'Age', 'Gender', 'City']], on='Customer_ID', how='left')
    merged = merged.drop_duplicates(subset='Customer_ID')

    insight_dict = {
        'High-Value': {
            'Business_Insight': "Top spenders with frequent and recent purchases.",
            'Marketing_Ideas': "Reward with VIP programs, early access, and premium services."
        },
        'Loyal': {
            'Business_Insight': "Consistent buyers who are loyal over time.",
            'Marketing_Ideas': "Engage via loyalty points, personalized offers, and referrals."
        },
        'At-Risk': {
            'Business_Insight': "Haven't purchased recently; likely to churn.",
            'Marketing_Ideas': "Send win-back campaigns, surveys, and limited-time discounts."
        }
    }

    # Search bar
    st.sidebar.markdown("### 🔍 Search Customer Info")
    search_value = st.sidebar.text_input("Enter Name / City / Gender / ID")

    # Summary table
    summary_table = merged.groupby('Segment').agg(Customer_Count=('Customer_ID', 'count')).reset_index()
    summary_table['Business_Insight'] = summary_table['Segment'].map(lambda x: insight_dict[x]['Business_Insight'])
    summary_table['Marketing_Ideas'] = summary_table['Segment'].map(lambda x: insight_dict[x]['Marketing_Ideas'])

    segment_order = ['High-Value', 'Loyal', 'At-Risk']
    summary_table['Segment'] = pd.Categorical(summary_table['Segment'], categories=segment_order, ordered=True)
    summary_table = summary_table.sort_values('Segment')

    # Layout: Left & Right
    left_col, right_col = st.columns([1.5, 1.2])

    # Left Column – Tables
    with left_col:
        st.subheader("📑 Customer Segment Summary")
        st.dataframe(summary_table)

        # User selects a segment, and only then results are shown
        st.markdown("---")
        st.subheader("📂 View Customers by Segment")
        selected_segment = st.selectbox(
            "Select a customer segment to view details:",
            ["-- Select Segment --"] + segment_order
        )

        if selected_segment != "-- Select Segment --":
            filtered_df = merged[merged['Segment'] == selected_segment][[
                'Customer_ID', 'Name', 'Age', 'Gender', 'City', 'Recency', 'Frequency', 'Monetary'
            ]]
            st.success(f"Showing customers in: {selected_segment}")
            st.dataframe(filtered_df)

        # Search Results section (if query is entered)
        if search_value:
            st.markdown("---")
            st.subheader("🔎 Search Results")

            allowed_columns = ['Name', 'City', 'Customer_ID', 'Gender']
            matched_rows = pd.DataFrame()

            try:
                search_numeric = float(search_value) if '.' in search_value else int(search_value)
            except:
                search_numeric = None

            for col in allowed_columns:
                if dataset[col].dtype in [np.int64, np.float64] and search_numeric is not None:
                    matches = dataset[dataset[col] == search_numeric]
                elif col == 'Gender':
                    matches = dataset[dataset[col].str.lower() == search_value.lower()]
                else:
                    matches = dataset[dataset[col].astype(str).str.contains(search_value, case=False, na=False)]
                matched_rows = pd.concat([matched_rows, matches])

            matched_rows = matched_rows.drop_duplicates()
            matched_rows = pd.merge(matched_rows, rfm[['Customer_ID', 'Segment']], on='Customer_ID', how='left')

            if not matched_rows.empty:
                display_columns = ['Customer_ID', 'Name', 'Age', 'Gender', 'City',
                                   'Last_Visit_Date', 'Total_Orders', 'Total_Spent_INR', 'Segment']
                st.dataframe(matched_rows[display_columns].sort_values(by='Last_Visit_Date'))
            else:
                st.warning(f"No matching entries found for: {search_value}")


    # Right Column – Visualizations
    with right_col:
        st.subheader("📈 Segment Analytics")

        rfm_avg = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().reset_index()
        palette = {'High-Value': '#e74c3c', 'Loyal': '#2ecc71', 'At-Risk': '#3498db'}

        # Create 3 small bar charts side-by-side
        bar1, bar2, bar3 = st.columns(3)

        with bar1:
            fig1, ax1 = plt.subplots(figsize=(4, 3))
            sns.barplot(data=rfm_avg, x='Segment', y='Recency', palette=palette, ax=ax1)
            ax1.set_title("Recency", fontsize=10)
            ax1.set_xlabel("")
            ax1.set_ylabel("")
            st.pyplot(fig1)

        with bar2:
            fig2, ax2 = plt.subplots(figsize=(4, 3))
            sns.barplot(data=rfm_avg, x='Segment', y='Frequency', palette=palette, ax=ax2)
            ax2.set_title("Frequency", fontsize=10)
            ax2.set_xlabel("")
            ax2.set_ylabel("")
            st.pyplot(fig2)

        with bar3:
            fig3, ax3 = plt.subplots(figsize=(4, 3))
            sns.barplot(data=rfm_avg, x='Segment', y='Monetary', palette=palette, ax=ax3)
            ax3.set_title("Monetary", fontsize=10)
            ax3.set_xlabel("")
            ax3.set_ylabel("")
            st.pyplot(fig3)

        # Pie chart - small
        st.markdown("---")
        st.markdown("##### 📊 Segment Proportions")
        fig4, ax4 = plt.subplots(figsize=(4, 4))
        segment_counts = rfm['Segment'].value_counts()
        ax4.pie(segment_counts, labels=segment_counts.index, autopct='%1.1f%%',
                startangle=140, colors=list(palette.values()))
        ax4.axis('equal')
        st.pyplot(fig4)

        # Scatter plot - small
        st.markdown("##### 🔄 Frequency vs Monetary")
        fig5, ax5 = plt.subplots(figsize=(5, 4))
        sns.scatterplot(data=rfm, x='Frequency', y='Monetary', hue='Segment', palette=palette, ax=ax5)
        ax5.set_title("F vs M by Segment", fontsize=10)
        ax5.set_xlabel("Frequency", fontsize=8)
        ax5.set_ylabel("Monetary", fontsize=8)
        ax5.legend(title="Segment", fontsize=7)
        st.pyplot(fig5)
