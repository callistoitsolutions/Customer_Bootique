# Install necessary libraries
import openpyxl
import reportlab
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns
import matplotlib.pyplot as plt
# Importing libraries for data downloadable in pdf format.
from io import BytesIO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

st.set_page_config(layout="wide")
st.title("📊 Customer Segmentation Dashboard")

def create_pdf(dataframe, title):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer)
    elements = []
    styles = getSampleStyleSheet()

    elements.append(Paragraph(title, styles['Title']))
    elements.append(Spacer(1, 12))

    if not dataframe.empty:
        table_data = [list(dataframe.columns)] + dataframe.astype(str).values.tolist()
        table = Table(table_data, repeatRows=1)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
        ]))
        elements.append(table)
    else:
        elements.append(Paragraph("No data available for export.", styles['Normal']))

    doc.build(elements)
    pdf = buffer.getvalue()
    buffer.close()
    return pdf

# Upload section
uploaded_file = st.sidebar.file_uploader("Upload your Excel file", type=["xlsx"])
if uploaded_file is not None:
    dataset = pd.read_excel(uploaded_file)

    # --- Null check and validation ---
    required_columns = ['Customer_ID', 'Last_Visit_Date', 'Total_Orders', 'Total_Spent_INR']
    missing_columns = [col for col in required_columns if col not in dataset.columns]

    if missing_columns:
        st.error(f"The uploaded file is missing the following required columns: {', '.join(missing_columns)}")
        st.stop()

    if dataset[required_columns].isnull().any().any():
        st.error("The uploaded data contains missing values in essential columns. Please clean the data and re-upload.")
        st.dataframe(dataset[required_columns].isnull().sum().reset_index().rename(columns={0: "Missing Values"}))
        st.stop()

    # RFM calculation
    rfm = dataset.groupby('Customer_ID').agg({
        'Last_Visit_Date': 'max',
        'Total_Orders': 'sum',
        'Total_Spent_INR': 'sum'
    }).reset_index()

    rfm['Last_Visit_Date'] = pd.to_datetime(rfm['Last_Visit_Date'], errors='coerce')
    today = datetime.today()
    rfm['Recency'] = (today - rfm['Last_Visit_Date']).dt.days
    rfm.rename(columns={'Total_Orders': 'Frequency', 'Total_Spent_INR': 'Monetary'}, inplace=True)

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

    st.sidebar.markdown("### 🔍 Search Customer Info")
    search_value = st.sidebar.text_input("Enter Name / City / Gender / ID")

    summary_table = merged.groupby('Segment').agg(Customer_Count=('Customer_ID', 'count')).reset_index()
    summary_table['Business_Insight'] = summary_table['Segment'].map(lambda x: insight_dict[x]['Business_Insight'])
    summary_table['Marketing_Ideas'] = summary_table['Segment'].map(lambda x: insight_dict[x]['Marketing_Ideas'])

    segment_order = ['High-Value', 'Loyal', 'At-Risk']
    summary_table['Segment'] = pd.Categorical(summary_table['Segment'], categories=segment_order, ordered=True)
    summary_table = summary_table.sort_values('Segment')

    left_col, right_col = st.columns([1.5, 1.2])

    with left_col:
        st.subheader("📑 Customer Segment Summary")
        st.dataframe(summary_table)

        st.markdown("---")
        st.subheader("📂 View Customers by Segment")
        selected_segment = st.selectbox(
            "Select a customer segment to view details:",
            ["-- Select Segment --"] + segment_order
        )

        filtered_df = pd.DataFrame()
        if selected_segment != "-- Select Segment --":
            filtered_df = merged[merged['Segment'] == selected_segment][[ 'Customer_ID', 'Name', 'Age', 'Gender', 'City', 'Recency', 'Frequency', 'Monetary' ]]
            st.success(f"Showing customers in: {selected_segment}")
            st.dataframe(filtered_df)

            # PDF download for selected segment
            segment_pdf = create_pdf(filtered_df, f"{selected_segment} Segment Report")
            st.download_button(
                label="📄 Download Segment Report as PDF",
                data=segment_pdf,
                file_name=f"{selected_segment}_segment_report.pdf",
                mime='application/pdf'
            )

        # Search results
        matched_rows = pd.DataFrame()
        if search_value:
            st.markdown("---")
            st.subheader("🔎 Search Results")

            allowed_columns = ['Name', 'City', 'Customer_ID', 'Gender']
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
                display_columns = ['Customer_ID', 'Name', 'Age', 'Gender', 'City', 'Last_Visit_Date', 'Total_Orders', 'Total_Spent_INR', 'Segment']
                st.dataframe(matched_rows[display_columns].sort_values(by='Last_Visit_Date'))

                # PDF download for search
                search_pdf = create_pdf(matched_rows[display_columns], f"Search Results for: {search_value}")
                st.download_button(
                    label="📄 Download Search Results as PDF",
                    data=search_pdf,
                    file_name=f"search_results_{search_value}.pdf",
                    mime='application/pdf'
                )
            else:
                st.warning(f"No matching entries found for: {search_value}")
# Data Visualization
    with right_col:
        st.subheader("📈 Segment Analytics")
        rfm_avg = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().reset_index()
        palette = {'High-Value': '#e74c3c', 'Loyal': '#2ecc71', 'At-Risk': '#3498db'}

        bar1, bar2, bar3 = st.columns(3)
        with bar1:
            fig1, ax1 = plt.subplots(figsize=(4, 3))
            sns.barplot(data=rfm_avg, x='Segment', y='Recency', palette=palette, ax=ax1)
            ax1.set_title("Recency", fontsize=10)
            st.pyplot(fig1)
        with bar2:
            fig2, ax2 = plt.subplots(figsize=(4, 3))
            sns.barplot(data=rfm_avg, x='Segment', y='Frequency', palette=palette, ax=ax2)
            ax2.set_title("Frequency", fontsize=10)
            st.pyplot(fig2)
        with bar3:
            fig3, ax3 = plt.subplots(figsize=(4, 3))
            sns.barplot(data=rfm_avg, x='Segment', y='Monetary', palette=palette, ax=ax3)
            ax3.set_title("Monetary", fontsize=10)
            st.pyplot(fig3)

        st.markdown("---")
        st.markdown("##### 📊 Segment Proportions")
        fig4, ax4 = plt.subplots(figsize=(4, 4))
        segment_counts = rfm['Segment'].value_counts()
        ax4.pie(segment_counts, labels=segment_counts.index, autopct='%1.1f%%',
                startangle=140, colors=list(palette.values()))
        ax4.axis('equal')
        st.pyplot(fig4)

        st.markdown("##### 🔄 Frequency vs Monetary")
        fig5, ax5 = plt.subplots(figsize=(5, 4))
        sns.scatterplot(data=rfm, x='Frequency', y='Monetary', hue='Segment', palette=palette, ax=ax5)
        ax5.set_title("F vs M by Segment", fontsize=10)
        st.pyplot(fig5)
