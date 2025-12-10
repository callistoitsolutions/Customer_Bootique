import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
dataset = pd.read_excel(r"C:\PROJECT\CALLISTO IT SOLUTIONS\1. Customer Segmentation for a Boutique\Boutique_Data_Final.xlsx")

# RFM Calculation grouped by Customer_ID
rfm = dataset.groupby('Customer_ID').agg({
    'Last_Visit_Date': 'max',
    'Total_Orders': 'sum',
    'Total_Spent_INR': 'sum'
}).reset_index()

# Add RFM columns
rfm['Last_Visit_Date'] = pd.to_datetime(rfm['Last_Visit_Date'], errors='coerce')
today = datetime.today()
rfm['Recency'] = (today - rfm['Last_Visit_Date']).dt.days
rfm.rename(columns={'Total_Orders': 'Frequency', 'Total_Spent_INR': 'Monetary'}, inplace=True)

# Prepare data for clustering
rfm_data = rfm[['Recency', 'Frequency', 'Monetary']]
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_data)

# KMeans Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# Analyze cluster centers
centers = pd.DataFrame(kmeans.cluster_centers_, columns=['Recency', 'Frequency', 'Monetary'])
centers['Cluster'] = centers.index
centers['Score'] = centers['Monetary'] + centers['Frequency'] - centers['Recency']
sorted_centers = centers.sort_values(by='Score', ascending=False).reset_index(drop=True)

# Map clusters to customer segments
segment_map = {0: 'High-Value', 1: 'Loyal', 2: 'At-Risk'}
sorted_centers['Segment'] = sorted_centers.index.map(segment_map)
cluster_to_segment = dict(zip(sorted_centers['Cluster'], sorted_centers['Segment']))
rfm['Segment'] = rfm['Cluster'].map(cluster_to_segment)

# Merge with original dataset to bring back Name, Age, Gender, City
merged = pd.merge(rfm, dataset[['Customer_ID', 'Name', 'Age', 'Gender', 'City']], on='Customer_ID', how='left')
merged = merged.drop_duplicates(subset='Customer_ID')  # Keep only one entry per customer

# Define insights and marketing ideas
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

#---------- Visualization----------

# Calculate average values per Segment
rfm_avg = rfm.groupby('Segment')[['Recency', 'Frequency', 'Monetary']].mean().reset_index()

# Set a consistent color palette
palette = {'High-Value': '#e74c3c', 'Loyal': '#2ecc71', 'At-Risk': '#3498db'}

# Plot Segment vs Recency
plt.figure(figsize=(6, 4))
sns.barplot(data=rfm_avg, x='Segment', y='Recency', palette=palette)
plt.title("Segment vs Recency")
plt.xlabel("Customer Segment", fontsize=12, color='blue')
plt.ylabel("Average Recency", fontsize=12, color='blue')
plt.tight_layout()
plt.show()

# Plot Segment vs Frequency
plt.figure(figsize=(6, 4))
sns.barplot(data=rfm_avg, x='Segment', y='Frequency', palette=palette)
plt.title("Segment vs Frequency")
plt.xlabel("Customer Segment", fontsize=12, color='blue')
plt.ylabel("Average Frequency", fontsize=12, color='blue')
plt.tight_layout()
plt.show()

# Plot Segment vs Monetary
plt.figure(figsize=(6, 4))
sns.barplot(data=rfm_avg, x='Segment', y='Monetary', palette=palette)
plt.title("Segment vs Monetary")
plt.xlabel("Customer Segment", fontsize=12, color='blue')
plt.ylabel("Average Monetary Value", fontsize=12, color='blue')
plt.tight_layout()
plt.show()




# ========== 2. Pie Chart: Customer Segment Proportions ==========

segment_counts = rfm['Segment'].value_counts()
colors = ['#2ecc71', '#3498db', '#e74c3c']  # Green, Blue, Red

plt.figure(figsize=(6, 6))
plt.pie(segment_counts, labels=segment_counts.index, autopct='%1.1f%%', startangle=140, colors=colors)
plt.title("Customer Segment Proportions")
plt.axis('equal')
plt.show()

# ========== 3. Scatter Plots with Clusters Color-Coded ==========

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=rfm,
    x='Frequency',
    y='Monetary',
    hue='Segment',
    palette={
        'High-Value': '#2ecc71',
        'Loyal': '#3498db',
        'At-Risk': '#e74c3c'
    }
)

# Add titles and labels
plt.title("Frequency vs Monetary by Customer Segment")
plt.xlabel("Frequency (Total Orders)")
plt.ylabel("Monetary (Total Spent INR)")
plt.grid(True)
plt.legend(title="Segment")

# Show the plot
plt.show()










# Create summary table
summary_table = merged.groupby('Segment').agg(Customer_Count=('Customer_ID', 'count')).reset_index()
summary_table['Business_Insight'] = summary_table['Segment'].map(lambda x: insight_dict[x]['Business_Insight'])
summary_table['Marketing_Ideas'] = summary_table['Segment'].map(lambda x: insight_dict[x]['Marketing_Ideas'])

# Sort segments
segment_order = ['High-Value', 'Loyal', 'At-Risk']
summary_table['Segment'] = pd.Categorical(summary_table['Segment'], categories=segment_order, ordered=True)
summary_table = summary_table.sort_values('Segment')

# Display summary
print("\n📊 Customer Segment Summary:\n")
print(f"{'Segment':<12} {'Customer_Count':<15} {'Business_Insight':<50} {'Marketing_Ideas'}")
print("-" * 120)
for _, row in summary_table.iterrows():
    print(f"{row['Segment']:<12} {row['Customer_Count']:<15} {row['Business_Insight']:<50} {row['Marketing_Ideas']}")

# Allow user to view customers from a specific segment
selected_segment = input("\n🔍 Enter a customer type to view (High-Value / Loyal / At-Risk): ").strip()
if selected_segment in segment_order:
    filtered = merged[merged['Segment'] == selected_segment][[
        'Customer_ID', 'Name', 'Age', 'Gender', 'City', 'Recency', 'Frequency', 'Monetary'
    ]]
    print(f"\n📋 Customers in Segment: {selected_segment}\n")
    print(filtered.to_string(index=False))
else:
    print("❌ Invalid segment name. Please enter exactly: High-Value, Loyal, or At-Risk.")



# Direct intuitive search across full dataset to show all entries
allowed_columns = ['Name', 'City', 'Customer_ID', 'Gender']
search_value = input("\n🔍 Enter any customer info (Name, City, Customer_ID, or Gender): ").strip()

# Try to convert to number if possible (for Customer_ID)
try:
    search_value_numeric = float(search_value) if '.' in search_value else int(search_value)
except:
    search_value_numeric = None

matched_rows = pd.DataFrame()

for col in allowed_columns:
    col_dtype = dataset[col].dtype

    if np.issubdtype(col_dtype, np.number) and search_value_numeric is not None:
        matches = dataset[dataset[col] == search_value_numeric]
    elif col == 'Gender':
        matches = dataset[dataset[col].str.lower() == search_value.lower()]
    else:
        matches = dataset[dataset[col].astype(str).str.contains(search_value, case=False, na=False)]

    matched_rows = pd.concat([matched_rows, matches])

# Remove duplicate rows, but keep all transaction entries (not deduped by customer)
matched_rows = matched_rows.drop_duplicates()

# Optional: add segment info from rfm
matched_rows = pd.merge(matched_rows, rfm[['Customer_ID', 'Segment']], on='Customer_ID', how='left')

# Display result
if not matched_rows.empty:
    print(f"\n✅ Found {len(matched_rows)} matching transaction(s):\n")
    display_columns = ['Customer_ID', 'Name', 'Age', 'Gender', 'City', 'Last_Visit_Date', 'Total_Orders', 'Total_Spent_INR', 'Segment']
    print(matched_rows[display_columns].sort_values(by='Last_Visit_Date').to_string(index=False))
else:
    print(f"\n❌ No matching customer entries found for '{search_value}'.")
    
    
