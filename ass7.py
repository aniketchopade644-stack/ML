import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
# Load the dataset
data = pd.read_csv("sales_data_sample.csv", encoding="latin1")
print("First five rows:")
print(data.head())
# Select numerical columns
X =data.select_dtypes(include=["number"])
# Handle missing values
X =X.fillna(X.median())
# Normalize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)
data["KMeans_Cluster"] = kmeans_labels
print("\nK-Means Cluster Counts:")
print(data["KMeans_Cluster"].value_counts())
# Hierarchical Clustering
hierarchical = AgglomerativeClustering(n_clusters=3)
hierarchical_labels = hierarchical.fit_predict(X_scaled)
data["Hierarchical_Cluster"] = hierarchical_labels
print("\nHierarchical Cluster Counts:")
print(data["Hierarchical_Cluster"].value_counts())
# Display clustered data
print("\nClustered Dataset:")
print(data.head())
