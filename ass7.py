
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load Dataset
df = pd.read_csv("sales_data_sample.csv", encoding="latin1")

print(df.head())

# Select Columns
X = df[['SALES', 'QUANTITYORDERED']]

# Apply K-Means
model = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = model.fit_predict(X)

print("\nCluster Results:")
print(df[['SALES', 'QUANTITYORDERED', 'Cluster']].head())

# Plot Graph
plt.scatter(df['SALES'], df['QUANTITYORDERED'], c=df['Cluster'])
plt.xlabel("Sales")
plt.ylabel("Quantity Ordered")
plt.title("K-Means Clustering")
plt.show()
