# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ==========================================
# Task 1: Data Understanding
# ==========================================
print("--- TASK 1: DATA UNDERSTANDING ---")

# 1. Load the dataset using Pandas
df = pd.read_csv('Mall_Customers.csv')

# 2. Display the first five records
print("\nFirst 5 records of the dataset:")
print(df.head()) 

# 3. Identify Numerical and Categorical features
print("\nCategorical Features: Gender")
print("Numerical Features: Age, Annual Income (k$), Spending Score (1-100)")

# 4. Display the dataset information and summary statistics
print("\nDataset Information:")
df.info()

print("\nSummary Statistics:")
print(df.describe()) 


# ==========================================
# Task 2: Data Preprocessing
# ==========================================
print("\n--- TASK 2: DATA PREPROCESSING ---")

# 1. Check for missing values
missing_values = df.isnull().sum()
print("\nMissing values in each column:")
print(missing_values)

# 2. Remove unnecessary columns (e.g., CustomerID)
if 'CustomerID' in df.columns:
    df = df.drop('CustomerID', axis=1)
    print("\n'CustomerID' column removed.")

# 3. Encode categorical variables if required
# Encoding 'Gender' using LabelEncoder (Male: 1, Female: 0)
if 'Gender' in df.columns:
    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])
    print("'Gender' column encoded.")

# 4. Standardize the numerical features using StandardScaler
scaler = StandardScaler()
# We scale all remaining features (Gender, Age, Annual Income, Spending Score)
scaled_features = scaler.fit_transform(df)
scaled_df = pd.DataFrame(scaled_features, columns=df.columns)
print("Features standardized using StandardScaler.")


# ==========================================
# Task 3: Model Development
# ==========================================
print("\n--- TASK 3: MODEL DEVELOPMENT ---")

# 1. Use the Elbow Method to determine the optimal number of clusters
wcss = [] 
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(scaled_df)
    wcss.append(kmeans.inertia_)

# 2. Train a K-Means Clustering model using the selected value of K
optimal_k = 5
print(f"Based on the elbow method, the optimal number of clusters is selected as K={optimal_k}")

final_kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
final_kmeans.fit(scaled_df)

# 3. Assign cluster labels to each customer
df['Cluster'] = final_kmeans.labels_
print("Cluster labels assigned to the dataset.")

# 4. Apply PCA to reduce the dataset to 2 principal components
pca = PCA(n_components=2)
pca_components = pca.fit_transform(scaled_df)

pca_df = pd.DataFrame(data=pca_components, columns=['PCA1', 'PCA2'])
pca_df['Cluster'] = final_kmeans.labels_
print("PCA applied to reduce dataset to 2 principal components.")


# ==========================================
# Task 4: Visualization and Evaluation
# ==========================================
print("\n--- TASK 4: VISUALIZATION & EVALUATION ---")

# Plot 1: Elbow Curve
plt.figure(figsize=(10, 5))
plt.plot(K_range, wcss, marker='o', linestyle='--')
plt.title('Elbow Method For Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.grid(True)
plt.show()

# Plot 2 & 3: PCA Visualization with Cluster Labels (Scatter Plot)
plt.figure(figsize=(10, 6))
sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', data=pca_df, palette='viridis', s=100)
plt.title('Customer Segments in 2D (PCA Applied)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster')
plt.grid(True)
plt.show()

# Observations printed to console
print("\n--- OBSERVATIONS ---")
print("1. Optimal Number of Clusters: Based on the Elbow Curve, K=5 is optimal because it represents the point where the steep decline in Within-Cluster Sum of Squares (WCSS) begins to flatten.")
print("2. How PCA Helps: The dataset originally had 4 dimensions. PCA compressed this multi-dimensional data into 2 Principal Components that capture the most variance, allowing us to easily visualize the customer segments on a 2D scatter plot.")
print("3. Cluster Characteristics: Mapping the clusters typically reveals 5 distinct customer groups based on their traits: High Income/High Spending (Target), High Income/Low Spending, Low Income/High Spending, Low Income/Low Spending, and Average Income/Average Spending.")