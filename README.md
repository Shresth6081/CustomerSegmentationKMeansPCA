# Mall Customer Segmentation using K-Means and PCA

## Objective
The primary objective of this project is to divide mall customers into distinct groups based on their annual income and spending behavior. The management plans to use these groups for targeted marketing campaigns.

## Dataset Link
The model is trained on the **Mall Customer Segmentation Dataset**. 
* **Source:** [Kaggle Dataset Link](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)

## Libraries Used
* **Pandas & NumPy:** For data loading, manipulation, and numerical computations.
* **Matplotlib & Seaborn:** For generating data visualizations and scatter plots.
* **Scikit-Learn:** For data preprocessing (`StandardScaler`, `LabelEncoder`), clustering (`KMeans`), and dimensionality reduction (`PCA`).

## Methodology
1. **Data Preprocessing:** The dataset was loaded and inspected. The `CustomerID` column was removed as it lacks predictive value. Categorical features like 'Gender' were numerically encoded, and all continuous features were standardized using `StandardScaler` to ensure equal weighting.
2. **Optimal Cluster Selection:** The Elbow Method was plotted to determine the optimal number of clusters for the K-Means algorithm.
3. **Model Training:** A K-Means model was trained using the optimal *K* value, and cluster labels were assigned to each customer.
4. **Dimensionality Reduction:** Principal Component Analysis (PCA) was applied to the standardized dataset to compress the multi-dimensional features into 2 principal components.

## Results
* **Elbow Curve:** The WCSS (Within-Cluster Sum of Squares) plot indicated a distinct "elbow" at *K=5*, making 5 the optimal number of clusters for this dataset.
* **2D Visualization:** By utilizing the 2 principal components derived from PCA, a 2D scatter plot was successfully generated. This plot distinctly maps the 5 segmented customer clusters, allowing for clear visual interpretation of the group boundaries.

## Conclusion
The K-Means analysis successfully segmented customers into five groups, revealing key demographics like high-income, high-spending "target customers." These insights enable management to deploy personalized, highly targeted marketing campaigns to maximize engagement. While K-Means is effective, a limitation is its sensitivity to outliers and the need to manually pre-define the cluster count (K). PCA was highly advantageous in this project, as it efficiently compressed four dimensions down to two, allowing us to easily visualize the complex customer segments on a standard scatter plot.