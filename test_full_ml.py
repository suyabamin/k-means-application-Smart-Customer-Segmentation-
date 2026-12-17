import sys
import numpy as np
sys.path.insert(0, '.')

from ml.preprocessing import load_dataset, get_numerical_columns, get_categorical_columns, validate_features, preprocess_data, create_feature_matrix
from ml.kmeans_model import train_kmeans, calculate_metrics, get_cluster_analysis, generate_segment_descriptions
from ml.elbow_method import calculate_elbow_method, find_optimal_k, get_elbow_chart_data
from ml.evaluation import validate_silhouette_metrics, format_metrics_for_display
from ml.clustering_analysis import get_cluster_analysis as get_cl_analysis, create_cluster_summary_csv

print('All ML modules imported successfully')

# Test loading the dataset
df = load_dataset('uploads/Mall_Customers.csv')
print(f'Dataset loaded: {df.shape[0]} samples, {df.shape[1]} columns')
print(f'Columns: {df.columns.tolist()}')

# Test feature columns
numerical_cols = get_numerical_columns(df)
categorical_cols = get_categorical_columns(df)
print(f'Numerical columns: {numerical_cols}')
print(f'Categorical columns: {categorical_cols}')

# Test feature validation
valid_features = validate_features(['Annual Income (k$)', 'Spending Score (1-100)'], df)
print(f'Valid features: {valid_features}')

# Test preprocessing
X_scaled, scaler = preprocess_data(df, valid_features, fit=True)
print(f'Preprocessed shape: {X_scaled.shape}')

# Test K-Means training
kmeans, clusters = train_kmeans(X_scaled, n_clusters=5, random_state=42, n_init=10)
print(f'K-Means trained: {len(np.unique(clusters))} clusters')
print(f'Inertia: {kmeans.inertia_:.4f}')

# Test metrics
metrics = calculate_metrics(X_scaled, clusters, kmeans)
print(f'Metrics: {metrics}')

# Test silhouette validation
valid = validate_silhouette_metrics(n_clusters=5, n_samples=len(df))
print(f'Silhouette valid: {valid}')