import sys
sys.path.insert(0, '.')
from ml.kmeans_model import train_kmeans, calculate_metrics, get_cluster_analysis, generate_segment_descriptions
import pandas as pd
import numpy as np

# Test get_cluster_analysis
df = pd.DataFrame({
    'Annual Income (k$)': np.random.uniform(15, 100, 50),
    'Spending Score (1-100)': np.random.uniform(1, 100, 50),
    'Cluster': range(50)
})
result = get_cluster_analysis(df, 'Cluster', ['Annual Income (k$)', 'Spending Score (1-100)'])
print('Keys in result:', result.keys())
print('cluster_stats type:', type(result.get('cluster_stats')))
if 'cluster_stats' in result:
    cat_stats = result['cluster_stats']
    print('cluster_stats columns:', cat_stats.columns.tolist() if hasattr(cat_stats, 'columns') else 'N/A')
    print('cluster_stats:')
    print(cat_stats)