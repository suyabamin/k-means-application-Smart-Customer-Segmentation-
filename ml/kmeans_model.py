"""K-Means model functions used by the segmentation application."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def train_kmeans(X_scaled: np.ndarray, n_clusters: int, random_state: int = 42,
                 n_init: int = 10, init: str = 'k-means++') -> tuple:
    model = KMeans(n_clusters=n_clusters, random_state=random_state,
                   n_init=n_init, init=init)
    return model, model.fit_predict(X_scaled)


def calculate_metrics(X_scaled: np.ndarray, clusters: np.ndarray, kmeans: object) -> dict:
    unique_clusters = np.unique(clusters)
    silhouette = None
    if 2 <= len(unique_clusters) < len(clusters):
        silhouette = float(round(silhouette_score(X_scaled, clusters), 4))
    return {
        'inertia': float(kmeans.inertia_),
        'iterations': int(kmeans.n_iter_),
        'silhouette_score': silhouette
    }


def get_cluster_analysis(df: pd.DataFrame, cluster_col: str, feature_cols: list) -> dict:
    """Return per-cluster counts, feature averages and descriptions."""
    stats = df.groupby(cluster_col)[feature_cols].mean().reset_index()
    stats.insert(1, 'customer_count', df.groupby(cluster_col).size().values)
    stats.rename(columns={
        cluster_col: 'cluster_id',
        **{col: f'avg_{col.lower().replace(" ", "_")}' for col in feature_cols}
    }, inplace=True)
    return generate_segment_descriptions({'cluster_stats': stats}, feature_cols)


def generate_segment_descriptions(analysis, feature_cols: list):
    """Add data-derived segment labels; accepts a stats frame or result dict."""
    result_dict = isinstance(analysis, dict)
    stats = analysis['cluster_stats'] if result_dict else analysis
    income_col = f'avg_{feature_cols[0].lower().replace(" ", "_")}'
    spending_col = f'avg_{feature_cols[1].lower().replace(" ", "_")}'
    if income_col not in stats.columns:
        income_col = feature_cols[0]
    if spending_col not in stats.columns:
        spending_col = feature_cols[1]
    income_mid = (stats[income_col].min() + stats[income_col].max()) / 2
    spending_mid = (stats[spending_col].min() + stats[spending_col].max()) / 2
    descriptions = []
    for _, row in stats.iterrows():
        high_income = row[income_col] > income_mid
        high_spending = row[spending_col] > spending_mid
        descriptions.append((
            'High Income' if high_income else 'Low Income'
        ) + ', ' + ('High Spending' if high_spending else 'Low Spending'))
    stats['segment_description'] = descriptions
    if result_dict:
        analysis['descriptions'] = descriptions
        return analysis
    return stats
