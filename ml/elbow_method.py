"""
Elbow Method module for Smart Customer Segmentation System.
Preserves the original Elbow Method logic from the academic experiment.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from ml.preprocessing import load_dataset, get_numerical_columns, validate_features


def calculate_elbow_method(filepath: str, feature_cols: list, 
                           k_range: range = None) -> dict:
    """
    Calculate inertia for multiple K values using the Elbow Method.
    
    Preserves the original Elbow Method logic from the notebook.
    """
    if k_range is None:
        k_range = range(1, 11)  # Default: K from 1 to 10
    
    # Load dataset
    df = load_dataset(filepath)
    
    # Validate features
    valid_features = validate_features(feature_cols, df)
    
    if len(valid_features) < 1:
        raise ValueError("No valid features selected for Elbow Method")
    
    # Select features
    X = df[valid_features].values
    
    # Apply StandardScaler
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Calculate inertia for each K
    inertias = []
    for k in k_range:
        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
            init='k-means++'
        )
        kmeans.fit(X_scaled)
        inertias.append(float(kmeans.inertia_))
    
    return {
        'k_values': list(k_range),
        'inertias': inertias,
        'feature_cols': valid_features,
        'n_samples': df.shape[0],
        'n_features': len(valid_features)
    }


def find_optimal_k(inertias: list, k_values: list) -> int:
    """
    Find the 'elbow' point using the knee detection approach.
    
    Returns the K value at the elbow point.
    This is a decision-support technique, not a mathematical guarantee.
    """
    if len(inertias) < 3:
        return k_values[0] if k_values else 1
    
    # Simple method: find where the decrease in inertia starts to slow down
    # This is heuristic - present as decision support
    differences = [inertias[i] - inertias[i+1] for i in range(len(inertias)-1)]
    
    if len(differences) == 0:
        return k_values[0]
    
    # Find the point where the difference is maximum (biggest drop)
    # This often corresponds to the elbow
    max_diff_idx = differences.index(max(differences))
    
    return k_values[max_diff_idx]


def get_elbow_chart_data(k_values: list, inertias: list) -> dict:
    """
    Get data for Chart.js Elbow Method chart.
    """
    return {
        'labels': k_values,
        'data': inertias,
        'chart_type': 'line',
        'title': 'Elbow Method - Inertia vs. Number of Clusters',
        'x_label': 'Number of Clusters (K)',
        'y_label': 'Inertia'
    }