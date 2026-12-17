"""
Evaluation module for Smart Customer Segmentation System.
Calculates model evaluation metrics using actual model outputs.
"""

import numpy as np
from ml.kmeans_model import calculate_metrics


def validate_silhouette_metrics(n_clusters: int, n_samples: int) -> bool:
    """
    Validate whether Silhouette Score can be calculated.
    
    Silhouette Score must only be calculated when mathematically valid:
    - At least two clusters
    - Fewer clusters than samples
    """
    if n_clusters < 2:
        return False
    if n_samples <= n_clusters:
        return False
    return True


def format_metrics_for_display(metrics: dict, n_clusters: int, 
                                n_samples: int, n_features: int) -> dict:
    """
    Format metrics for display in simple language.
    
    Clearly explain metrics to the user.
    """
    formatted = {
        'n_clusters': n_clusters,
        'n_samples': n_samples,
        'n_features': n_features,
    }
    
    # Inertia
    if metrics.get('inertia') is not None:
        formatted['inertia'] = f"{metrics['inertia']:.4f}"
    else:
        formatted['inertia'] = "N/A"
    
    # Silhouette Score
    if metrics.get('silhouette_score') is not None:
        formatted['silhouette_score'] = f"{metrics['silhouette_score']:.4f}"
        # Explain what silhouette score means
        formatted['silhouette_explanation'] = (
            "Silhouette Score measures how similar an object is to its "
            "own cluster compared to other clusters. Range: -1 to 1, "
            "where higher indicates better-defined clusters."
        )
    else:
        formatted['silhouette_score'] = "Not valid (need ≥2 clusters < n_samples)"
        formatted['silhouette_explanation'] = ""
    
    # Iterations
    if metrics.get('iterations') is not None:
        formatted['iterations'] = f"{metrics['iterations']} iterations"
    else:
        formatted['iterations'] = "N/A"
    
    return formatted