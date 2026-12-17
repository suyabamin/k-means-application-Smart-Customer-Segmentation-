"""
Clustering analysis module for Smart Customer Segmentation System.
Generates cluster analysis and summaries.
"""

import pandas as pd
import numpy as np


def get_cluster_analysis(df: pd.DataFrame, cluster_col: str,
                         feature_cols: list) -> dict:
    """
    Generate comprehensive cluster analysis summary.
    
    Returns cluster ID, customer count, and average values for each feature.
    """
    # Group by cluster and calculate statistics
    cluster_stats = df.groupby(cluster_col).agg(
        **{f'avg_{col.lower().replace(" ", "_")}': (col, 'mean') for col in feature_cols}
    ).reset_index()
    cluster_stats.insert(1, 'customer_count', df.groupby(cluster_col).size().values)
    cluster_stats.rename(columns={cluster_col: 'cluster_id'}, inplace=True)
    income_col = f'avg_{feature_cols[0].lower().replace(" ", "_")}'
    spending_col = f'avg_{feature_cols[1].lower().replace(" ", "_")}'
    
    # Rename columns for clarity
    # Generate segment descriptions
    descriptions = []
    for _, row in cluster_stats.iterrows():
        income = row.get(income_col, 0)
        spending = row.get(spending_col, 0)
        
        # Calculate medians from all clusters for description
        all_incomes = cluster_stats.get(income_col, pd.Series(dtype=float)).values
        all_spendings = cluster_stats.get(spending_col, pd.Series(dtype=float)).values
        
        if len(all_incomes) > 0 and len(all_spendings) > 0:
            income_median = np.median(all_incomes)
            spending_median = np.median(all_spendings)
        else:
            income_median = income
            spending_median = spending
        
        if income > income_median and spending > spending_median:
            desc = "High Income, High Spending"
        elif income > income_median and spending <= spending_median:
            desc = "High Income, Low Spending"
        elif income <= income_median and spending > spending_median:
            desc = "Low Income, High Spending"
        elif income <= income_median and spending <= spending_median:
            desc = "Low Income, Low Spending"
        else:
            desc = "Average Customers"
        
        descriptions.append(desc)
    
    cluster_stats['segment_description'] = descriptions
    
    # Reorder columns: Cluster ID, Customer Count, then averages, then description
    cols = ['cluster_id', 'customer_count'] + [
        c for c in cluster_stats.columns
        if c not in ['cluster_id', 'customer_count', 'segment_description']
    ] + ['segment_description']
    cluster_stats = cluster_stats[cols]
    
    return {
        'cluster_stats': cluster_stats,
        'descriptions': descriptions
    }


def create_cluster_summary_csv(cluster_analysis: dict, output_path: str):
    """
    Create CSV file with cluster summary.
    """
    cluster_analysis['cluster_stats'].to_csv(output_path, index=False)
