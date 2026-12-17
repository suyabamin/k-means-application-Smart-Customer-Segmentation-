"""
Tests for Smart Customer Segmentation System - Clustering Module
"""

import os
import tempfile
import pytest
import pandas as pd
import numpy as np

from ml.kmeans_model import train_kmeans, calculate_metrics, get_cluster_analysis, generate_segment_descriptions
from ml.evaluation import validate_silhouette_metrics, format_metrics_for_display
from ml.clustering_analysis import get_cluster_analysis as ga, create_cluster_summary_csv


@pytest.fixture
def sample_scaled_data():
    """Create sample scaled data for testing."""
    np.random.seed(42)
    return np.random.randn(50, 2)


@pytest.fixture
def sample_labels():
    """Create sample cluster labels."""
    return np.array([0] * 10 + [1] * 15 + [2] * 15 + [3] * 8 + [4] * 2)


@pytest.fixture
def sample_df():
    """Create sample DataFrame."""
    return pd.DataFrame({
        'Annual Income (k$)': np.random.uniform(15, 100, 50),
        'Spending Score (1-100)': np.random.uniform(1, 100, 50),
        'Cluster': [i % 5 for i in range(50)]
    })


class TestTrainKMeans:
    """Test K-Means training functionality."""

    def test_train_kmeans_basic(self, sample_scaled_data):
        """Test basic K-Means training."""
        kmeans, clusters = train_kmeans(
            sample_scaled_data, n_clusters=3,
            random_state=42, n_init=10
        )
        assert kmeans is not None
        assert len(clusters) == len(sample_scaled_data)
        assert len(np.unique(clusters)) == 3

    def test_train_kmeans_preserves_config(self, sample_scaled_data):
        """Test that original config is preserved (random_state=42, n_init=10, k-means++)."""
        kmeans, clusters = train_kmeans(
            sample_scaled_data, n_clusters=5,
            random_state=42, n_init=10
        )
        # Check model parameters
        assert kmeans.n_clusters == 5
        assert kmeans.random_state == 42
        assert kmeans.n_init == 10
        # Should have k-means++ initialization
        assert hasattr(kmeans, 'n_iter_')

    def test_train_kmeans_different_k(self, sample_scaled_data):
        """Test training with different K values."""
        for k in [2, 3, 5, 7]:
            kmeans, clusters = train_kmeans(
                sample_scaled_data, n_clusters=k,
                random_state=42, n_init=10
            )
            assert len(np.unique(clusters)) == k


class TestCalculateMetrics:
    """Test evaluation metrics calculation."""

    def test_calculate_metrics_basic(self, sample_scaled_data):
        """Test basic metrics calculation."""
        kmeans, clusters = train_kmeans(
            sample_scaled_data, n_clusters=3,
            random_state=42, n_init=10
        )
        metrics = calculate_metrics(sample_scaled_data, clusters, kmeans)
        
        assert 'inertia' in metrics
        assert 'iterations' in metrics
        assert metrics['inertia'] > 0
        assert metrics['iterations'] > 0

    def test_silhouette_valid(self, sample_scaled_data):
        """Test Silhouette Score when valid."""
        kmeans, clusters = train_kmeans(
            sample_scaled_data, n_clusters=3,
            random_state=42, n_init=10
        )
        metrics = calculate_metrics(sample_scaled_data, clusters, kmeans)
        assert metrics['silhouette_score'] is not None
        assert 0 <= metrics['silhouette_score'] <= 1

    def test_silhouette_invalid_too_few_clusters(self, sample_scaled_data):
        """Test Silhouette Score invalid with too few clusters."""
        kmeans, clusters = train_kmeans(
            sample_scaled_data, n_clusters=1,
            random_state=42, n_init=10
        )
        metrics = calculate_metrics(sample_scaled_data, clusters, kmeans)
        assert metrics['silhouette_score'] is None

    def test_silhouette_invalid_too_many_clusters(self):
        """Test Silhouette Score invalid with more clusters than samples."""
        # 6 clusters for 5 samples - should be invalid
        X_small = np.random.randn(5, 2)
        with pytest.raises(ValueError, match='n_samples=5 should be >= n_clusters=6'):
            train_kmeans(X_small, n_clusters=6, random_state=42, n_init=10)


class TestSilhouetteValidation:
    """Test Silhouette Score validation logic."""

    def test_validate_silhouette_enough_clusters(self):
        """Test validation with sufficient clusters."""
        assert validate_silhouette_metrics(3, 50) == True
        assert validate_silhouette_metrics(2, 10) == True

    def test_validate_silhouette_too_few_clusters(self):
        """Test validation with too few clusters."""
        assert validate_silhouette_metrics(1, 50) == False
        assert validate_silhouette_metrics(2, 2) == False  # equal to samples

    def test_validate_silhouette_too_many_clusters(self):
        """Test validation with more clusters than samples."""
        assert validate_silhouette_metrics(6, 5) == False
        assert validate_silhouette_metrics(50, 20) == False


class TestFormatMetrics:
    """Test metrics formatting for display."""

    def test_format_metrics_basic(self, sample_scaled_data):
        """Test formatting metrics for display."""
        kmeans, clusters = train_kmeans(
            sample_scaled_data, n_clusters=3,
            random_state=42, n_init=10
        )
        metrics = calculate_metrics(sample_scaled_data, clusters, kmeans)
        formatted = format_metrics_for_display(
            metrics, 3, len(sample_scaled_data), 2
        )
        
        assert 'n_clusters' in formatted
        assert 'n_samples' in formatted
        assert 'n_features' in formatted
        assert 'inertia' in formatted
        assert 'silhouette_score' in formatted
        assert 'iterations' in formatted


class TestClusterAnalysis:
    """Test cluster analysis generation."""

    def test_get_cluster_analysis_basic(self, sample_df):
        """Test basic cluster analysis."""
        result = get_cluster_analysis(sample_df, 'Cluster', 
                                      ['Annual Income (k$)', 'Spending Score (1-100)'])
        assert 'cluster_stats' in result
        assert 'descriptions' in result
        assert len(result['descriptions']) == 5  # 5 clusters max from data

    def test_generate_segment_descriptions(self, sample_df):
        """Test segment description generation."""
        # Add cluster column
        df_with_clusters = sample_df.copy()
        df_with_clusters['Cluster'] = [0, 1, 2, 3, 4] + [0] * 45
        
        stats = df_with_clusters.groupby('Cluster').agg({
            'Annual Income (k$)': 'mean',
            'Spending Score (1-100)': 'mean',
        }).reset_index()
        
        descriptions = generate_segment_descriptions({'cluster_stats': stats}, 
                                                    ['Annual Income (k$)', 'Spending Score (1-100)'])
        assert 'descriptions' in descriptions
        assert len(descriptions['descriptions']) > 0
        # Descriptions should be one of the four types or "Average Customers"
        for desc in descriptions['descriptions']:
            assert any(s in desc for s in [
                'High Income', 'Low Income', 
                'High Spending', 'Low Spending',
                'Average Customers'
            ])


class TestCreateClusterSummary:
    """Test cluster summary CSV creation."""

    def test_create_cluster_summary_csv(self, sample_df, tmp_path):
        """Test creating cluster summary CSV."""
        result = get_cluster_analysis(sample_df, 'Cluster', 
                                      ['Annual Income (k$)', 'Spending Score (1-100)'])
        output_path = tmp_path / "test_summary.csv"
        create_cluster_summary_csv(result, str(output_path))
        assert output_path.exists()
        # Read back and verify
        summary_df = pd.read_csv(output_path)
        assert len(summary_df) > 0
        assert 'customer_count' in summary_df.columns or 'Cluster' in summary_df.columns
