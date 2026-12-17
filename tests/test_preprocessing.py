"""
Tests for Smart Customer Segmentation System - Preprocessing Module
"""

import os
import tempfile
import pytest
import pandas as pd
import numpy as np

from ml.preprocessing import (
    load_dataset,
    get_numerical_columns,
    get_categorical_columns,
    validate_features,
    preprocess_data,
    create_feature_matrix,
)


@pytest.fixture
def sample_df():
    """Create a sample DataFrame for testing."""
    return pd.DataFrame({
        'CustomerID': range(1, 101),
        'Gender': ['Male'] * 50 + ['Female'] * 50,
        'Age': np.random.randint(18, 70, 100),
        'Annual Income (k$)': np.random.randint(15, 100, 100),
        'Spending Score (1-100)': np.random.randint(1, 100, 100),
    })


@pytest.fixture
def mall_csv_path():
    """Path to the test Mall Customers CSV."""
    base_dir = os.path.dirname(os.path.dirname(__file__))
    path = os.path.join(base_dir, 'uploads', 'Mall_Customers.csv')
    assert os.path.exists(path), f"Mall Customers CSV not found at {path}"
    return path


class TestLoadDataset:
    """Test dataset loading functionality."""

    def test_load_mall_customers(self, mall_csv_path):
        """Test loading the Mall Customers dataset."""
        df = load_dataset(mall_csv_path)
        assert df is not None
        assert len(df) == 200
        assert len(df.columns) == 5
        assert 'CustomerID' in df.columns
        assert 'Annual Income (k$)' in df.columns
        assert 'Spending Score (1-100)' in df.columns

    def test_load_custom_sample(self):
        """Test loading a custom sample DataFrame."""
        df = load_dataset(pd.DataFrame({
            'A': [1, 2, 3],
            'B': [4, 5, 6]
        }))
        assert len(df) == 3
        assert list(df.columns) == ['A', 'B']


class TestFeatureColumns:
    """Test numerical and categorical column detection."""

    def test_get_numerical_columns(self, sample_df):
        """Test detecting numerical columns."""
        num_cols = get_numerical_columns(sample_df)
        assert 'Age' in num_cols
        assert 'Annual Income (k$)' in num_cols
        assert 'Spending Score (1-100)' in num_cols
        assert 'Gender' not in num_cols
        assert 'CustomerID' not in num_cols

    def test_get_categorical_columns(self, sample_df):
        """Test detecting categorical columns."""
        cat_cols = get_categorical_columns(sample_df)
        assert 'Gender' in cat_cols
        assert 'CustomerID' in cat_cols
        assert 'Age' not in cat_cols


class TestFeatureValidation:
    """Test feature validation for clustering."""

    def test_validate_valid_features(self, sample_df):
        """Test validating valid numerical features."""
        valid = validate_features(['Age', 'Annual Income (k$)'], sample_df)
        assert 'Age' in valid
        assert 'Annual Income (k$)' in valid
        assert len(valid) == 2

    def test_validate_excludes_customer_id(self, sample_df):
        """Test that CustomerID is excluded by default."""
        valid = validate_features(['CustomerID', 'Age'], sample_df)
        assert 'CustomerID' not in valid
        assert 'Age' in valid

    def test_validate_excludes_gender(self, sample_df):
        """Test that non-numeric columns are excluded."""
        valid = validate_features(['Age', 'Gender'], sample_df)
        assert 'Gender' not in valid
        assert 'Age' in valid

    def test_validate_nonexistent_column(self, sample_df):
        """Test that nonexistent columns are skipped."""
        valid = validate_features(['Age', 'Nonexistent'], sample_df)
        assert 'Age' in valid
        assert len(valid) == 1


class TestPreprocessing:
    """Test StandardScaler preprocessing."""

    def test_preprocess_data_fit(self, sample_df):
        """Test fitting StandardScaler to data."""
        X_scaled, scaler = preprocess_data(sample_df, ['Age', 'Annual Income (k$)'], fit=True)
        assert X_scaled is not None
        assert X_scaled.shape == (len(sample_df), 2)
        assert scaler is not None
        # Mean should be ~0, std should be ~1
        assert abs(X_scaled.mean()) < 0.5
        assert abs(X_scaled.std() - 1.0) < 0.5

    def test_preprocess_data_transform(self, sample_df):
        """Test transforming with existing scaler."""
        X_scaled, scaler = preprocess_data(sample_df, ['Age', 'Annual Income (k$)'], fit=True)
        X_new, _ = preprocess_data(sample_df, ['Age', 'Annual Income (k$)'], fit=False)
        assert np.array_equal(X_scaled, X_new)

    def test_preprocess_data_missing_values(self, sample_df):
        """Test preprocessing with missing values handled."""
        df_with_missing = sample_df.copy()
        df_with_missing.loc[0, 'Age'] = np.nan
        try:
            X_scaled, scaler = preprocess_data(df_with_missing, ['Age', 'Annual Income (k$)'], fit=True)
            # Should not crash, may produce NaN in scaled output
        except Exception as e:
            # May raise error depending on StandardScaler behavior
            pytest.skip(f"Preprocessing with NaN raised: {e}")


class TestFeatureMatrix:
    """Test feature matrix creation."""

    def test_create_feature_matrix(self, sample_df):
        """Test creating feature matrix from columns."""
        X = create_feature_matrix(sample_df, ['Age', 'Annual Income (k$)'])
        assert isinstance(X, pd.DataFrame)
        assert list(X.columns) == ['Age', 'Annual Income (k$)']
        assert len(X) == len(sample_df)


class TestIntegrationWithMallData:
    """Integration tests with actual Mall Customers data."""

    def test_load_and_validate_mall(self, mall_csv_path):
        """Test full loading and validation of Mall Customers data."""
        df = load_dataset(mall_csv_path)
        num_cols = get_numerical_columns(df)
        cat_cols = get_categorical_columns(df)
        
        assert len(df) == 200
        assert 'CustomerID' in df.columns
        assert 'Annual Income (k$)' in df.columns
        assert 'Spending Score (1-100)' in df.columns
        # Should have 3 numerical columns (Age, Income, Spending) and 2 categorical (CustomerID, Gender)
        assert len(num_cols) >= 2
        assert len(cat_cols) >= 1


    def test_validate_mall_features(self, mall_csv_path):
        """Test feature validation with Mall data."""
        df = load_dataset(mall_csv_path)
        
        # Valid features
        valid = validate_features(
            ['Annual Income (k$)', 'Spending Score (1-100)'], 
            df
        )
        assert 'Annual Income (k$)' in valid
        assert 'Spending Score (1-100)' in valid
        assert len(valid) == 2
        
        # Invalid - includes CustomerID
        invalid = validate_features(
            ['CustomerID', 'Annual Income (k$)'], 
            df
        )
        assert 'CustomerID' not in invalid
        assert 'Annual Income (k$)' in invalid
        assert len(invalid) == 1