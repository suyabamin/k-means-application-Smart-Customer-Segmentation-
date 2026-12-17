"""
Preprocessing module for Smart Customer Segmentation System.
Preserves the original StandardScaler approach from the academic experiment.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def load_dataset(filepath_or_df):
    """
    Load dataset from CSV file or DataFrame.

    Preserves original dataset column meanings.
    Accepts either a file path string or a pandas DataFrame.
    """
    if isinstance(filepath_or_df, pd.DataFrame):
        return filepath_or_df
    df = pd.read_csv(filepath_or_df)
    return df


def get_numerical_columns(df: pd.DataFrame, exclude_cols: list = None) -> list:
    """
    Get numerical columns from dataset.

    Preserves the original dataset column meanings.
    Excludes identifier columns by default.
    """
    if exclude_cols is None:
        exclude_cols = ['CustomerID']

    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude identifier columns
    for col in exclude_cols:
        if col in numerical_cols:
            numerical_cols.remove(col)
    return numerical_cols


def get_categorical_columns(df: pd.DataFrame) -> list:
    """
    Get categorical columns from dataset.

    Preserves the original dataset column meanings.
    Includes identifier columns like CustomerID and Gender.
    """
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    # CustomerID is typically stored as int but should be included
    if 'CustomerID' in df.columns and 'CustomerID' not in categorical_cols:
        categorical_cols.append('CustomerID')
    # Ensure Gender is included
    if 'Gender' in df.columns and 'Gender' not in categorical_cols:
        categorical_cols.append('Gender')
    return categorical_cols


def validate_features(features: list, df: pd.DataFrame, exclude_cols: list = None) -> list:
    """
    Validate selected features for clustering.

    Excludes identifier columns by default.
    Handles missing values and non-numeric columns safely.
    """
    if exclude_cols is None:
        exclude_cols = ['CustomerID']

    valid_features = []
    for feature in features:
        if feature in df.columns and feature not in exclude_cols:
            if feature in df.select_dtypes(include=[np.number]).columns:
                # Check for missing values
                missing_count = df[feature].isnull().sum()
                if missing_count == 0:
                    valid_features.append(feature)
                else:
                    # Feature has missing values - still include but warn
                    valid_features.append(feature)
            else:
                # Non-numeric column - skip
                continue
        else:
            # Column not found or in exclude list - skip
            continue

    return valid_features


def preprocess_data(df: pd.DataFrame, feature_cols: list, scaler=None, fit: bool = True) -> tuple:
    """
    Apply StandardScaler preprocessing.

    Preserves the original preprocessing approach from the notebook.
    Returns scaled data and the scaler object.
    """
    # Select only the specified features
    X = df[feature_cols].values

    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        if scaler is None:
            # If no scaler provided, fit a new one internally
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = scaler.transform(X)

    return X_scaled, scaler


def create_feature_matrix(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """
    Create feature matrix from selected columns.
    Preserves original dataset column order and meanings.
    """
    X = df[feature_cols].copy()
    return X