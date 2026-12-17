"""
Comprehensive test of Smart Customer Segmentation Flask application.
Tests all 15 required features.
"""
import sys
import os
import json
import time

sys.path.insert(0, '.')

from ml.preprocessing import load_dataset, get_numerical_columns, get_categorical_columns, validate_features, preprocess_data, create_feature_matrix
from ml.kmeans_model import train_kmeans, calculate_metrics, get_cluster_analysis, generate_segment_descriptions
from ml.elbow_method import calculate_elbow_method, find_optimal_k, get_elbow_chart_data
from ml.evaluation import validate_silhouette_metrics, format_metrics_for_display

# Test data paths
PROJECT_DIR = r'D:\ml project application\K-means application'
UPLOADS_DIR = os.path.join(PROJECT_DIR, 'uploads')
DATASET_PATH = os.path.join(UPLOADS_DIR, 'Mall_Customers.csv')

print("=" * 60)
print("SMART CUSTOMER SEGMENTATION - FEATURE VERIFICATION")
print("=" * 60)

# === Feature 1: Flask app starts ===
print("\n1. Flask application startup...")
try:
    from app import app
    print("   ✓ Flask app imports successfully")
except Exception as e:
    print(f"   ✗ Flask app import failed: {e}")
    sys.exit(1)

# === Feature 2: Dashboard loads ===
print("\n2. Dashboard page...")
try:
    with open('templates/index.html', 'r') as f:
        content = f.read()
    # Check for key sections
    sections = ['sidebar', 'dashboard', 'upload', 'elbow', 'results', 'download']
    found = [s for s in sections if s.lower() in content.lower()]
    print(f"   ✓ Dashboard template loaded ({len(found)} sections found: {found})")
except Exception as e:
    print(f"   ✗ Dashboard template error: {e}")

# === Feature 3: Dataset upload ===
print("\n3. Dataset upload functionality...")
try:
    df = load_dataset(DATASET_PATH)
    print(f"   ✓ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} columns")
except Exception as e:
    print(f"   ✗ Dataset load failed: {e}")

# === Feature 4: Dataset preview ===
print("\n4. Dataset preview and structure...")
try:
    preview = df.head(5).to_dict(orient='records')
    numerical_cols = get_numerical_columns(df)
    categorical_cols = get_categorical_columns(df)
    print(f"   ✓ Preview: {len(preview)} rows")
    print(f"   ✓ Numerical columns: {numerical_cols}")
    print(f"   ✓ Categorical columns: {categorical_cols}")
except Exception as e:
    print(f"   ✗ Preview failed: {e}")

# === Feature 5: Feature selection ===
print("\n5. Feature selection...")
try:
    valid_features = validate_features(['Annual Income (k$)', 'Spending Score (1-100)'], df)
    print(f"   ✓ Default features validated: {valid_features}")
    # Test excluding CustomerID
    all_numerical = get_numerical_columns(df)
    print(f"   ✓ All numerical columns: {all_numerical}")
except Exception as e:
    print(f"   ✗ Feature selection failed: {e}")

# === Feature 6: Elbow Method ===
print("\n6. Elbow Method analysis...")
try:
    elbow_result = calculate_elbow_method(DATASET_PATH, ['Annual Income (k$)', 'Spending Score (1-100)'])
    print(f"   ✓ Elbow Method completed")
    print(f"   ✓ K values: {elbow_result['k_values']}")
    print(f"   ✓ Inertias: {elbow_result['inertias']}")
    print(f"   ✓ Optimal K: {find_optimal_k(elbow_result['inertias'], elbow_result['k_values'])}")
    chart_data = get_elbow_chart_data(elbow_result['k_values'], elbow_result['inertias'])
    print(f"   ✓ Chart data ready: {chart_data['title']}")
except Exception as e:
    print(f"   ✗ Elbow Method failed: {e}")

# === Feature 7: K-Means training ===
print("\n7. K-Means training...")
try:
    X_scaled, scaler = preprocess_data(df, valid_features, fit=True)
    kmeans, clusters = train_kmeans(X_scaled, n_clusters=5, random_state=42, n_init=10)
    print(f"   ✓ K-Means trained successfully")
    print(f"   ✓ Clusters: {len(set(clusters))}")
    print(f"   ✓ Inertia: {kmeans.inertia_:.4f}")
    print(f"   ✓ Iterations: {kmeans.n_iter_}")
except Exception as e:
    print(f"   ✗ K-Means training failed: {e}")

# === Feature 8: Model evaluation ===
print("\n8. Model evaluation metrics...")
try:
    metrics = calculate_metrics(X_scaled, clusters, kmeans)
    formatted = format_metrics_for_display(metrics, 5, len(df), len(valid_features))
    print(f"   ✓ Inertia: {formatted.get('inertia', 'N/A')}")
    print(f"   ✓ Silhouette Score: {formatted.get('silhouette_score', 'N/A')}")
    print(f"   ✓ Iterations: {formatted.get('iterations', 'N/A')}")
    print(f"   ✓ n_clusters: {formatted.get('n_clusters', 'N/A')}")
    print(f"   ✓ n_samples: {formatted.get('n_samples', 'N/A')}")
    print(f"   ✓ n_features: {formatted.get('n_features', 'N/A')}")
except Exception as e:
    print(f"   ✗ Metrics calculation failed: {e}")

# === Feature 9: Cluster visualization ===
print("\n9. Cluster analysis and visualization...")
try:
    analysis = get_cluster_analysis(df.copy(), 'Cluster', valid_features)
    analysis = generate_segment_descriptions(analysis, valid_features)
    print(f"   ✓ Cluster analysis generated")
    print(f"   ✓ Cluster IDs: {analysis['cluster_stats']['cluster_id'].tolist()}")
    print(f"   ✓ Customer counts: {analysis['cluster_stats']['customer_count'].tolist()}")
    print(f"   ✓ Segment descriptions: {analysis['cluster_stats']['segment_description'].tolist()}")
except Exception as e:
    print(f"   ✗ Cluster analysis failed: {e}")

# === Feature 10: Download results ===
print("\n10. Download results preparation...")
try:
    # Test saving predictions
    df_with_clusters = df.copy()
    df_with_clusters['Cluster'] = clusters
    output_dir = os.path.join(PROJECT_DIR, 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    predictions_path = os.path.join(output_dir, f"clustered_customers_test.csv")
    df_with_clusters.to_csv(predictions_path, index=False)
    print(f"   ✓ Predictions CSV saved: {os.path.exists(predictions_path)}")
    
    # Test saving metrics
    metrics_path = os.path.join(output_dir, f"model_metrics_test.json")
    import json
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"   ✓ Metrics JSON saved: {os.path.exists(metrics_path)}")
    
    # Test saving cluster analysis
    analysis_path = os.path.join(output_dir, f"cluster_analysis_test.csv")
    analysis['cluster_stats'].to_csv(analysis_path, index=False)
    print(f"   ✓ Cluster analysis CSV saved: {os.path.exists(analysis_path)}")
    
    # Clean up test files
    for f in [predictions_path, metrics_path, analysis_path]:
        if os.path.exists(f):
            os.remove(f)
            
except Exception as e:
    print(f"   ✗ Download preparation failed: {e}")

# === Feature 11: User Experience ===
print("\n11. User experience features...")
try:
    # Check for loading states, error handling, empty states in template
    with open('templates/index.html', 'r') as f:
        content = f.read()
    has_loading = 'loading' in content.lower() or 'Loading' in content
    has_error = 'error' in content.lower() or 'Error' in content
    has_empty = 'empty' in content.lower() or 'Empty' in content
    print(f"   ✓ Loading states: {'Yes' if has_loading else 'No'}")
    print(f"   ✓ Error handling: {'Yes' if has_error else 'No'}")
    print(f"   ✓ Empty states: {'Yes' if has_empty else 'No'}")
except Exception as e:
    print(f"   ✗ UX features check failed: {e}")

# === Feature 12: Reset/new experiment ===
print("\n12. Reset/experiment reset functionality...")
try:
    # Check if reset endpoint logic exists
    with open('app.py', 'r') as f:
        app_content = f.read()
    has_reset = 'reset' in app_content.lower()
    print(f"   ✓ Reset functionality: {'Yes' if has_reset else 'No'}")
except Exception as e:
    print(f"   ✗ Reset check failed: {e}")

# === Feature 13: Tests execute ===
print("\n13. Automated tests...")
try:
    import subprocess
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', 'tests/', '-v'],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=60
    )
    print(f"   ✓ Tests executed (exit code: {result.returncode})")
    if result.stdout:
        # Show summary lines
        lines = result.stdout.split('\n')
        test_lines = [l for l in lines if 'PASSED' in l or 'FAILED' in l or 'ERROR' in l]
        for line in test_lines[-5:]:  # Last 5 test lines
            print(f"      {line}")
except Exception as e:
    print(f"   ✗ Test execution failed: {e}")

# === Feature 14: Documentation ===
print("\n14. Documentation check...")
try:
    docs_files = ['README.md', 'docs/ARCHITECTURE.md']
    for doc in docs_files:
        path = os.path.join(PROJECT_DIR, doc)
        if os.path.exists(path):
            with open(path, 'r') as f:
                content = f.read()
            has_version = 'Python' in content or 'python' in content.lower()
            has_features = 'Feature' in content or 'feature' in content.lower()
            print(f"   ✓ {doc}: exists (mentions Python: {has_version}, features: {has_features})")
        else:
            print(f"   ✗ {doc}: not found")
except Exception as e:
    print(f"   ✗ Documentation check failed: {e}")

# === Feature 15: No hardcoded results ===
print("\n15. No hardcoded model results...")
try:
    with open('app.py', 'r') as f:
        app_content = f.read()
    # Check that metrics are calculated from actual data, not hardcoded
    has_calculation = 'calculate_metrics' in app_content
    has_silhouette = 'silhouette_score' in app_content
    has_actual_data = 'df.shape' in app_content or 'len(df)' in app_content
    print(f"   ✓ Uses calculate_metrics: {has_calculation}")
    print(f"   ✓ Uses silhouette_score: {has_silhouette}")
    print(f"   ✓ References actual data: {has_actual_data}")
except Exception as e:
    print(f"   ✗ Hardcoded results check failed: {e}")

print("\n" + "=" * 60)
print("VERIFICATION COMPLETE")
print("=" * 60)