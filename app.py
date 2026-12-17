"""
Flask application for Smart Customer Segmentation System.

Backend API for K-Means clustering web application.
Preserves original K-Means logic from academic experiment.
"""

import os
import json
import uuid
import tempfile
import glob
from pathlib import Path

from flask import Flask, render_template, request, jsonify, send_from_directory, session
import pandas as pd
import numpy as np

from ml.preprocessing import (
    load_dataset, get_numerical_columns, get_categorical_columns,
    validate_features, preprocess_data, create_feature_matrix
)
from ml.kmeans_model import train_kmeans, calculate_metrics, get_cluster_analysis, generate_segment_descriptions
from ml.elbow_method import calculate_elbow_method, find_optimal_k, get_elbow_chart_data
from ml.evaluation import validate_silhouette_metrics, format_metrics_for_display
from ml.clustering_analysis import get_cluster_analysis, create_cluster_summary_csv

from config import Config

# In production Vercel serves public/ assets from its CDN before invoking the
# Flask function. Keep Flask's static route for local `python app.py` runs only.
app = Flask(
    __name__,
    static_folder=None if os.getenv('VERCEL') else 'public/static',
    static_url_path='/static'
)
app.config.from_object(Config)

# In-memory storage for experiment data (per session)
# In production, use a proper database or persistent storage
experiments = {}


def allowed_file(filename):
    """Check if uploaded file has allowed extension."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def save_uploaded_file(file_storage):
    """Save uploaded file with safe filename."""
    import secrets
    import string
    import datetime
    
    # Generate safe filename
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    safe_name = f"{timestamp}_{secrets.token_hex(4)}_{file_storage.filename}"
    
    # Save to uploads folder
    upload_dir = app.config['UPLOAD_FOLDER']
    os.makedirs(upload_dir, exist_ok=True)
    filepath = os.path.join(upload_dir, safe_name)
    file_storage.save(filepath)
    
    return filepath


@app.route('/')
def index():
    """Main dashboard page."""
    return render_template('index.html')


@app.route('/api/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'message': 'Smart Customer Segmentation System is running',
        'version': '1.0.0'
    })


@app.route('/api/upload', methods=['POST'])
def upload_dataset():
    """
    Upload and validate CSV dataset.
    
    Security:
    - Restrict to CSV files
    - Enforce file size limit
    - Validate file contents
    - Generate safe server-side filenames
    - Prevent path traversal
    """
    if 'file' not in request.files:
        return jsonify({
            'success': False,
            'error': 'No file part in the request'
        }), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({
            'success': False,
            'error': 'No file selected'
        }), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            'success': False,
            'error': 'Invalid file type. Only CSV files are allowed.'
        }), 400
    
    try:
        # Save uploaded file securely
        filepath = save_uploaded_file(file)
        
        # Load and validate dataset
        df = load_dataset(filepath)
        
        # Basic dataset info
        dataset_info = {
            'filename': file.filename,
            'safe_filename': Path(filepath).name,
            'dimensions': {
                'rows': df.shape[0],
                'columns': df.shape[1]
            },
            'columns': df.columns.tolist(),
            'missing_values': {
                col: int(df[col].isnull().sum()) 
                for col in df.columns 
                if df[col].isnull().any()
            },
            'numerical_columns': get_numerical_columns(df),
            'categorical_columns': get_categorical_columns(df)
        }
        
        # Generate experiment ID
        experiment_id = str(uuid.uuid4())
        
        # Store experiment data
        experiments[experiment_id] = {
            'filepath': filepath,
            'dataset_info': dataset_info,
            'features': [],
            'selected_features': [],
            'k_value': Config.DEFAULT_N_CLUSTERS,
            'random_state': Config.DEFAULT_RANDOM_STATE,
            'n_init': Config.DEFAULT_N_INIT
        }
        
        return jsonify({
            'success': True,
            'experiment_id': experiment_id,
            'dataset_info': dataset_info
        })
        
    except Exception as e:
        # Clean up on error
        if 'filepath' in locals() and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except:
                pass
        
        return jsonify({
            'success': False,
            'error': f'Error processing uploaded file: {str(e)}'
        }), 500


@app.route('/api/dataset/preview/<experiment_id>')
def dataset_preview(experiment_id):
    """Get dataset preview and structure."""
    if experiment_id not in experiments:
        return jsonify({'success': False, 'error': 'Experiment not found'}), 404
    
    exp = experiments[experiment_id]
    df = pd.read_csv(exp['filepath'])
    
    # Get first 10 rows for preview
    preview = df.head(10).to_dict(orient='records')
    
    # Separate numerical and categorical columns
    numerical_cols = get_numerical_columns(df)
    categorical_cols = get_categorical_columns(df)
    
    return jsonify({
        'success': True,
        'preview': preview,
        'columns': df.columns.tolist(),
        'numerical_columns': numerical_cols,
        'categorical_columns': categorical_cols,
        'dataset_info': exp['dataset_info']
    })


@app.route('/api/elbow', methods=['POST'])
def elbow_method():
    """
    Execute Elbow Method analysis.
    
    Calculate inertia for multiple K values.
    Generate data for Chart.js elbow chart.
    """
    if 'experiment_id' not in request.args:
        return jsonify({'success': False, 'error': 'Missing experiment_id parameter'}), 400
    
    experiment_id = request.args.get('experiment_id')
    
    if experiment_id not in experiments:
        return jsonify({'success': False, 'error': 'Experiment not found'}), 404
    
    try:
        exp = experiments[experiment_id]
        filepath = exp['filepath']
        
        # Read feature selection from this request and persist it for training.
        payload = request.get_json(silent=True) or {}
        feature_cols = payload.get('feature_cols') or exp.get('selected_features') or [
            'Annual Income (k$)', 'Spending Score (1-100)'
        ]
        
        # Validate features against dataset
        df = pd.read_csv(filepath)
        valid_features = validate_features(feature_cols, df)
        
        if len(valid_features) < 1:
            return jsonify({
                'success': False,
                'error': 'No valid features selected for clustering'
            }), 400

        exp['selected_features'] = valid_features
        
        # Calculate elbow method
        elbow_result = calculate_elbow_method(
            filepath, valid_features, 
            k_range=range(1, min(10, len(df)) + 1)
        )
        
        # Find optimal K (as decision support)
        optimal_k = find_optimal_k(elbow_result['inertias'], elbow_result['k_values'])
        
        return jsonify({
            'success': True,
            'elbow_data': {
                'k_values': elbow_result['k_values'],
                'inertias': elbow_result['inertias'],
                'optimal_k': optimal_k,
                'chart_data': get_elbow_chart_data(
                    elbow_result['k_values'], 
                    elbow_result['inertias']
                )
            },
            'optimal_k': optimal_k,
            'selected_features': valid_features,
            'n_samples': elbow_result['n_samples'],
            'n_features': elbow_result['n_features']
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Elbow method error: {str(e)}'
        }), 500


@app.route('/api/cluster', methods=['POST'])
def run_clustering():
    """
    Execute K-Means training.
    
    Full workflow: load data → validate features → StandardScaler → K-Means → 
    evaluation → cluster analysis.
    """
    if 'experiment_id' not in request.args:
        return jsonify({'success': False, 'error': 'Missing experiment_id parameter'}), 400
    
    experiment_id = request.args.get('experiment_id')
    
    if experiment_id not in experiments:
        return jsonify({'success': False, 'error': 'Experiment not found'}), 404
    
    try:
        exp = experiments[experiment_id]
        filepath = exp['filepath']
        
        # Get configuration
        payload = request.get_json(silent=True) or {}
        n_clusters = int(payload.get('n_clusters', exp.get('k_value', Config.DEFAULT_N_CLUSTERS)))
        random_state = int(payload.get('random_state', exp.get('random_state', Config.DEFAULT_RANDOM_STATE)))
        n_init = int(payload.get('n_init', exp.get('n_init', Config.DEFAULT_N_INIT)))
        init = payload.get('init', Config.INIT)
        
        # Get selected features
        feature_cols = payload.get('feature_cols') or exp.get('selected_features') or [
            'Annual Income (k$)', 'Spending Score (1-100)'
        ]
        
        # Validate features against dataset
        df = pd.read_csv(filepath)
        valid_features = validate_features(feature_cols, df)
        
        if len(valid_features) < 1:
            return jsonify({
                'success': False,
                'error': 'No valid features selected for clustering'
            }), 400

        if len(valid_features) < 2:
            return jsonify({'success': False, 'error': 'Select at least two numerical features to plot clusters.'}), 400
        
        # Validate K value
        if n_clusters < 2:
            return jsonify({
                'success': False,
                'error': 'Number of clusters must be at least 2'
            }), 400
        
        if n_clusters > df.shape[0]:
            return jsonify({
                'success': False,
                'error': f'Number of clusters ({n_clusters}) is too large for {df.shape[0]} samples. '
                         f'Maximum allowed: {df.shape[0]}'
            }), 400
        
        # Preprocess data: StandardScaler
        X_scaled, scaler = preprocess_data(df, valid_features, fit=True)
        
        # Train K-Means
        kmeans, clusters = train_kmeans(
            X_scaled, n_clusters,
            random_state=random_state,
            n_init=n_init,
            init=init
        )
        
        # Calculate metrics
        metrics = calculate_metrics(X_scaled, clusters, kmeans)
        
        # Add cluster labels to dataframe
        df_copy = df.copy()
        df_copy['Cluster'] = clusters
        
        # Generate cluster analysis
        analysis_result = get_cluster_analysis(df_copy, 'Cluster', valid_features)
        cluster_stats = analysis_result['cluster_stats']
        cluster_stats['segment_description'] = analysis_result['descriptions']
        cluster_analysis = {'cluster_stats': cluster_stats, 'descriptions': analysis_result['descriptions']}
        
        # Build and store one JSON-safe result object used by both API responses.
        exp['n_clusters'] = n_clusters
        exp['selected_features'] = valid_features
        exp['metrics'] = metrics
        exp['cluster_analysis'] = cluster_analysis
        exp['df_with_clusters'] = df_copy

        feature_x, feature_y = valid_features[:2]
        centroids = scaler.inverse_transform(kmeans.cluster_centers_)
        assignment_records = json.loads(df_copy.to_json(orient='records'))
        result_payload = {
            'n_clusters': int(n_clusters),
            'n_samples': int(df.shape[0]),
            'selected_features': valid_features,
            'metrics': format_metrics_for_display(metrics, n_clusters, df.shape[0], len(valid_features)),
            'cluster_analysis': {
                'cluster_ids': cluster_stats['cluster_id'].tolist(),
                'customer_counts': cluster_stats['customer_count'].tolist(),
                'avg_incomes': cluster_stats.get(
                    f'avg_{valid_features[0].lower().replace(" ", "_")}', pd.Series(dtype=float)
                ).tolist(),
                'avg_spending': cluster_stats.get(
                    f'avg_{valid_features[1].lower().replace(" ", "_")}', pd.Series(dtype=float)
                ).tolist(),
                'segment_descriptions': cluster_stats['segment_description'].tolist(),
                'cluster_stats': json.loads(cluster_stats.to_json(orient='records'))
            },
            'visualization': {
                'x_feature': feature_x,
                'y_feature': feature_y,
                'points': [{'x': float(row[feature_x]), 'y': float(row[feature_y]), 'cluster': int(row['Cluster'])}
                           for _, row in df_copy.iterrows()],
                'centroids': [{'x': float(point[valid_features.index(feature_x)]),
                               'y': float(point[valid_features.index(feature_y)]), 'cluster': index}
                              for index, point in enumerate(centroids)]
            },
            'assignments': assignment_records
        }
        exp['results'] = result_payload
        
        # Save predictions CSV
        predictions_path = save_predictions(df_copy, experiment_id)
        exp['predictions_path'] = predictions_path
        
        # Save metrics JSON
        metrics_path = save_metrics(metrics, experiment_id)
        exp['metrics_path'] = metrics_path
        exp['results_path'] = save_results(result_payload, experiment_id)
        
        # Save cluster analysis CSV
        analysis_path = save_cluster_analysis(cluster_analysis['cluster_stats'], experiment_id)
        exp['analysis_path'] = analysis_path
        
        return jsonify({'success': True, 'results': result_payload})
        
    except ValueError as ve:
        return jsonify({
            'success': False,
            'error': f'Validation error: {str(ve)}'
        }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Clustering error: {str(e)}'
        }), 500


def save_predictions(df_with_clusters, experiment_id):
    """Save clustered customer CSV."""
    output_dir = app.config['OUTPUT_FOLDER']
    os.makedirs(output_dir, exist_ok=True)
    
    # Preserve original dataset columns and append cluster label
    predictions_path = os.path.join(output_dir, 
                                    f"clustered_customers_{experiment_id}.csv")
    
    # Save with cluster column - preserve all original columns
    df_with_clusters.to_csv(predictions_path, index=False)
    
    return predictions_path


def save_metrics(metrics, experiment_id):
    """Save model metrics JSON."""
    output_dir = app.config['OUTPUT_FOLDER']
    os.makedirs(output_dir, exist_ok=True)
    
    metrics_path = os.path.join(output_dir,
                                f"model_metrics_{experiment_id}.json")
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    return metrics_path


def save_results(results, experiment_id):
    """Save the complete, actual clustering response as a JSON report."""
    output_dir = app.config['OUTPUT_FOLDER']
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, f"clustering_results_{experiment_id}.json")
    with open(results_path, 'w', encoding='utf-8') as results_file:
        json.dump(results, results_file, indent=2, allow_nan=False)
    return results_path


def save_cluster_analysis(cluster_stats, experiment_id):
    """Save cluster summary CSV."""
    output_dir = app.config['OUTPUT_FOLDER']
    os.makedirs(output_dir, exist_ok=True)
    
    analysis_path = os.path.join(output_dir,
                                 f"cluster_analysis_{experiment_id}.csv")
    
    cluster_stats.to_csv(analysis_path, index=False)
    
    return analysis_path


@app.route('/api/results/<experiment_id>')
def get_results(experiment_id):
    """Get clustering results for experiment."""
    if experiment_id not in experiments:
        return jsonify({'success': False, 'error': 'Experiment not found'}), 404
    
    exp = experiments[experiment_id]
    
    if 'results' not in exp:
        return jsonify({'success': False, 'error': 'No results available'}), 404
    
    return jsonify({
        'success': True,
        'results': exp['results']
    })


@app.route('/api/download/<filename>')
def download_file(filename):
    """
    Download generated files.
    
    Security:
    - Prevent path traversal
    - Only serve files from outputs folder
    """
    output_dir = app.config['OUTPUT_FOLDER']
    
    # Sanitize filename - only allow specific patterns
    import re
    # Allow files that match our generated patterns
    allowed_patterns = [
        r'clustered_customers_.+\.csv$',
        r'model_metrics_.+\.json$',
        r'clustering_results_.+\.json$',
        r'cluster_analysis_.+\.csv$'
    ]
    
    for pattern in allowed_patterns:
        if re.match(pattern, filename):
            try:
                return send_from_directory(output_dir, filename, as_attachment=True)
            except FileNotFoundError:
                return jsonify({
                    'success': False,
                    'error': 'File not found'
                }), 404
    
    return jsonify({
        'success': False,
        'error': 'Download not allowed for this filename'
    }), 403


@app.route('/api/reset', methods=['POST'])
def reset_experiment():
    """Reset experiment state for new analysis."""
    experiment_id = request.json.get('experiment_id')
    output_dir = app.config['OUTPUT_FOLDER']
    
    if experiment_id and experiment_id in experiments:
        # Clean up output files
        exp = experiments[experiment_id]
        for f in glob.glob(os.path.join(output_dir, f"*{experiment_id}*")):
            try:
                os.remove(f)
            except:
                pass
        
        # Remove experiment
        del experiments[experiment_id]
        
        return jsonify({
            'success': True,
            'message': 'Experiment reset successfully'
        })
    
    # Reset all experiments
    for f in glob.glob(os.path.join(output_dir, "*.csv")) + glob.glob(os.path.join(output_dir, "*.json")):
        try:
            os.remove(f)
        except:
            pass
    
    experiments.clear()
    
    return jsonify({
        'success': True,
        'message': 'All experiments reset successfully'
    })


if __name__ == '__main__':
    # Create necessary directories
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('public/static/css', exist_ok=True)
    os.makedirs('public/static/js', exist_ok=True)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
