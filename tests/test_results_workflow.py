"""Regression coverage for the upload-to-results API workflow."""

import io
from pathlib import Path

import pytest

from app import app, experiments


@pytest.fixture
def client(tmp_path):
    app.config.update(TESTING=True, UPLOAD_FOLDER=str(tmp_path / 'uploads'),
                      OUTPUT_FOLDER=str(tmp_path / 'outputs'))
    experiments.clear()
    with app.test_client() as test_client:
        yield test_client
    experiments.clear()


def upload_mall(client):
    dataset = Path(__file__).resolve().parents[1] / 'uploads' / 'Mall_Customers.csv'
    response = client.post('/api/upload', data={
        'file': (io.BytesIO(dataset.read_bytes()), 'Mall_Customers.csv')
    }, content_type='multipart/form-data')
    assert response.status_code == 200
    return response.get_json()['experiment_id']


def test_upload_elbow_training_results_and_downloads(client):
    experiment_id = upload_mall(client)
    preview = client.get(f'/api/dataset/preview/{experiment_id}')
    assert preview.status_code == 200
    assert preview.get_json()['dataset_info']['dimensions'] == {'rows': 200, 'columns': 5}

    features = ['Annual Income (k$)', 'Spending Score (1-100)']
    elbow = client.post(f'/api/elbow?experiment_id={experiment_id}', json={'feature_cols': features})
    assert elbow.status_code == 200
    assert len(elbow.get_json()['elbow_data']['inertias']) == 10

    trained = client.post(f'/api/cluster?experiment_id={experiment_id}', json={
        'n_clusters': 5, 'random_state': 42, 'n_init': 10, 'init': 'k-means++'
    })
    assert trained.status_code == 200, trained.get_json()
    result = trained.get_json()['results']
    assert result['n_samples'] == 200
    assert result['selected_features'] == features
    assert float(result['metrics']['inertia']) > 0
    assert -1 <= float(result['metrics']['silhouette_score']) <= 1
    assert len(result['visualization']['points']) == 200
    assert len(result['visualization']['centroids']) == 5
    assert sum(result['cluster_analysis']['customer_counts']) == 200
    assert len(result['assignments']) == 200

    restored = client.get(f'/api/results/{experiment_id}')
    assert restored.status_code == 200
    assert restored.get_json()['results'] == result

    for filename in (f'clustered_customers_{experiment_id}.csv',
                     f'clustering_results_{experiment_id}.json'):
        download = client.get(f'/api/download/{filename}')
        assert download.status_code == 200
        assert download.data


def test_results_and_elbow_reject_unknown_experiment(client):
    unknown = 'unknown-experiment'
    assert client.get(f'/api/results/{unknown}').status_code == 404
    assert client.post(f'/api/elbow?experiment_id={unknown}', json={}).status_code == 404


def test_results_view_has_render_targets_for_metrics_chart_and_assignments(client):
    page = client.get('/')
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    for target in ('run-elbow', 'run-clustering', 'results-section', 'metric-silhouette',
                   'cluster-chart', 'assignments-head', 'assignments-body', 'results-overview'):
        assert f'id="{target}"' in html
    script = (Path(__file__).resolve().parents[1] / 'public' / 'static' / 'js' / 'main.js').read_text()
    assert 'function renderResults(results)' in script
    assert 'function renderAssignments(rows)' in script


def test_local_static_assets_are_served_with_real_content(client):
    css = client.get('/static/css/style.css')
    javascript = client.get('/static/js/main.js')
    assert css.status_code == 200
    assert css.mimetype == 'text/css'
    assert b':root' in css.data and b'--navy-950' in css.data
    assert javascript.status_code == 200
    assert javascript.mimetype in {'text/javascript', 'application/javascript'}
    assert b'function renderResults(results)' in javascript.data
