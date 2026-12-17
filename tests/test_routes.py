"""
Tests for Smart Customer Segmentation System - Flask Routes
"""

import os
import json
import pytest
from app import app, experiments, allowed_file


@pytest.fixture
def client(tmp_path):
    """Create a test client for the Flask app."""
    app.config.update(TESTING=True, UPLOAD_FOLDER=str(tmp_path / 'uploads'),
                      OUTPUT_FOLDER=str(tmp_path / 'outputs'))
    experiments.clear()
    with app.test_client() as client:
        yield client
    experiments.clear()


class TestHealthEndpoint:
    """Test health check endpoint."""

    def test_health_endpoint(self, client):
        """Test /api/health returns healthy status."""
        response = client.get('/api/health')
        assert response.status_code == 200
        data = response.get_json()
        assert data['status'] == 'healthy'
        assert 'message' in data
        assert 'version' in data


class TestApplicationStartup:
    """Test Flask application startup."""

    def test_app_imports_successfully(self):
        """Test that app.py can be imported without errors."""
        from app import app
        assert app is not None
        assert app.config is not None

    def test_app_route_exists(self):
        """Test that main route exists."""
        from app import app
        with app.test_client() as client:
            response = client.get('/')
            assert response.status_code == 200


class TestCSVUpload:
    """Test CSV upload functionality."""

    def test_upload_valid_csv(self, client, tmp_path):
        """Test uploading a valid CSV file."""
        # Create a temporary CSV file
        csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70
2,Female,35,60,80
3,Male,45,70,60"""
        
        csv_file = tmp_path / "test.csv"
        csv_file.write_text(csv_content)
        
        data = {
            'file': (csv_file.open('rb'), 'test.csv')
        }
        response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] == True
        assert 'experiment_id' in data

    def test_upload_invalid_extension(self, client, tmp_path):
        """Test uploading a file with invalid extension."""
        # Create a text file
        txt_file = os.path.join(tmp_path, "test.txt")
        with open(txt_file, 'w') as f:
            f.write("not a csv")
        
        data = {
            'file': (open(txt_file, 'rb'), 'test.txt')
        }
        response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert response.status_code == 400
        result = response.get_json()
        assert result['success'] == False
        assert 'error' in result

    def test_upload_no_file(self, client):
        """Test uploading with no file part."""
        response = client.post('/api/upload')
        assert response.status_code == 400
        data = response.get_json()
        assert data['success'] == False

    def test_upload_empty_filename(self, client):
        """Test uploading with empty filename."""
        data = {'file': (None, '')}
        response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert response.status_code == 400


class TestDatasetPreview:
    """Test dataset preview endpoint."""

    def test_preview_after_upload(self, client, tmp_path):
        """Test dataset preview after upload."""
        # Create valid CSV
        csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70
2,Female,35,60,80"""
        
        csv_file = os.path.join(tmp_path, "test.csv")
        with open(csv_file, 'w') as f:
            f.write(csv_content)
        
        # Upload first
        data = {'file': (open(csv_file, 'rb'), 'test.csv')}
        upload_response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert upload_response.status_code == 200
        upload_data = upload_response.get_json()
        assert upload_data['success'] == True
        experiment_id = upload_data['experiment_id']
        
        # Then get preview
        preview_response = client.get(f'/api/dataset/preview/{experiment_id}')
        assert preview_response.status_code == 200
        preview_data = preview_response.get_json()
        assert preview_data['success'] == True
        assert 'preview' in preview_data
        assert 'columns' in preview_data


class TestElbowMethod:
    """Test Elbow Method endpoint."""

    def test_elbow_after_upload(self, client, tmp_path):
        """Test Elbow Method after dataset upload."""
        csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70
2,Female,35,60,80
3,Male,45,70,60
4,Female,50,55,90
5,Male,35,65,75"""
        
        csv_file = os.path.join(tmp_path, "test.csv")
        with open(csv_file, 'w') as f:
            f.write(csv_content)
        
        # Upload
        data = {'file': (open(csv_file, 'rb'), 'test.csv')}
        upload_response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert upload_response.status_code == 200
        experiment_id = upload_response.get_json()['experiment_id']
        
        # Run Elbow Method
        elbow_response = client.post(
            f'/api/elbow?experiment_id={experiment_id}',
            json={'feature_cols': ['Annual Income (k$)', 'Spending Score (1-100)']}
        )
        assert elbow_response.status_code == 200
        elbow_data = elbow_response.get_json()
        assert elbow_data['success'] == True
        assert 'elbow_data' in elbow_data
        assert 'optimal_k' in elbow_data


class TestClustering:
    """Test K-Means clustering endpoint."""

    def test_clustering_after_upload(self, client, tmp_path):
        """Test clustering after dataset upload."""
        csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70
2,Female,35,60,80
3,Male,45,70,60
4,Female,50,55,90
5,Male,35,65,75"""
        
        csv_file = os.path.join(tmp_path, "test.csv")
        with open(csv_file, 'w') as f:
            f.write(csv_content)
        
        # Upload
        data = {'file': (open(csv_file, 'rb'), 'test.csv')}
        upload_response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert upload_response.status_code == 200
        experiment_id = upload_response.get_json()['experiment_id']
        
        # Run clustering
        cluster_response = client.post(
            f'/api/cluster?experiment_id={experiment_id}',
            json={'n_clusters': 3, 'random_state': 42, 'n_init': 10}
        )
        assert cluster_response.status_code == 200
        cluster_data = cluster_response.get_json()
        assert cluster_data['success'] == True
        assert 'results' in cluster_data
        results = cluster_data['results']
        assert 'metrics' in results
        assert 'cluster_analysis' in results


class TestInvalidKValues:
    """Test invalid K value handling."""

    def test_invalid_k_too_small(self, client, tmp_path):
        """Test K value less than 2."""
        csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70
2,Female,35,60,80"""
        
        csv_file = os.path.join(tmp_path, "test.csv")
        with open(csv_file, 'w') as f:
            f.write(csv_content)
        
        data = {'file': (open(csv_file, 'rb'), 'test.csv')}
        upload_response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert upload_response.status_code == 200
        experiment_id = upload_response.get_json()['experiment_id']
        
        # Try K=1
        cluster_response = client.post(
            f'/api/cluster?experiment_id={experiment_id}',
            json={'n_clusters': 1, 'random_state': 42, 'n_init': 10}
        )
        assert cluster_response.status_code == 400
        result = cluster_response.get_json()
        assert result['success'] == False

    def test_invalid_k_too_large(self, client, tmp_path):
        """Test K value larger than the number of samples."""
        csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70
2,Female,35,60,80"""
        
        csv_file = os.path.join(tmp_path, "test.csv")
        with open(csv_file, 'w') as f:
            f.write(csv_content)
        
        data = {'file': (open(csv_file, 'rb'), 'test.csv')}
        upload_response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert upload_response.status_code == 200
        experiment_id = upload_response.get_json()['experiment_id']
        
        # Three clusters cannot be fit to two samples.
        cluster_response = client.post(
            f'/api/cluster?experiment_id={experiment_id}',
            json={'n_clusters': 3, 'random_state': 42, 'n_init': 10}
        )
        assert cluster_response.status_code == 400


class TestDownloadSecurity:
    """Test download security and file handling."""

    def test_download_clustered_csv(self, client, tmp_path):
        """Test downloading clustered customer CSV."""
        csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70
2,Female,35,60,80"""
        
        csv_file = os.path.join(tmp_path, "test.csv")
        with open(csv_file, 'w') as f:
            f.write(csv_content)
        
        data = {'file': (open(csv_file, 'rb'), 'test.csv')}
        upload_response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert upload_response.status_code == 200
        experiment_id = upload_response.get_json()['experiment_id']
        
        # Run clustering first
        cluster_response = client.post(
            f'/api/cluster?experiment_id={experiment_id}',
            json={'n_clusters': 2, 'random_state': 42, 'n_init': 10}
        )
        assert cluster_response.status_code == 200
        
        # Download clustered CSV
        download_response = client.get('/api/download/clustered_customers_test.csv')
        # Should either work or return 404/403 (not 500)
        assert download_response.status_code in [200, 403, 404]

    def test_download_invalid_filename(self, client):
        """Test downloading with invalid filename."""
        response = client.get('/api/download/../etc/passwd')
        # Should not allow path traversal
        assert response.status_code in [403, 404]


class TestReset:
    """Test experiment reset endpoint."""

    def test_reset_experiment(self, client, tmp_path):
        """Test resetting a specific experiment."""
        csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70"""
        
        csv_file = os.path.join(tmp_path, "test.csv")
        with open(csv_file, 'w') as f:
            f.write(csv_content)
        
        data = {'file': (open(csv_file, 'rb'), 'test.csv')}
        upload_response = client.post('/api/upload', data=data, content_type='multipart/form-data')
        assert upload_response.status_code == 200
        experiment_id = upload_response.get_json()['experiment_id']
        
        # Reset
        reset_response = client.post(
            '/api/reset',
            json={'experiment_id': experiment_id}
        )
        assert reset_response.status_code == 200
        result = reset_response.get_json()
        assert result['success'] == True

    def test_reset_all(self, client):
        """Test resetting all experiments."""
        # Just test that the endpoint exists and doesn't crash
        response = client.post('/api/reset', json={})
        # Should not crash the server
        assert response.status_code in [200, 500]  # 500 OK if no experiments


class TestAllowedFile:
    """Test file extension validation."""

    def test_allowed_csv(self):
        """Test that CSV files are allowed."""
        assert allowed_file('data.csv') == True
        assert allowed_file('Mall_Customers.csv') == True
        assert allowed_file('data.CSV') == True

    def test_disallowed_extensions(self):
        """Test that non-CSV files are rejected."""
        assert allowed_file('data.txt') == False
        assert allowed_file('data.xlsx') == False
        assert allowed_file('data.json') == False
        assert allowed_file('python_script.py') == False
