import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from app import app

app.config['TESTING'] = True
client = app.test_client()

# Test valid CSV upload
csv_content = """CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
1,Male,30,50,70
2,Female,35,60,80
3,Male,45,70,60"""

import tempfile, os
tmp_dir = tempfile.mkdtemp()
csv_path = os.path.join(tmp_dir, "test.csv")
with open(csv_path, 'w') as f:
    f.write(csv_content)

with open(csv_path, 'rb') as f:
    data = {'file': (f, 'test.csv')}
    response = client.post('/api/upload', data=data, content_type='multipart/form-data')
    print(f"Upload status: {response.status_code}")
    print(f"Upload body: {response.get_json()}")

# Clean up
os.unlink(csv_path)
os.rmdir(tmp_dir)