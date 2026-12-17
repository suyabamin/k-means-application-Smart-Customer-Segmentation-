"""
Configuration module for Smart Customer Segmentation System.
"""

import os
import tempfile

_VERCEL_DATA_DIR = os.path.join(tempfile.gettempdir(), 'smart-customer-segmentation')
_UPLOAD_FOLDER = os.path.join(_VERCEL_DATA_DIR, 'uploads') if os.getenv('VERCEL') else 'uploads'
_OUTPUT_FOLDER = os.path.join(_VERCEL_DATA_DIR, 'outputs') if os.getenv('VERCEL') else 'outputs'

# Flask configuration
class Config:
    SECRET_KEY = 'smart_customer_segmentation_secret'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    
    # K-Means default parameters
    DEFAULT_N_CLUSTERS = 5
    DEFAULT_RANDOM_STATE = 42
    DEFAULT_N_INIT = 10
    INIT = 'k-means++'
    
    # Upload configuration
    ALLOWED_EXTENSIONS = {'csv'}
    # Vercel's deployment filesystem is read-only; runtime files belong in /tmp.
    UPLOAD_FOLDER = _UPLOAD_FOLDER
    OUTPUT_FOLDER = _OUTPUT_FOLDER
    
    # Session configuration
    SESSION_TIMEOUT = 3600  # 1 hour

# Elbow method configuration
ELBOW_K_RANGE = range(1, 11)  # Test K values from 1 to 10

# Validation configuration
MIN_CLUSTERS = 2
MAX_CLUSTERS_CHECK = 10  # Maximum K to validate against samples
MIN_SAMPLES_FOR_SILHOUETTE = 2
