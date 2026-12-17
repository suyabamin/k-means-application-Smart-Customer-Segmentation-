#!/usr/bin/env python3
import os
import sys
import subprocess

# Set environment variables for OpenBLAS
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['PYTHONWARNINGS'] = 'ignore'

# Add the application directory to path
app_dir = r'd:\ml project application\K-means application'
sys.path.insert(0, app_dir)

# Change to the application directory
os.chdir(app_dir)

# Start Flask
if __name__ == '__main__':
    subprocess.run([
        sys.executable, 'app.py'
    ], check=True)