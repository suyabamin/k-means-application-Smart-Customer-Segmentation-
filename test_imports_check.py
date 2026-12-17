import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

from app import app, experiments, allowed_file
print(f"experiments: {experiments}")
print(f"type: {type(experiments)}")
print(f"allowed_file: {allowed_file}")
print("All imports successful")