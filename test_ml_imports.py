import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
print('Core ML imports successful')
print(f'numpy: {np.__version__}')
print(f'sklearn: {sklearn.__version__ if "sklearn" in dir() else "imported"}')