# Architecture & Design Document — Smart Customer Segmentation System

## 1. System Architecture

The Smart Customer Segmentation System is structured as a modular Flask application separating routing, configuration, machine learning logic, frontend templates, and static assets.

```
Smart-Customer-Segmentation/
│
├── app.py                 # Flask app & API routes
├── config.py              # Configuration constants
├── requirements.txt       # Production dependencies
├── vercel.json            # Vercel serverless configuration
├── .vercelignore          # Deployment exclusion rules
│
├── ml/                    # Machine Learning modules
│   ├── preprocessing.py   # Dataset loading & StandardScaler
│   ├── kmeans_model.py    # K-Means training & metrics
│   ├── elbow_method.py    # Elbow Method inertia calculations
│   ├── evaluation.py      # Silhouette score validation
│   └── clustering_analysis.py # Segment summary & descriptions
│
├── templates/             # HTML templates (Bootstrap + custom CSS)
├── public/static/         # CSS and JavaScript served by Vercel's CDN
└── tests/                 # Automated test suite
```

## 2. Request Lifecycle & Data Flow

1. **Dataset Upload**: User uploads CSV → Flask validates extension and structure → stores securely in temporary workspace.
2. **Feature Selection**: User selects numerical features → backend filters out identifiers (`CustomerID`) and validates numeric types.
3. **Elbow Method**: Backend computes K-Means inertia for $K \in [1, 10]$ → returns JSON for Chart.js rendering.
4. **K-Means Training**: Backend standardizes features using `StandardScaler` → trains `KMeans` model (`random_state=42`, `n_init=10`, `init='k-means++'`) → calculates Inertia and Silhouette Score.
5. **Results & Export**: Backend generates cluster statistics, customer segment descriptions, and provides CSV/JSON downloads.

## 3. Serverless Storage Strategy

On Vercel, public assets are served directly from `public/`; the Flask function does not handle those asset requests. Runtime uploads and outputs use `/tmp`, which is ephemeral. Experiment metadata remains in process memory, so experiments are not durable across cold starts or separate function instances.

## 4. Security Considerations

- **Path Traversal Protection**: Filename validation regex prevents unauthorized file downloads.
- **File Size Limits**: Enforced 16MB upload limit.
- **Input Sanitization**: Strict validation of CSV structure and numerical columns.
- **Secrets Management**: No hardcoded credentials or API keys.
