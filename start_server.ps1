# Flask Server Startup Script
Set-Location "d:\ml project application\K-means application"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PYTHONWARNINGS = "ignore"

# Start the Flask application
$process = & .\.venv\Scripts\python.exe .\app.py
Write-Host "Flask server started with PID: $($process.Id)"
Write-Host "Visit http://localhost:5000 in your browser"