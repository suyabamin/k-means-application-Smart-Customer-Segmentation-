/*
  Smart Customer Segmentation System - Main JavaScript
  Handles all frontend interactions for the web application
*/

document.addEventListener('DOMContentLoaded', function() {
  // Initialize state variables
  let currentExperimentId = null;
  let currentDataset = null;
  let experiments = {};
  let chartInstance = null;
  let clusterChart = null;
  let currentExperimentFeatures = [];
  
  // Element references
  const elements = {
    csvUpload: document.getElementById('csv-upload'),
    uploadLabel: document.querySelector('.upload-label'),
    uploadStatus: document.getElementById('upload-status'),
    dataPreviewTable: document.getElementById('data-preview-table'),
    rowCount: document.getElementById('row-count'),
    colCount: document.getElementById('col-count'),
    numericalColumns: document.getElementById('numerical-columns'),
    categoricalColumns: document.getElementById('categorical-columns'),
    uploadSection: document.getElementById('upload-section'),
    previewSection: document.getElementById('preview-section'),
    configSection: document.getElementById('config-section'),
    elbowSection: document.getElementById('elbow-section'),
    resultsSection: document.getElementById('results-section'),
    segmentsSection: document.getElementById('segments-section'),
    evaluationSection: document.getElementById('evaluation-section'),
    downloadSection: document.getElementById('download-section'),
    suggestedK: document.getElementById('suggested-k'),
    elbowInterpretation: document.getElementById('elbow-interpretation'),
    metricK: document.getElementById('metric-k'),
    metricSilhouette: document.getElementById('metric-silhouette'),
    metricInertia: document.getElementById('metric-inertia'),
    metricIterations: document.getElementById('metric-iterations'),
    segmentsGrid: document.getElementById('segments-grid'),
    evaluationMetrics: document.getElementById('evaluation-metrics'),
    fileInput: document.getElementById('csv-upload')
  };
  
  // Show/hide sections
  function showSection(sectionId) {
    // Hide all sections
    const sections = [
      'dashboard-section', 'upload-section', 'preview-section', 
      'config-section', 'elbow-section', 'results-section',
      'segments-section', 'evaluation-section', 'download-section'
    ];
    
    let visible = [sectionId];
    if (sectionId === 'preview-section') visible = ['preview-section', 'config-section'];
    if (sectionId === 'elbow-section') visible = ['elbow-section', 'config-section'];
    if (sectionId === 'results-section') visible = ['results-section', 'segments-section', 'evaluation-section', 'download-section'];
    sections.forEach(section => { document.getElementById(section).style.display = visible.includes(section) ? 'block' : 'none'; });
  }
  
  // Update active nav link
  function updateNavLink(activeId) {
    const links = ['dashboard-link', 'upload-link', 'results-link'];
    links.forEach(id => {
      document.getElementById(id).classList.toggle('active', id === activeId);
    });
  }
    // Navigation event listeners
  document.getElementById('dashboard-link').addEventListener('click', function(e) {
    e.preventDefault();
    showSection('dashboard-section');
    updateNavLink('dashboard-link');
  });
  
  document.getElementById('upload-link').addEventListener('click', function(e) {
    e.preventDefault();
    showSection('upload-section');
    updateNavLink('upload-link');
  });
  
  document.getElementById('results-link').addEventListener('click', function(e) {
    e.preventDefault();
    if (currentDataset) {
      showSection('results-section');
      updateNavLink('results-link');
    } else if (currentExperimentId) {
      loadSavedResults();
    } else {
      showUploadStatus('Train a clustering model to view results.', 'error');
    }
  });
  

  // Upload dataset
  elements.csvUpload.addEventListener('change', function(e) {
    const file = e.target.files[0];
    
    if (!file) return;
    
    // Validate file type
    if (!file.name.match(/\.csv$/i)) {
      showUploadStatus('Please select a CSV file.', 'error');
      return;
    }
    
    // Validate file size (16MB limit)
    const maxSize = 16 * 1024 * 1024;
    if (file.size > maxSize) {
      showUploadStatus(`File too large. Maximum size: 16MB. Your file: ${formatBytes(file.size)}`, 'error');
      return;
    }
    
    showUploadStatus('Uploading...', 'loading');
    
    // Create FormData and upload
    const formData = new FormData();
    formData.append('file', file);
    
    fetch('/api/upload', {
      method: 'POST',
      body: formData
    })
    .then(response => response.json())
    .then(data => {
      if (data.success) {
        currentExperimentId = data.experiment_id;
        localStorage.setItem('segmentationExperimentId', currentExperimentId);
        experiments[currentExperimentId] = data;
        
        // Show dataset preview
        showSection('preview-section');
        updateNavLink('upload-link');
        
        renderDatasetPreview(data.dataset_info);
        showUploadStatus('Upload successful!', 'success');
      } else {
        showUploadStatus(`Error: ${data.error || 'Unknown error'}`, 'error');
      }
    })
    .catch(error => {
      showUploadStatus(`Error: ${error.message}`, 'error');
      console.error('Upload error:', error);
    });
  });
  
  // Render dataset preview
  function renderDatasetPreview(datasetInfo) {
    // Update info display
    elements.rowCount.textContent = datasetInfo.dimensions.rows;
    elements.colCount.textContent = datasetInfo.dimensions.columns;
    
    // Get dataset
    fetch(`/api/dataset/preview/${currentExperimentId}`)
    .then(response => response.json())
    .then(data => {
      if (data.success) {
        // Render data table
        renderDataTable(data.preview);
        
        // Render numerical columns
        renderChips(data.numerical_columns, elements.numericalColumns);
        ['Annual Income (k$)', 'Spending Score (1-100)'].forEach(name => {
          Array.from(elements.numericalColumns.children).find(chip => chip.textContent === name)?.classList.add('selected');
        });
        
        // Render categorical columns
        renderChips(data.categorical_columns, elements.categoricalColumns);
      }
    })
    .catch(error => console.error('Preview error:', error));
  }
  
  // Render data table
  function renderDataTable(rows) {
    const tableBody = elements.dataPreviewTable;
    tableBody.innerHTML = '';
    
    rows.forEach(row => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td>${row.CustomerID || ''}</td>
        <td>${row.Gender || ''}</td>
        <td>${row.Age || ''}</td>
        <td>${row['Annual Income (k$)'] || ''}</td>
        <td>${row['Spending Score (1-100)'] || ''}</td>
      `;
      tableBody.appendChild(tr);
    });
  }
  
  // Render chips
  function renderChips(columns, container) {
    container.innerHTML = '';
    
    columns.forEach(col => {
      const chip = document.createElement('div');
      chip.className = 'chip';
      chip.textContent = col;
      container.appendChild(chip);
    });
  }
  
  // Show upload status
  function showUploadStatus(message, type) {
    elements.uploadStatus.innerHTML = '';
    
    const statusDiv = document.createElement('div');
    statusDiv.className = `upload-status ${type}`;
    statusDiv.textContent = message;
    elements.uploadStatus.appendChild(statusDiv);
    
    // Auto-hide success/error after 3 seconds
    if (type === 'success' || type === 'error') {
      setTimeout(() => {
        statusDiv.style.display = 'none';
      }, 3000);
    }
  }
  
  // Feature selection - update when chips are clicked
  function initFeatureSelection() {
    document.querySelectorAll('.chip-list').forEach(container => {
      container.addEventListener('click', function(event) {
        const chip = event.target.closest('.chip');
        if (chip && container.id === 'numerical-columns') chip.classList.toggle('selected');
      });
    });
  }
  
  // Run Elbow Method
  document.getElementById('run-elbow').addEventListener('click', function() {
    if (!currentExperimentId) {
      showUploadStatus('No experiment found. Please upload a dataset first.', 'error');
      return;
    }
    
    // Get selected features from chips
    const selectedFeatures = Array.from(document.querySelectorAll('#numerical-columns .chip.selected'))
      .map(chip => chip.textContent);
    
    // If no features selected, use defaults
    const features = selectedFeatures.length > 0 ? selectedFeatures : 
      ['Annual Income (k$)', 'Spending Score (1-100)'];
    
    fetch(`/api/elbow?experiment_id=${currentExperimentId}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({ feature_cols: features })
    })
    .then(response => response.json())
    .then(data => {
      if (data.success) {
        renderElbowChart(data.elbow_data);
        currentExperimentFeatures = data.selected_features;
        elements.suggestedK.textContent = data.elbow_data.optimal_k;
        showSection('elbow-section');
        updateNavLink('upload-link');
      } else {
        showUploadStatus(`Error: ${data.error}`, 'error');
      }
    })
    .catch(error => {
      showUploadStatus(`Error: ${error.message}`, 'error');
      console.error('Elbow method error:', error);
    });
  });
  
  // Render Elbow chart
  function renderElbowChart(elbowData) {
    const ctx = document.getElementById('elbow-chart').getContext('2d');
    
    // Destroy existing chart if present
    if (chartInstance) {
      chartInstance.destroy();
    }
    
    chartInstance = new Chart(ctx, {
      type: 'line',
      data: {
        labels: elbowData.chart_data.labels,
        datasets: [{
          label: 'Inertia',
          data: elbowData.chart_data.data,
          fill: false,
          borderColor: 'var(--primary-color)',
          tension: 0.1
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            title: {
              display: true,
              text: 'Inertia'
            }
          },
          x: {
            title: {
              display: true,
              text: 'Number of Clusters (K)'
            }
          }
        },
        plugins: {
          tooltip: {
            enabled: true
          }
        }
      }
    });
  }
  
  // Run K-Means clustering
  document.getElementById('run-clustering').addEventListener('click', function() {
    if (!currentExperimentId) {
      showUploadStatus('No experiment found. Please upload a dataset first.', 'error');
      return;
    }
    
    // Get configuration
    const nClusters = parseInt(document.getElementById('n-clusters').value) || 5;
    const randomState = parseInt(document.getElementById('random-state').value) || 42;
    const nInit = parseInt(document.getElementById('n-init').value) || 10;
    const initMethod = document.getElementById('init-method').value || 'k-means++';
    const button = this;
    button.disabled = true;
    button.textContent = 'Training…';
    document.getElementById('training-status').textContent = 'Scaling features and fitting K-Means…';
    
    fetch(`/api/cluster?experiment_id=${currentExperimentId}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        n_clusters: nClusters,
        random_state: randomState,
        n_init: nInit,
        init: initMethod,
        feature_cols: Array.from(document.querySelectorAll('#numerical-columns .chip.selected')).map(chip => chip.textContent)
      })
    })
    .then(response => response.json().then(data => {
      if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
      return data;
    }))
    .then(data => {
      if (data.success) {
        // Store results
        currentDataset = data.results;
        renderResults(data.results);
        document.getElementById('training-status').textContent = 'Clustering complete.';
      } else {
        showUploadStatus(`Error: ${data.error}`, 'error');
      }
    })
    .catch(error => {
      document.getElementById('training-status').textContent = error.message;
      showUploadStatus(`Error: ${error.message}`, 'error');
      console.error('Clustering error:', error);
    })
    .finally(() => { button.disabled = false; button.textContent = 'Train K-Means'; });
  });

  function renderResults(results) {
    currentDataset = results;
    displayMetrics(results.metrics);
    displayClusters(results.cluster_analysis);
    displayEvaluationMetrics(results.metrics);
    document.getElementById('results-overview').textContent =
      `${results.n_samples} customers · ${results.n_clusters} clusters · Features: ${results.selected_features.join(', ')}`;
    renderClusterChart(results.visualization);
    renderAssignments(results.assignments || []);
    showSection('results-section');
    updateNavLink('results-link');
  }

  function renderClusterChart(viz) {
    const colors = ['#2563eb', '#dc2626', '#16a34a', '#9333ea', '#ea580c', '#0891b2', '#ca8a04'];
    const groups = [...new Set(viz.points.map(point => point.cluster))];
    const datasets = groups.map(cluster => ({
      label: `Cluster ${cluster}`,
      data: viz.points.filter(point => point.cluster === cluster).map(point => ({x: point.x, y: point.y})),
      backgroundColor: colors[cluster % colors.length], pointRadius: 4
    }));
    datasets.push({label: 'Centroids', data: viz.centroids.map(point => ({x: point.x, y: point.y})),
      type: 'scatter', backgroundColor: '#111827', pointStyle: 'crossRot', pointRadius: 10, pointBorderWidth: 3});
    if (clusterChart) clusterChart.destroy();
    clusterChart = new Chart(document.getElementById('cluster-chart').getContext('2d'), {
      type: 'scatter', data: {datasets}, options: {responsive: true, maintainAspectRatio: false,
        scales: {x: {title: {display: true, text: viz.x_feature}}, y: {title: {display: true, text: viz.y_feature}}}}
    });
  }

  function renderAssignments(rows) {
    const head = document.getElementById('assignments-head');
    const body = document.getElementById('assignments-body');
    head.innerHTML = '';
    body.innerHTML = '';
    document.getElementById('assignments-summary').textContent = `Customer cluster assignments (${rows.length})`;
    if (!rows.length) return;
    const columns = Object.keys(rows[0]);
    const heading = document.createElement('tr');
    columns.forEach(column => {
      const cell = document.createElement('th');
      cell.textContent = column;
      heading.appendChild(cell);
    });
    head.appendChild(heading);
    rows.forEach(row => {
      const tr = document.createElement('tr');
      columns.forEach(column => {
        const cell = document.createElement('td');
        cell.textContent = row[column] == null ? '' : row[column];
        tr.appendChild(cell);
      });
      body.appendChild(tr);
    });
  }

  function loadSavedResults() {
    fetch(`/api/results/${currentExperimentId}`).then(response => response.json().then(data => {
      if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
      return data;
    })).then(data => renderResults(data.results)).catch(error => {
      fetch(`/api/dataset/preview/${currentExperimentId}`).then(response => response.json().then(data => {
        if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
        return data;
      })).then(data => {
        showSection('preview-section');
        updateNavLink('upload-link');
        renderDatasetPreview(data.dataset_info);
        showUploadStatus('Experiment restored. Run clustering to generate results.', 'success');
      }).catch(() => {
        localStorage.removeItem('segmentationExperimentId');
        currentExperimentId = null;
        showUploadStatus(`Could not restore the previous experiment: ${error.message}`, 'error');
        console.error('Results restore error:', error);
      });
    });
  }
  
  // Display metrics
  function displayMetrics(metrics) {
    elements.metricK.textContent = metrics.n_clusters;
    elements.metricSilhouette.textContent = metrics.silhouette_score || 'N/A';
    elements.metricInertia.textContent = metrics.inertia || 'N/A';
    elements.metricIterations.textContent = metrics.iterations || 'N/A';
  }
  
  // Display clusters
  function displayClusters(clusterAnalysis) {
    const segmentsGrid = elements.segmentsGrid;
    segmentsGrid.innerHTML = '';
    
    const clusterStats = clusterAnalysis.cluster_stats || [];
    
    // Render each cluster
    for (let i = 0; i < clusterStats.length; i++) {
      const row = clusterStats.iloc ? clusterStats.iloc[i] : clusterStats[i];
      const card = document.createElement('div');
      card.className = 'segment-card';
      
      // Get values - handle different column structures
      const clusterId = row.cluster_id ?? i;
      const customerCount = row.customer_count || 0;
      const featureKeys = currentDataset.selected_features.slice(0, 2).map(feature =>
        `avg_${feature.toLowerCase().replaceAll(' ', '_')}`);
      const avgIncome = row[featureKeys[0]] ?? 0;
      const avgSpending = row[featureKeys[1]] ?? 0;
      const description = row.segment_description || '';
      
      card.innerHTML = `
        <div>
          <div class="segment-label">Cluster ${clusterId}</div>
          <div>${customerCount} customers</div>
        </div>
        <div>
          <div>Avg ${currentDataset.selected_features[0]}: ${parseFloat(avgIncome).toFixed(2)}</div>
          <div>Avg ${currentDataset.selected_features[1]}: ${parseFloat(avgSpending).toFixed(1)}</div>
        </div>
        <div class="segment-description">${description}</div>
      `;
      
      segmentsGrid.appendChild(card);
    }
    
    // Show remaining sections
    showSection('segments-section');
    showSection('evaluation-section');
    showSection('download-section');
    updateNavLink('results-link');
  }
  
  // Display evaluation metrics
  function displayEvaluationMetrics(metrics) {
    const metricsHtml = `
      <div class="metric-item">
        <div class="metric-name">Number of Clusters</div>
        <div class="metric-value">${metrics.n_clusters}</div>
      </div>
      <div class="metric-item">
        <div class="metric-name">Silhouette Score</div>
        <div class="metric-value">${metrics.silhouette_score || 'Not calculated'}</div>
      </div>
      <div class="metric-item">
        <div class="metric-name">Inertia</div>
        <div class="metric-value">${metrics.inertia || 'N/A'}</div>
      </div>
      <div class="metric-item">
        <div class="metric-name">Iterations</div>
        <div class="metric-value">${metrics.iterations || 'N/A'}</div>
      </div>
    `;
    
    elements.evaluationMetrics.innerHTML = metricsHtml;
  }
  
  // Download file
  function downloadFile(type) {
    if (!currentExperimentId) {
      showUploadStatus('No experiment found.', 'error');
      return;
    }
    
    let filename;
    switch(type) {
      case 'clustered':
        filename = `clustered_customers_${currentExperimentId}.csv`;
        break;
      case 'analysis':
        filename = `cluster_analysis_${currentExperimentId}.csv`;
        break;
      case 'metrics':
        filename = `model_metrics_${currentExperimentId}.json`;
        break;
      case 'results':
        filename = `clustering_results_${currentExperimentId}.json`;
        break;
    }
    
    fetch(`/api/download/${filename}`, {
      method: 'GET'
    })
    .then(response => {
      if (response.ok) {
        return response.blob();
      }
      throw new Error('File not found');
    })
    .then(blob => {
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      document.body.removeChild(a);
    })
    .catch(error => {
      showUploadStatus(`Error downloading ${type}: ${error.message}`, 'error');
    });
  }
  
  // Reset experiment
  function resetExperiment() {
    if (currentExperimentId) {
      fetch('/api/reset', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ experiment_id: currentExperimentId })
      })
      .then(response => response.json())
      .then(data => {
        if (data.success) {
          // Reset UI
          currentExperimentId = null;
          currentDataset = null;
          localStorage.removeItem('segmentationExperimentId');
          
          // Hide all sections except dashboard
          showSection('dashboard-section');
          updateNavLink('dashboard-link');
          
          // Clear form inputs
          document.getElementById('n-clusters').value = 5;
          document.getElementById('random-state').value = 42;
          document.getElementById('n-init').value = 10;
          document.getElementById('init-method').value = 'k-means++';
          
          // Clear chips
          document.querySelectorAll('.chip').forEach(chip => {
            chip.classList.remove('selected');
          });
          
          showUploadStatus('Experiment reset successfully.', 'success');
        }
      })
      .catch(error => console.error('Reset error:', error));
    } else {
      // Reset all
      fetch('/api/reset', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({})
      })
      .then(response => response.json())
      .then(data => {
        if (data.success) {
          showUploadStatus('All experiments reset.', 'success');
        }
      });
    }
  }
  
  // Initialize
  function init() {
    // Show dashboard by default
    showSection('dashboard-section');
    updateNavLink('dashboard-link');
    
    // Initialize feature selection
    initFeatureSelection();
    currentExperimentId = localStorage.getItem('segmentationExperimentId');
    if (currentExperimentId) loadSavedResults();
  }
  
  window.downloadFile = downloadFile;
  window.resetExperiment = resetExperiment;
  init();
});
