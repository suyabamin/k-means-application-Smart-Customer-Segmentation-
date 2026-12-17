(() => {
  'use strict';

  const state = {
    experimentId: null,
    datasetInfo: null,
    preview: null,
    selectedFeatures: [],
    results: null,
    charts: { elbow: null, scatter: null, distribution: null, comparison: null },
    currentPage: 'dashboard',
    toastTimer: null
  };

  const COLORS = ['#3269e7', '#22a9bc', '#8069d1', '#e7a444', '#24936f', '#df6e77', '#566a88', '#a873b5'];
  const PAGE_NAMES = { dashboard: 'Overview', upload: 'Dataset upload', preview: 'Data preview', configure: 'K-Means setup', elbow: 'Elbow method', results: 'Clustering results' };
  const byId = (id) => document.getElementById(id);

  document.addEventListener('DOMContentLoaded', initialize);

  function initialize() {
    document.querySelectorAll('[data-page]').forEach(control => control.addEventListener('click', event => {
      if (control.tagName === 'A') event.preventDefault();
      navigate(control.dataset.page);
    }));
    byId('csv-upload').addEventListener('change', event => {
      const [file] = event.target.files || [];
      if (file) uploadFile(file);
    });
    setupDropZone();
    byId('numerical-columns').addEventListener('click', handleFeatureToggle);
    byId('run-elbow').addEventListener('click', runElbow);
    byId('run-clustering').addEventListener('click', runClustering);
    document.querySelectorAll('[data-download]').forEach(button => button.addEventListener('click', () => downloadFile(button.dataset.download)));
    byId('mobile-menu').addEventListener('click', toggleMobileMenu);
    byId('mobile-scrim').addEventListener('click', closeMobileMenu);
    byId('reset-button').addEventListener('click', resetExperiment);
    ['n-clusters', 'random-state', 'n-init', 'init-method'].forEach(id => byId(id).addEventListener('input', updateDashboard));
    navigate('dashboard', { replace: true });
    const savedId = localStorage.getItem('segmentationExperimentId');
    if (savedId) restoreExperiment(savedId);
    updateDashboard();
  }

  function navigate(page, options = {}) {
    if (!PAGE_NAMES[page]) return;
    if (page === 'preview' && !state.experimentId) return promptForUpload();
    if (page === 'configure' && !state.experimentId) return promptForUpload();
    if (page === 'elbow' && !state.experimentId) return promptForUpload();
    if (page === 'results' && state.experimentId && !state.results) return restoreExperiment(state.experimentId, true);
    if (page === 'results' && !state.results) {
      showToast('Train K-Means to see clustering results.', 'error');
      return;
    }

    state.currentPage = page;
    document.querySelectorAll('.page').forEach(section => {
      const active = section.dataset.view === page;
      section.hidden = !active;
      section.classList.toggle('active', active);
    });
    document.querySelectorAll('.nav-item[data-page]').forEach(link => {
      const active = link.dataset.page === page;
      link.classList.toggle('active', active);
      if (active) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    });
    byId('page-title').textContent = PAGE_NAMES[page];
    closeMobileMenu();
    if (!options.replace && location.hash !== `#${page}`) history.replaceState(null, '', `#${page}`);
    if (page === 'configure') updateConfigView();
    if (page === 'results' && state.results) requestAnimationFrame(resizeCharts);
    updateDashboard();
  }

  function promptForUpload() {
    showToast('Upload a customer CSV before continuing.', 'error');
    navigate('upload');
  }

  function setupDropZone() {
    const zone = byId('drop-zone');
    zone.addEventListener('click', event => {
      if (event.target.closest('button, label')) return;
      byId('csv-upload').click();
    });
    zone.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        byId('csv-upload').click();
      }
    });
    ['dragenter', 'dragover'].forEach(type => zone.addEventListener(type, event => {
      event.preventDefault();
      zone.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach(type => zone.addEventListener(type, event => {
      event.preventDefault();
      zone.classList.remove('dragover');
    }));
    zone.addEventListener('drop', event => {
      const [file] = event.dataTransfer.files || [];
      if (file) uploadFile(file);
    });
    byId('browse-button').addEventListener('click', () => byId('csv-upload').click());
  }

  async function uploadFile(file) {
    if (!/\.csv$/i.test(file.name)) return showToast('Choose a .csv file to continue.', 'error');
    if (file.size > 16 * 1024 * 1024) return showToast('This file is larger than the 16 MB upload limit.', 'error');

    setLoading('upload-progress', true);
    byId('upload-progress-text').textContent = `Uploading ${file.name} and checking its columns…`;
    byId('upload-complete').hidden = true;
    const form = new FormData();
    form.append('file', file);
    try {
      const data = await fetchJson('/api/upload', { method: 'POST', body: form });
      state.experimentId = data.experiment_id;
      state.datasetInfo = data.dataset_info;
      state.preview = null;
      state.results = null;
      state.selectedFeatures = [];
      localStorage.setItem('segmentationExperimentId', state.experimentId);
      renderUploadComplete(file.name, data.dataset_info);
      await loadPreview();
      navigate('preview');
      showToast('Dataset uploaded and validated.', 'success');
    } catch (error) {
      showToast(error.message || 'The dataset could not be uploaded.', 'error');
    } finally {
      setLoading('upload-progress', false);
      byId('csv-upload').value = '';
      updateDashboard();
    }
  }

  function renderUploadComplete(filename, info) {
    byId('uploaded-file-name').textContent = filename;
    byId('uploaded-file-summary').textContent = `${formatNumber(info.dimensions.rows)} rows · ${formatNumber(info.dimensions.columns)} columns`;
    byId('upload-complete').hidden = false;
    byId('upload-nav-dot').classList.add('visible');
  }

  async function loadPreview() {
    const data = await fetchJson(`/api/dataset/preview/${encodeURIComponent(state.experimentId)}`);
    state.preview = data;
    state.datasetInfo = data.dataset_info || state.datasetInfo;
    const numerical = data.numerical_columns || [];
    const defaultCandidates = ['Annual Income (k$)', 'Spending Score (1-100)'].filter(name => numerical.includes(name));
    state.selectedFeatures = defaultCandidates.length >= 2 ? defaultCandidates : numerical.slice(0, 2);
    renderPreview(data);
    updateConfigView();
  }

  function renderPreview(data) {
    const info = data.dataset_info || state.datasetInfo;
    if (!info) return;
    byId('row-count').textContent = formatNumber(info.dimensions.rows);
    byId('col-count').textContent = formatNumber(info.dimensions.columns);
    byId('preview-numeric-count').textContent = formatNumber((data.numerical_columns || []).length);
    byId('preview-missing-count').textContent = formatNumber(Object.values(info.missing_values || {}).reduce((sum, count) => sum + count, 0));
    byId('preview-filename').textContent = info.filename || 'Uploaded dataset';
    byId('preview-row-caption').textContent = `${(data.preview || []).length} row sample`;
    renderDataTable(data.columns || info.columns || [], data.preview || []);
    renderFeatureButtons(data.numerical_columns || [], state.selectedFeatures, true);
    renderFeatureButtons(data.categorical_columns || [], [], false);
    updateConfigView();
  }

  function renderDataTable(columns, rows) {
    const head = byId('preview-table-head');
    const body = byId('data-preview-table');
    head.replaceChildren();
    body.replaceChildren();
    const headerRow = document.createElement('tr');
    columns.forEach(column => {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = column;
      headerRow.appendChild(th);
    });
    head.appendChild(headerRow);
    rows.forEach(row => {
      const tr = document.createElement('tr');
      columns.forEach(column => {
        const td = document.createElement('td');
        td.textContent = row[column] == null ? '' : String(row[column]);
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
  }

  function renderFeatureButtons(columns, selected, selectable) {
    const container = byId(selectable ? 'numerical-columns' : 'categorical-columns');
    container.replaceChildren();
    columns.forEach(column => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'feature-chip';
      button.dataset.feature = column;
      button.setAttribute('aria-pressed', String(selected.includes(column)));
      const icon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      icon.setAttribute('class', 'icon');
      const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
      use.setAttribute('href', selected.includes(column) ? '#i-check' : '#i-sliders');
      icon.appendChild(use);
      button.append(icon, document.createTextNode(column));
      if (!selectable) button.disabled = true;
      container.appendChild(button);
    });
    updateFeatureSelectionLabels();
  }

  function handleFeatureToggle(event) {
    const button = event.target.closest('button[data-feature]');
    if (!button) return;
    const feature = button.dataset.feature;
    if (state.selectedFeatures.includes(feature)) state.selectedFeatures = state.selectedFeatures.filter(item => item !== feature);
    else state.selectedFeatures = [...state.selectedFeatures, feature];
    button.setAttribute('aria-pressed', String(state.selectedFeatures.includes(feature)));
    const use = button.querySelector('use');
    use.setAttribute('href', state.selectedFeatures.includes(feature) ? '#i-check' : '#i-sliders');
    updateFeatureSelectionLabels();
    updateConfigView();
    updateDashboard();
  }

  function updateFeatureSelectionLabels() {
    byId('selected-feature-count').textContent = `${state.selectedFeatures.length} selected`;
    const tags = state.selectedFeatures.map(feature => makeFeatureTag(feature));
    byId('config-feature-tags').replaceChildren(...tags.map(tag => tag.cloneNode(true)));
    byId('elbow-feature-tags').replaceChildren(...tags.map(tag => tag.cloneNode(true)));
    byId('result-feature-tags').replaceChildren(...tags.map(tag => tag.cloneNode(true)));
    byId('config-feature-label').textContent = state.selectedFeatures.length >= 2
      ? 'These features will be standardized and used by K-Means.'
      : 'Choose at least two numerical features in Data preview.';
  }

  function makeFeatureTag(label) {
    const tag = document.createElement('span');
    tag.className = 'feature-tag';
    tag.textContent = label;
    return tag;
  }

  function updateConfigView() {
    updateFeatureSelectionLabels();
    byId('overview-init').textContent = byId('init-method').value;
    byId('overview-random').textContent = byId('random-state').value || '42';
  }

  async function runElbow() {
    if (!ensureReady()) return;
    if (state.selectedFeatures.length < 1) return showToast('Select numerical features in Data preview first.', 'error');
    const button = byId('run-elbow');
    button.disabled = true;
    const previous = button.innerHTML;
    button.innerHTML = '<span class="spinner"></span> Calculating…';
    try {
      const data = await fetchJson(`/api/elbow?experiment_id=${encodeURIComponent(state.experimentId)}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ feature_cols: state.selectedFeatures })
      });
      state.selectedFeatures = data.selected_features || state.selectedFeatures;
      byId('suggested-k').textContent = data.elbow_data.optimal_k;
      byId('elbow-interpretation').textContent = `The returned inertia curve suggests K = ${data.elbow_data.optimal_k} as a useful point to inspect. Compare it with your analysis goals.`;
      byId('elbow-empty').hidden = true;
      renderElbowChart(data.elbow_data);
      updateFeatureSelectionLabels();
      showToast('Elbow analysis completed using the selected dataset.', 'success');
    } catch (error) {
      showToast(error.message || 'Elbow analysis failed.', 'error');
    } finally {
      button.disabled = false;
      button.innerHTML = previous;
    }
  }

  function renderElbowChart(data) {
    if (!window.Chart) return chartUnavailable();
    destroyChart('elbow');
    const ctx = byId('elbow-chart').getContext('2d');
    state.charts.elbow = new Chart(ctx, {
      type: 'line',
      data: { labels: data.chart_data.labels, datasets: [{
        label: 'Inertia', data: data.chart_data.data, borderColor: '#3269e7',
        backgroundColor: 'rgba(50,105,231,.09)', fill: true, tension: .28,
        pointRadius: 3, pointHoverRadius: 5, pointBackgroundColor: '#fff', pointBorderWidth: 2
      }] },
      options: chartOptions({ xTitle: 'Number of clusters (K)', yTitle: 'Inertia' })
    });
  }

  async function runClustering() {
    if (!ensureReady()) return;
    if (state.selectedFeatures.length < 2) {
      showToast('Choose at least two numerical features before training.', 'error');
      navigate('preview');
      return;
    }
    const k = Number.parseInt(byId('n-clusters').value, 10);
    const nInit = Number.parseInt(byId('n-init').value, 10);
    if (!Number.isInteger(k) || k < 2 || (state.datasetInfo && k > state.datasetInfo.dimensions.rows)) return showToast('K must be between 2 and the number of customers.', 'error');
    if (!Number.isInteger(nInit) || nInit < 1) return showToast('Initializations must be a positive whole number.', 'error');

    const button = byId('run-clustering');
    button.disabled = true;
    setLoading('training-progress', true);
    byId('training-progress-text').textContent = 'Scaling selected features and fitting K-Means…';
    try {
      const data = await fetchJson(`/api/cluster?experiment_id=${encodeURIComponent(state.experimentId)}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ n_clusters: k, random_state: Number.parseInt(byId('random-state').value, 10) || 42,
          n_init: nInit, init: byId('init-method').value, feature_cols: state.selectedFeatures })
      });
      state.results = data.results;
      state.selectedFeatures = data.results.selected_features || state.selectedFeatures;
      updateFeatureSelectionLabels();
      renderResults(data.results);
      showToast('K-Means training completed.', 'success');
    } catch (error) {
      showToast(error.message || 'K-Means training failed.', 'error');
    } finally {
      setLoading('training-progress', false);
      button.disabled = false;
    }
  }

  function renderResults(results) {
    state.results = results;
    if (results.selected_features) state.selectedFeatures = results.selected_features;
    byId('results-overview').textContent = `${formatNumber(results.n_samples)} customers · ${results.selected_features.join(' · ')}`;
    byId('metric-customers').textContent = formatNumber(results.n_samples);
    byId('metric-k').textContent = String(results.n_clusters);
    animateMetric(byId('metric-silhouette'), results.metrics.silhouette_score);
    animateMetric(byId('metric-inertia'), results.metrics.inertia);
    byId('results-ready').hidden = false;
    byId('results-nav-badge').hidden = false;
    byId('segment-count-caption').textContent = `${results.n_clusters} clusters`;
    byId('assignments-summary').textContent = `${formatNumber((results.assignments || []).length)} customers`;
    byId('scatter-subtitle').textContent = `${results.visualization.x_feature} × ${results.visualization.y_feature} · centroid markers shown`;
    renderEvaluation(results);
    renderSegments(results);
    renderAssignments(results.assignments || []);
    updateFeatureSelectionLabels();
    navigate('results');
    byId('scatter-empty').hidden = true;
    byId('distribution-empty').hidden = true;
    byId('comparison-empty').hidden = true;
    requestAnimationFrame(() => renderResultCharts(results));
  }

  function renderEvaluation(results) {
    const metrics = results.metrics;
    const rows = [
      ['Silhouette score', metrics.silhouette_score],
      ['Inertia', metrics.inertia],
      ['Iterations', metrics.iterations],
      ['Features used', String(results.selected_features.length)],
      ['Initialization', byId('init-method').value]
    ];
    const container = byId('evaluation-metrics');
    container.replaceChildren(...rows.map(([name, value]) => {
      const row = document.createElement('div');
      row.className = 'evaluation-line';
      const label = document.createElement('span');
      label.textContent = name;
      const metric = document.createElement('strong');
      metric.textContent = value == null ? 'Not calculated' : String(value);
      row.append(label, metric);
      return row;
    }));
  }

  function renderSegments(results) {
    const analysis = results.cluster_analysis;
    const rows = analysis.cluster_stats || [];
    const colors = rows.map((_, index) => COLORS[index % COLORS.length]);
    const container = byId('segments-grid');
    container.replaceChildren(...rows.map((row, index) => {
      const card = document.createElement('article');
      card.className = 'segment-card';
      card.style.animationDelay = `${Math.min(index * 45, 240)}ms`;
      const header = document.createElement('div');
      header.className = 'segment-top';
      const label = document.createElement('strong');
      label.className = 'segment-label';
      const swatch = document.createElement('i');
      swatch.className = 'segment-swatch';
      swatch.style.backgroundColor = colors[index];
      label.append(swatch, document.createTextNode(`Cluster ${row.cluster_id}`));
      const count = document.createElement('span');
      count.className = 'segment-count';
      count.textContent = `${formatNumber(row.customer_count)} customers`;
      header.append(label, count);
      const description = document.createElement('p');
      description.className = 'segment-description';
      description.textContent = row.segment_description || 'Customer group identified by K-Means.';
      const features = document.createElement('div');
      results.selected_features.slice(0, 2).forEach(feature => {
        const line = document.createElement('div');
        line.className = 'segment-feature';
        const name = document.createElement('span');
        name.textContent = feature;
        const value = document.createElement('strong');
        const key = `avg_${feature.toLowerCase().replaceAll(' ', '_')}`;
        value.textContent = Number(row[key] || 0).toFixed(1);
        line.append(name, value);
        features.appendChild(line);
      });
      card.append(header, description, features);
      return card;
    }));
  }

  function renderAssignments(rows) {
    const head = byId('assignments-head');
    const body = byId('assignments-body');
    head.replaceChildren();
    body.replaceChildren();
    if (!rows.length) return;
    const columns = Object.keys(rows[0]);
    const header = document.createElement('tr');
    columns.forEach(column => {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = column;
      header.appendChild(th);
    });
    head.appendChild(header);
    const fragment = document.createDocumentFragment();
    rows.forEach(row => {
      const tr = document.createElement('tr');
      columns.forEach(column => {
        const td = document.createElement('td');
        td.textContent = row[column] == null ? '' : String(row[column]);
        tr.appendChild(td);
      });
      fragment.appendChild(tr);
    });
    body.appendChild(fragment);
  }

  function renderResultCharts(results) {
    if (!window.Chart) return chartUnavailable();
    const analysis = results.cluster_analysis;
    const stats = analysis.cluster_stats || [];
    const visualization = results.visualization;
    const clusterIds = analysis.cluster_ids || [];
    const chartColors = clusterIds.map((_, index) => COLORS[index % COLORS.length]);

    destroyChart('scatter');
    const scatterSets = clusterIds.map((cluster, index) => ({
      label: `Cluster ${cluster}`,
      data: visualization.points.filter(point => point.cluster === cluster).map(point => ({ x: point.x, y: point.y })),
      backgroundColor: chartColors[index], pointRadius: 3.2, pointHoverRadius: 5
    }));
    scatterSets.push({ label: 'Centroids', data: visualization.centroids.map(point => ({ x: point.x, y: point.y })),
      type: 'scatter', backgroundColor: '#182744', borderColor: '#fff', borderWidth: 1.5,
      pointStyle: 'crossRot', pointRadius: 9, pointHoverRadius: 11 });
    state.charts.scatter = new Chart(byId('cluster-chart').getContext('2d'), {
      type: 'scatter', data: { datasets: scatterSets }, options: chartOptions({ xTitle: visualization.x_feature, yTitle: visualization.y_feature, legend: true })
    });

    destroyChart('distribution');
    state.charts.distribution = new Chart(byId('distribution-chart').getContext('2d'), {
      type: 'doughnut', data: { labels: clusterIds.map(id => `Cluster ${id}`), datasets: [{
        data: analysis.customer_counts, backgroundColor: chartColors, borderColor: '#fff', borderWidth: 3, hoverOffset: 5
      }] }, options: { responsive: true, maintainAspectRatio: false, cutout: '68%', animation: { duration: 700 },
        plugins: { legend: { display: false }, tooltip: { backgroundColor: '#122039', padding: 10 } } }
    });
    const legend = byId('distribution-legend');
    legend.replaceChildren(...clusterIds.map((id, index) => {
      const item = document.createElement('span');
      item.className = 'legend-entry';
      const swatch = document.createElement('i');
      swatch.style.backgroundColor = chartColors[index];
      item.append(swatch, document.createTextNode(`C${id} · ${analysis.customer_counts[index]}`));
      return item;
    }));

    destroyChart('comparison');
    const featureNames = results.selected_features.slice(0, 2);
    const valueKey = feature => `avg_${feature.toLowerCase().replaceAll(' ', '_')}`;
    state.charts.comparison = new Chart(byId('comparison-chart').getContext('2d'), {
      type: 'bar', data: { labels: stats.map(row => `Cluster ${row.cluster_id}`), datasets: featureNames.map((feature, index) => ({
        label: feature, data: stats.map(row => Number(row[valueKey(feature)] || 0)),
        backgroundColor: index ? 'rgba(37,184,206,.76)' : 'rgba(50,105,231,.78)', borderRadius: 5, maxBarThickness: 34
      })) }, options: chartOptions({ xTitle: 'Cluster', yTitle: 'Mean feature value', legend: true })
    });
  }

  function chartOptions({ xTitle, yTitle, legend = false }) {
    return {
      responsive: true, maintainAspectRatio: false, animation: { duration: 650, easing: 'easeOutQuart' },
      interaction: { mode: 'nearest', intersect: false },
      plugins: { legend: { display: legend, position: 'bottom', labels: { usePointStyle: true, boxWidth: 7, boxHeight: 7, padding: 14, color: '#687790', font: { family: 'DM Sans', size: 9 } } },
        tooltip: { backgroundColor: '#122039', padding: 10, titleFont: { size: 10 }, bodyFont: { size: 9 }, displayColors: true } },
      scales: { x: { title: { display: true, text: xTitle, color: '#7d8ba1', font: { size: 9, weight: '600' } }, grid: { color: 'rgba(220,226,235,.48)' }, ticks: { color: '#7d8ba1', font: { size: 9 } } },
        y: { title: { display: true, text: yTitle, color: '#7d8ba1', font: { size: 9, weight: '600' } }, grid: { color: 'rgba(220,226,235,.55)' }, ticks: { color: '#7d8ba1', font: { size: 9 } }, beginAtZero: false } }
    };
  }

  function destroyChart(name) {
    if (state.charts[name]) {
      state.charts[name].destroy();
      state.charts[name] = null;
    }
  }

  function resizeCharts() {
    Object.values(state.charts).forEach(chart => chart && chart.resize());
  }

  function chartUnavailable() {
    ['elbow-empty', 'scatter-empty', 'distribution-empty', 'comparison-empty'].forEach(id => { byId(id).hidden = false; });
    showToast('Chart.js did not load. Metrics and cluster summaries are still available.', 'error');
  }

  async function restoreExperiment(id, navigateToResults = false) {
    document.body.classList.add('restoring');
    state.experimentId = id;
    setExperimentStatus('Restoring experiment…', false);
    try {
      const data = await fetchJson(`/api/results/${encodeURIComponent(id)}`);
      state.results = data.results;
      state.datasetInfo = { filename: 'Restored experiment', dimensions: { rows: data.results.n_samples, columns: 0 }, columns: [], missing_values: {} };
      state.selectedFeatures = data.results.selected_features || [];
      renderResults(data.results);
      if (!navigateToResults) navigate('dashboard');
    } catch (resultsError) {
      try {
        const preview = await fetchJson(`/api/dataset/preview/${encodeURIComponent(id)}`);
        state.preview = preview;
        state.datasetInfo = preview.dataset_info;
        state.selectedFeatures = ['Annual Income (k$)', 'Spending Score (1-100)'].filter(feature => preview.numerical_columns.includes(feature));
        renderPreview(preview);
        renderUploadComplete(preview.dataset_info.filename, preview.dataset_info);
        if (navigateToResults) navigate('preview');
        setExperimentStatus('Dataset ready', true);
      } catch (previewError) {
        state.experimentId = null;
        state.results = null;
        localStorage.removeItem('segmentationExperimentId');
        setExperimentStatus('No active dataset', false);
        if (navigateToResults) showToast(resultsError.message || previewError.message || 'The previous experiment is no longer available.', 'error');
      }
    }
    document.body.classList.remove('restoring');
    updateDashboard();
  }

  async function downloadFile(type) {
    if (!state.experimentId || !state.results) return showToast('Train the model before downloading results.', 'error');
    const names = { clustered: `clustered_customers_${state.experimentId}.csv`, analysis: `cluster_analysis_${state.experimentId}.csv`,
      metrics: `model_metrics_${state.experimentId}.json`, results: `clustering_results_${state.experimentId}.json` };
    const filename = names[type];
    try {
      const response = await fetch(`/api/download/${encodeURIComponent(filename)}`);
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.error || `Download failed (${response.status}).`);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      showToast(`${filename} downloaded.`, 'success');
    } catch (error) {
      showToast(error.message || 'The report could not be downloaded.', 'error');
    }
  }

  async function resetExperiment() {
    if (state.experimentId) {
      try {
        await fetchJson('/api/reset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ experiment_id: state.experimentId }) });
      } catch (error) {
        showToast(error.message || 'Could not reset the active experiment.', 'error');
        return;
      }
    }
    Object.keys(state.charts).forEach(destroyChart);
    state.experimentId = null;
    state.datasetInfo = null;
    state.preview = null;
    state.results = null;
    state.selectedFeatures = [];
    localStorage.removeItem('segmentationExperimentId');
    byId('upload-complete').hidden = true;
    byId('results-nav-badge').hidden = true;
    byId('upload-nav-dot').classList.remove('visible');
    byId('n-clusters').value = '5';
    byId('random-state').value = '42';
    byId('n-init').value = '10';
    byId('init-method').value = 'k-means++';
    setExperimentStatus('No active dataset', false);
    navigate('dashboard');
    showToast('Workspace reset.', 'success');
  }

  function updateDashboard() {
    const info = state.datasetInfo;
    byId('overview-dataset').textContent = info ? 'Dataset ready' : 'Not uploaded';
    byId('overview-filename').textContent = info ? (info.filename || 'Uploaded CSV') : 'Upload a CSV to begin';
    byId('overview-rows').textContent = info ? formatNumber(info.dimensions.rows) : '—';
    byId('overview-features').textContent = info ? String(state.selectedFeatures.length || 0) : '—';
    byId('overview-feature-label').textContent = state.selectedFeatures.length
      ? state.selectedFeatures.join(' · ')
      : (info ? `${(info.numerical_columns || []).length || 'Available'} numerical columns` : 'Numerical input columns');
    byId('overview-clusters').textContent = state.results ? String(state.results.n_clusters) : '—';
    byId('overview-model-status').textContent = state.results ? `Silhouette ${state.results.metrics.silhouette_score}` : 'Model not trained';
    byId('experiment-status').textContent = state.results ? 'Results available' : info ? 'Dataset ready' : 'No active dataset';
    byId('experiment-status').parentElement.classList.toggle('ready', Boolean(info));
    byId('experiment-status-dot').style.background = info ? '#27bd91' : '#b7c0cd';
    byId('reset-button').hidden = !state.experimentId;
    byId('n-clusters').max = info ? String(info.dimensions.rows) : '200';
    byId('overview-init').textContent = byId('init-method').value;
    byId('overview-random').textContent = byId('random-state').value || '42';
    const step = state.results ? 5 : state.preview ? 2 : info ? 2 : 1;
    byId('workflow-step-counter').textContent = `STEP 0${step} / 05`;
    document.querySelectorAll('.workflow-step').forEach((item, index) => {
      item.classList.toggle('is-complete', index < step - 1);
      item.classList.toggle('is-current', index === step - 1);
    });
  }

  function setExperimentStatus(text, ready) {
    byId('experiment-status').textContent = text;
    byId('experiment-status').parentElement.classList.toggle('ready', ready);
  }

  function ensureReady() {
    if (!state.experimentId) {
      showToast('Upload a dataset before running this analysis.', 'error');
      navigate('upload');
      return false;
    }
    return true;
  }

  async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    let data;
    try { data = await response.json(); }
    catch { throw new Error(`The server returned an unreadable response (${response.status}).`); }
    if (!response.ok || data.success === false) throw new Error(data.error || `Request failed (${response.status}).`);
    return data;
  }

  function animateMetric(element, value) {
    const target = Number.parseFloat(value);
    if (!Number.isFinite(target) || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      element.textContent = value == null ? '—' : String(value);
      return;
    }
    const decimals = String(value).split('.')[1]?.length || 0;
    const duration = 650;
    const start = performance.now();
    function frame(now) {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      element.textContent = (target * eased).toFixed(decimals);
      if (progress < 1) requestAnimationFrame(frame);
      else element.textContent = String(value);
    }
    requestAnimationFrame(frame);
  }

  function setLoading(id, loading) { byId(id).hidden = !loading; }

  function showToast(message, type = 'success') {
    const region = byId('toast-region');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    const iconWrap = document.createElement('span');
    iconWrap.className = 'toast-icon';
    const icon = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    icon.setAttribute('class', 'icon');
    const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    use.setAttribute('href', type === 'error' ? '#i-close' : '#i-check');
    icon.appendChild(use);
    iconWrap.appendChild(icon);
    const text = document.createElement('span');
    text.textContent = message;
    toast.append(iconWrap, text);
    region.appendChild(toast);
    window.setTimeout(() => toast.remove(), 4200);
  }

  function toggleMobileMenu() {
    const open = byId('sidebar').classList.toggle('open');
    byId('mobile-menu').setAttribute('aria-expanded', String(open));
    byId('mobile-scrim').classList.toggle('visible', open);
  }

  function closeMobileMenu() {
    byId('sidebar').classList.remove('open');
    byId('mobile-menu').setAttribute('aria-expanded', 'false');
    byId('mobile-scrim').classList.remove('visible');
  }

  function formatNumber(value) { return new Intl.NumberFormat().format(Number(value) || 0); }
})();
