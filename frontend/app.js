/* ============================================================
   ORCA — Orchestrated Recurring Coordination Analyzer
   Dashboard Application Logic
   ============================================================ */

'use strict';

/* ── State ── */
const state = {
  clusters: [],           // raw from results.json
  fileName: null,
  currentView: 'landing',
  filterMode: 'all',
  sortMode: 'score-desc',
  displayedCount: 50,
  inspectorFilter: '',
  selectedCluster: null,
  charts: {},
};

/* ── DOM refs ── */
const $ = id => document.getElementById(id);
const views = {
  landing:   $('view-landing'),
  overview:  $('view-overview'),
  clusters:  $('view-clusters'),
  analytics: $('view-analytics'),
  heatmap:   $('view-heatmap'),
  inspector: $('view-inspector'),
};

/* ── Utility: Score → category ── */
function category(cluster) {
  if (cluster.is_coordinated) return 'high';
  if (cluster.coordination_score >= 0.35) return 'review';
  return 'not';
}

function categoryLabel(cat) {
  return { high: 'HIGH CONFIDENCE', review: 'REVIEW', not: 'REJECTED' }[cat];
}

function scoreColor(cat) {
  return { high: 'var(--high)', review: 'var(--review)', not: 'var(--text-muted)' }[cat];
}

function fmtScore(s) {
  return (s * 100).toFixed(1) + '%';
}

function fmtScoreRaw(s) {
  return s.toFixed(4);
}

/* ── Toast ── */
let toastTimer;
function showToast(msg) {
  const t = $('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 2800);
}

/* ── Navigation ── */
function switchView(viewName) {
  if (viewName === state.currentView && viewName !== 'landing') return;

  Object.values(views).forEach(v => {
    if (v) { v.style.display = 'none'; v.classList.remove('active'); }
  });

  const target = views[viewName];
  if (!target) return;
  target.style.display = 'block';
  target.classList.add('active');

  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  const navBtn = $('nav-' + viewName);
  if (navBtn) navBtn.classList.add('active');

  const titles = {
    overview:  ['Overview', 'ORCA — Orchestrated Recurring Coordination Analyzer'],
    clusters:  ['Clusters', 'All detected clusters, filtered and sorted'],
    analytics: ['Analytics', 'Score distributions and trend analysis'],
    heatmap:   ['Score Map', 'Visual intensity heatmap of all clusters'],
    inspector: ['Inspector', 'Deep-dive into individual clusters'],
  };

  if (titles[viewName]) {
    $('page-title').textContent = titles[viewName][0];
    $('page-subtitle').textContent = titles[viewName][1];
  }

  state.currentView = viewName;

  // Lazy render charts
  if (viewName === 'analytics') renderAnalytics();
  if (viewName === 'heatmap') renderHeatmap();
}

document.querySelectorAll('.nav-item').forEach(btn => {
  btn.addEventListener('click', () => {
    if (state.clusters.length === 0) {
      showToast('Please load a results.json file first');
      return;
    }
    switchView(btn.dataset.view);
  });
});

document.getElementById('view-all-btn')?.addEventListener('click', () => switchView('clusters'));

/* ── File Normalization for Any JSON ── */
function normalizeJSON(data) {
  let rawItems = [];
  
  if (Array.isArray(data)) {
    rawItems = data;
  } else if (typeof data === 'object' && data !== null) {
    // Look for any property that is an array
    const arrayKey = Object.keys(data).find(k => Array.isArray(data[k]));
    if (arrayKey) {
      rawItems = data[arrayKey];
    } else {
      // Treat the object itself as a single item
      rawItems = [data];
    }
  }

  // Map each raw item to a standardized cluster object
  return rawItems.map((item, idx) => {
    if (typeof item !== 'object' || item === null) {
      item = { value: item };
    }
    
    // Find post_ids or something similar
    let post_ids = [];
    if (Array.isArray(item.post_ids)) {
      post_ids = item.post_ids;
    } else if (Array.isArray(item.posts)) {
      post_ids = item.posts;
    } else if (Array.isArray(item.ids)) {
      post_ids = item.ids;
    } else {
      // Find the first array property in item
      const firstArrKey = Object.keys(item).find(k => Array.isArray(item[k]));
      if (firstArrKey) {
        post_ids = item[firstArrKey];
      } else {
        post_ids = [`item_${idx}`];
      }
    }
    post_ids = post_ids.map(id => String(id));

    // Find coordination_score, score, value, etc.
    let coordination_score = 0.5;
    const scoreKeys = ['coordination_score', 'score', 'value', 'confidence', 'weight', 'probability', 'prob'];
    const foundKey = Object.keys(item).find(k => scoreKeys.includes(k.toLowerCase()) && typeof item[k] === 'number');
    
    if (foundKey !== undefined) {
      coordination_score = item[foundKey];
      if (coordination_score > 1.0 && coordination_score <= 100.0) {
        coordination_score = coordination_score / 100.0;
      }
    } else {
      const floatKey = Object.keys(item).find(k => !isNaN(parseFloat(item[k])) && typeof item[k] === 'number');
      if (floatKey) {
        coordination_score = item[floatKey];
        if (coordination_score > 1.0 && coordination_score <= 100.0) {
          coordination_score = coordination_score / 100.0;
        }
      }
    }
    coordination_score = Math.max(0.0, Math.min(1.0, coordination_score));

    // Find is_coordinated or decision
    let is_coordinated = false;
    const boolKeys = ['is_coordinated', 'coordinated', 'active', 'flagged', 'label', 'detect'];
    const foundBoolKey = Object.keys(item).find(k => boolKeys.includes(k.toLowerCase()) && typeof item[k] === 'boolean');
    if (foundBoolKey !== undefined) {
      is_coordinated = item[foundBoolKey];
    } else {
      is_coordinated = coordination_score >= 0.6;
    }

    return {
      ...item,
      post_ids,
      coordination_score,
      is_coordinated
    };
  });
}

/* ── File Loading ── */
function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    try {
      const data = JSON.parse(e.target.result);
      const normalized = normalizeJSON(data);
      if (normalized.length === 0) {
        showToast('Empty JSON file or couldn\'t identify data items.');
        return;
      }
      state.clusters = normalized;
      state.fileName = file.name;
      showToast('✅ ORCA — Data loaded: ' + state.clusters.length + ' items found');
      onDataLoaded();
    } catch (err) {
      showToast('Failed to parse JSON: ' + err.message);
    }
  };
  reader.readAsText(file);
}

['file-upload', 'file-upload-landing'].forEach(id => {
  const el = $(id);
  if (el) el.addEventListener('change', e => handleFile(e.target.files[0]));
});

function onDataLoaded() {
  // Update status
  const dot = document.querySelector('.status-dot');
  dot.className = 'status-dot status-loaded';
  $('file-status').querySelector('.status-text').textContent = state.fileName;
  $('cluster-count-badge').textContent = state.clusters.length;
  $('search-bar').style.display = 'flex';

  // Render overview
  renderStats();
  renderTopClusters();
  renderScoreDistChart();
  renderDecisionDonut();
  renderClusters();
  renderInspectorList();

  switchView('overview');
  $('page-subtitle').textContent = state.clusters.length + ' clusters loaded · ' + state.fileName;
}

/* ── Stats ── */
function renderStats() {
  const { clusters } = state;
  const high   = clusters.filter(c => c.is_coordinated).length;
  const review = clusters.filter(c => !c.is_coordinated && c.coordination_score >= 0.35).length;
  const posts  = clusters.reduce((s, c) => s + c.post_ids.length, 0);
  const avg    = clusters.reduce((s, c) => s + c.coordination_score, 0) / clusters.length;
  const max    = Math.max(...clusters.map(c => c.coordination_score));

  animateNumber($('stat-total'), clusters.length);
  animateNumber($('stat-high'),  high);
  animateNumber($('stat-review'), review);
  animateNumber($('stat-posts'), posts);
  $('stat-avg').textContent = (avg * 100).toFixed(1) + '%';
  $('stat-max').textContent = (max * 100).toFixed(1) + '%';
}

function animateNumber(el, target) {
  if (!el) return;
  let current = 0;
  const step = Math.ceil(target / 40);
  const timer = setInterval(() => {
    current = Math.min(current + step, target);
    el.textContent = current.toLocaleString();
    if (current >= target) clearInterval(timer);
  }, 20);
}

/* ── Top Clusters ── */
function renderTopClusters() {
  const top = [...state.clusters].sort((a, b) => b.coordination_score - a.coordination_score).slice(0, 8);
  const list = $('top-clusters-list');
  list.innerHTML = '';

  top.forEach((c, i) => {
    const cat = category(c);
    const div = document.createElement('div');
    div.className = 'top-cluster-item';
    div.innerHTML = `
      <span class="tc-rank">#${i + 1}</span>
      <div class="tc-score-bar-wrapper">
        <div class="tc-meta">${c.post_ids.length} posts · score ${fmtScoreRaw(c.coordination_score)}</div>
        <div class="tc-score-bar">
          <div class="tc-score-fill ${cat}" style="width:${c.coordination_score * 100}%"></div>
        </div>
      </div>
      <span class="tc-score-text">${fmtScore(c.coordination_score)}</span>
      <span class="tc-badge badge-${cat === 'high' ? 'high' : cat === 'review' ? 'review' : 'not'}">${categoryLabel(cat)}</span>
    `;
    div.addEventListener('click', () => openModal(c, i));
    list.appendChild(div);
  });
}

/* ── Score Distribution Chart ── */
function renderScoreDistChart() {
  const ctx = $('score-dist-chart')?.getContext('2d');
  if (!ctx) return;

  if (state.charts.scoreDist) state.charts.scoreDist.destroy();

  const bins = 20;
  const counts = new Array(bins).fill(0);
  state.clusters.forEach(c => {
    const bin = Math.min(Math.floor(c.coordination_score * bins), bins - 1);
    counts[bin]++;
  });

  const labels = Array.from({ length: bins }, (_, i) => ((i / bins) * 100).toFixed(0) + '%');
  const colors = counts.map((_, i) => {
    const s = i / bins;
    if (s >= 0.35 && state.clusters.some(c => c.is_coordinated && c.coordination_score >= s * 1))
      return 'rgba(52,211,153,0.75)';
    if (s >= 0.35) return 'rgba(251,191,36,0.6)';
    return 'rgba(129,140,248,0.45)';
  });

  state.charts.scoreDist = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Clusters',
        data: counts,
        backgroundColor: colors,
        borderColor: colors.map(c => c.replace(/[\d.]+\)$/, '0.9)')),
        borderWidth: 1,
        borderRadius: 3,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { callbacks: {
        label: ctx => `${ctx.parsed.y} cluster${ctx.parsed.y !== 1 ? 's' : ''}`
      }}},
      scales: {
        x: { ticks: { color: '#475569', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.03)' } },
        y: { ticks: { color: '#475569', font: { size: 10 } }, grid: { color: 'rgba(255,255,255,0.05)' }, beginAtZero: true }
      },
    }
  });
}

/* ── Decision Donut ── */
function renderDecisionDonut() {
  const ctx = $('decision-donut')?.getContext('2d');
  if (!ctx) return;

  if (state.charts.donut) state.charts.donut.destroy();

  const high   = state.clusters.filter(c => c.is_coordinated).length;
  const review = state.clusters.filter(c => !c.is_coordinated && c.coordination_score >= 0.35).length;
  const reject = state.clusters.length - high - review;

  state.charts.donut = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['HIGH CONFIDENCE', 'REVIEW', 'REJECTED'],
      datasets: [{
        data: [high, review, reject],
        backgroundColor: ['rgba(52,211,153,0.8)', 'rgba(251,191,36,0.8)', 'rgba(71,85,105,0.6)'],
        borderColor: ['#34d399', '#fbbf24', '#475569'],
        borderWidth: 1.5,
        hoverOffset: 6,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '65%',
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: {
          label: ctx => ` ${ctx.label}: ${ctx.parsed} (${((ctx.parsed / state.clusters.length) * 100).toFixed(1)}%)`
        }}
      }
    }
  });

  const legend = $('donut-legend');
  legend.innerHTML = '';
  [['HIGH CONFIDENCE', '#34d399', high], ['REVIEW', '#fbbf24', review], ['REJECTED', '#475569', reject]].forEach(([label, color, count]) => {
    legend.innerHTML += `
      <div class="legend-item">
        <span class="legend-dot" style="background:${color}"></span>
        <span>${label}<br/><strong style="color:var(--text-primary);font-family:'JetBrains Mono'">${count}</strong></span>
      </div>
    `;
  });
}

/* ── Clusters View ── */
function getFilteredSorted() {
  let list = [...state.clusters];

  if (state.filterMode === 'high')   list = list.filter(c => c.is_coordinated);
  if (state.filterMode === 'review') list = list.filter(c => !c.is_coordinated && c.coordination_score >= 0.35);
  if (state.filterMode === 'not')    list = list.filter(c => !c.is_coordinated && c.coordination_score < 0.35);

  const searchVal = $('search-input')?.value?.toLowerCase() || '';
  if (searchVal) {
    list = list.filter(c => c.post_ids.some(pid => pid.toLowerCase().includes(searchVal)));
  }

  if (state.sortMode === 'score-desc') list.sort((a, b) => b.coordination_score - a.coordination_score);
  if (state.sortMode === 'score-asc')  list.sort((a, b) => a.coordination_score - b.coordination_score);
  if (state.sortMode === 'posts-desc') list.sort((a, b) => b.post_ids.length - a.post_ids.length);
  if (state.sortMode === 'posts-asc')  list.sort((a, b) => a.post_ids.length - b.post_ids.length);

  return list;
}

function renderClusters() {
  const list = getFilteredSorted();
  const grid = $('clusters-grid');
  const wrapper = $('load-more-wrapper');
  grid.innerHTML = '';
  state.displayedCount = 50;

  const toShow = list.slice(0, state.displayedCount);
  toShow.forEach((c, i) => grid.appendChild(makeClusterCard(c, i)));

  if (list.length > state.displayedCount) {
    wrapper.style.display = 'flex';
    $('load-more-btn').onclick = () => {
      state.displayedCount += 50;
      const more = list.slice(state.displayedCount - 50, state.displayedCount);
      more.forEach((c, i) => grid.appendChild(makeClusterCard(c, state.displayedCount - 50 + i)));
      if (state.displayedCount >= list.length) wrapper.style.display = 'none';
    };
  } else {
    wrapper.style.display = 'none';
  }
}

function makeClusterCard(c, idx) {
  const cat = category(c);
  const div = document.createElement('div');
  div.className = `cluster-card card-${cat}`;

  const pct = (c.coordination_score * 100).toFixed(1);
  const barColor = cat === 'high' ? 'linear-gradient(90deg,#34d399,#10b981)'
                 : cat === 'review' ? 'linear-gradient(90deg,#fbbf24,#f59e0b)'
                 : 'linear-gradient(90deg,rgba(129,140,248,0.5),rgba(167,139,250,0.5))';

  div.innerHTML = `
    <div class="cluster-card-header">
      <span class="cluster-rank">#${idx + 1}</span>
      <span class="tc-badge badge-${cat === 'high' ? 'high' : cat === 'review' ? 'review' : 'not'}">${categoryLabel(cat)}</span>
    </div>
    <div class="cluster-score-row">
      <span class="cluster-score-big score-${cat}">${pct}%</span>
      <div>
        <div class="cluster-score-label">Coordination Score</div>
      </div>
    </div>
    <div class="cluster-bar">
      <div class="cluster-bar-fill" style="width:${pct}%;background:${barColor}"></div>
    </div>
    <div class="cluster-stats">
      <span class="cluster-stat">
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        ${c.post_ids.length} posts
      </span>
      <span class="cluster-stat" style="font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--text-muted)">
        raw: ${fmtScoreRaw(c.coordination_score)}
      </span>
    </div>
  `;

  div.addEventListener('click', () => openModal(c, idx));
  return div;
}

/* ── Filter chips ── */
document.querySelectorAll('.filter-chip').forEach(chip => {
  chip.addEventListener('click', () => {
    document.querySelectorAll('.filter-chip').forEach(c => c.classList.remove('active'));
    chip.classList.add('active');
    state.filterMode = chip.dataset.filter;
    renderClusters();
  });
});

$('sort-select')?.addEventListener('change', e => {
  state.sortMode = e.target.value;
  renderClusters();
});

$('search-input')?.addEventListener('input', () => renderClusters());

/* ── Analytics Charts ── */
function renderAnalytics() {
  renderScatter();
  renderCDF();
  renderHistogram();
}

function renderScatter() {
  const ctx = $('scatter-chart')?.getContext('2d');
  if (!ctx) return;
  if (state.charts.scatter) state.charts.scatter.destroy();

  const data = state.clusters.map(c => ({
    x: c.post_ids.length,
    y: c.coordination_score * 100,
    cat: category(c),
  }));

  const colors = data.map(d =>
    d.cat === 'high'   ? 'rgba(52,211,153,0.75)' :
    d.cat === 'review' ? 'rgba(251,191,36,0.7)' :
                         'rgba(129,140,248,0.4)'
  );

  state.charts.scatter = new Chart(ctx, {
    type: 'scatter',
    data: {
      datasets: [{
        label: 'Clusters',
        data,
        backgroundColor: colors,
        borderColor: colors.map(c => c.replace(/[\d.]+\)$/, '1)')),
        borderWidth: 1,
        pointRadius: 5,
        pointHoverRadius: 7,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: {
          label: ctx => `Posts: ${ctx.parsed.x}  Score: ${ctx.parsed.y.toFixed(1)}%`
        }}
      },
      scales: {
        x: {
          title: { display: true, text: 'Posts in Cluster', color: '#475569', font: { size: 11 } },
          ticks: { color: '#475569', font: { size: 10 } },
          grid: { color: 'rgba(255,255,255,0.04)' },
        },
        y: {
          title: { display: true, text: 'Coordination Score (%)', color: '#475569', font: { size: 11 } },
          ticks: { color: '#475569', font: { size: 10 }, callback: v => v + '%' },
          grid: { color: 'rgba(255,255,255,0.04)' },
          min: 0, max: 100,
        }
      }
    }
  });
}

function renderCDF() {
  const ctx = $('cdf-chart')?.getContext('2d');
  if (!ctx) return;
  if (state.charts.cdf) state.charts.cdf.destroy();

  const sorted = [...state.clusters].map(c => c.coordination_score * 100).sort((a, b) => a - b);
  const data = sorted.map((s, i) => ({ x: s, y: ((i + 1) / sorted.length) * 100 }));

  state.charts.cdf = new Chart(ctx, {
    type: 'line',
    data: {
      datasets: [{
        label: 'CDF',
        data,
        borderColor: 'rgba(129,140,248,0.9)',
        backgroundColor: 'rgba(129,140,248,0.07)',
        fill: true,
        tension: 0.3,
        pointRadius: 0,
        borderWidth: 2,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: {
          label: ctx => `Score: ${ctx.parsed.x.toFixed(1)}%  Cumulative: ${ctx.parsed.y.toFixed(1)}%`
        }}
      },
      scales: {
        x: {
          type: 'linear',
          title: { display: true, text: 'Coordination Score (%)', color: '#475569', font: { size: 11 } },
          ticks: { color: '#475569', font: { size: 10 }, callback: v => v + '%' },
          grid: { color: 'rgba(255,255,255,0.04)' },
        },
        y: {
          title: { display: true, text: 'Cumulative % of Clusters', color: '#475569', font: { size: 11 } },
          ticks: { color: '#475569', font: { size: 10 }, callback: v => v + '%' },
          grid: { color: 'rgba(255,255,255,0.04)' },
          min: 0, max: 100,
        }
      }
    }
  });
}

function renderHistogram() {
  const ctx = $('histogram-chart')?.getContext('2d');
  if (!ctx) return;
  if (state.charts.hist) state.charts.hist.destroy();

  const bins = 25;
  const labels = [];
  const high = [], review = [], notCoord = [];

  for (let i = 0; i < bins; i++) {
    const lo = i / bins, hi = (i + 1) / bins;
    labels.push((lo * 100).toFixed(0) + '–' + (hi * 100).toFixed(0) + '%');
    const inBin = state.clusters.filter(c => c.coordination_score >= lo && c.coordination_score < hi);
    high.push(inBin.filter(c => c.is_coordinated).length);
    review.push(inBin.filter(c => !c.is_coordinated && c.coordination_score >= 0.35).length);
    notCoord.push(inBin.filter(c => !c.is_coordinated && c.coordination_score < 0.35).length);
  }

  state.charts.hist = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [
        { label: 'HIGH CONFIDENCE', data: high, backgroundColor: 'rgba(52,211,153,0.75)', borderRadius: 3 },
        { label: 'REVIEW',          data: review, backgroundColor: 'rgba(251,191,36,0.65)', borderRadius: 3 },
        { label: 'REJECTED',        data: notCoord, backgroundColor: 'rgba(71,85,105,0.5)', borderRadius: 3 },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          display: true,
          labels: { color: '#94a3b8', font: { size: 11 }, boxWidth: 10, boxHeight: 10, borderRadius: 3 }
        },
        tooltip: { mode: 'index' }
      },
      scales: {
        x: {
          stacked: true,
          ticks: { color: '#475569', font: { size: 9 }, maxRotation: 45 },
          grid: { color: 'rgba(255,255,255,0.03)' }
        },
        y: {
          stacked: true,
          ticks: { color: '#475569', font: { size: 10 } },
          grid: { color: 'rgba(255,255,255,0.05)' },
          beginAtZero: true
        }
      }
    }
  });
}

/* ── Heatmap ── */
function renderHeatmap() {
  const grid = $('heatmap-grid');
  if (!grid) return;
  grid.innerHTML = '';

  const sorted = [...state.clusters].sort((a, b) => b.coordination_score - a.coordination_score);

  sorted.forEach((c, i) => {
    const score = c.coordination_score;
    const cat = category(c);
    const cell = document.createElement('div');
    cell.className = 'heatmap-cell';
    cell.title = `#${i+1} · Score: ${fmtScore(score)} · ${c.post_ids.length} posts · ${categoryLabel(cat)}`;

    // Color mapping
    let color;
    if (c.is_coordinated) {
      // Green for confirmed
      const g = Math.round(100 + score * 155);
      color = `rgb(30,${g},100)`;
    } else if (score >= 0.35) {
      // Amber for review
      const r = Math.round(180 + score * 75);
      color = `rgb(${r},${Math.round(score * 200)},30)`;
    } else {
      // Purple-blue for low
      const v = Math.round(score * 200);
      color = `rgb(${40 + v},${50 + Math.round(v * 0.6)},${100 + v})`;
    }

    cell.style.background = color;
    cell.style.boxShadow = c.is_coordinated ? `0 0 6px rgba(52,211,153,0.4)` : '';
    cell.addEventListener('click', () => openModal(c, i));
    grid.appendChild(cell);
  });
}

/* ── Inspector ── */
function renderInspectorList() {
  const list = $('inspector-list');
  if (!list) return;
  list.innerHTML = '';

  const sorted = [...state.clusters].sort((a, b) => b.coordination_score - a.coordination_score);
  const filter = state.inspectorFilter.toLowerCase();

  sorted.forEach((c, i) => {
    if (filter && !c.post_ids.some(p => p.toLowerCase().includes(filter))) return;
    const cat = category(c);
    const item = document.createElement('div');
    item.className = 'inspector-item';
    item.innerHTML = `
      <span class="insp-rank">${i + 1}</span>
      <span class="insp-dot ${cat}"></span>
      <div class="insp-info">
        <div class="insp-posts">${c.post_ids.length} posts</div>
        <div class="insp-score">${fmtScore(c.coordination_score)}</div>
      </div>
      <span class="tc-badge badge-${cat === 'high' ? 'high' : cat === 'review' ? 'review' : 'not'}" style="font-size:9px">${categoryLabel(cat)}</span>
    `;
    item.addEventListener('click', () => {
      document.querySelectorAll('.inspector-item').forEach(el => el.classList.remove('selected'));
      item.classList.add('selected');
      renderInspectorDetail(c, i);
    });
    list.appendChild(item);
  });
}

$('inspector-search')?.addEventListener('input', e => {
  state.inspectorFilter = e.target.value;
  renderInspectorList();
});

function renderInspectorDetail(c, rank) {
  const detail = $('inspector-detail');
  if (!detail) return;

  const cat = category(c);
  const pct = (c.coordination_score * 100).toFixed(2);

  // Generate list of extra dynamic metadata properties
  const excludedKeys = ['post_ids', 'coordination_score', 'is_coordinated'];
  const extraMetadata = Object.keys(c)
    .filter(k => !excludedKeys.includes(k))
    .map(k => {
      let val = c[k];
      if (typeof val === 'object' && val !== null) {
        val = JSON.stringify(val);
      }
      return `
        <div style="margin-bottom: 8px; font-size: 12px; line-height: 1.4;">
          <strong style="color: var(--accent-primary); font-family: 'JetBrains Mono', monospace;">${k}:</strong> 
          <span style="color: var(--text-primary); word-break: break-all;">${val}</span>
        </div>
      `;
    }).join('');

  detail.innerHTML = `
    <div class="detail-header">
      <div>
        <div class="detail-title">Cluster #${rank + 1} · ${categoryLabel(cat)}</div>
        <div class="detail-subtitle">coordination_score = ${fmtScoreRaw(c.coordination_score)}</div>
      </div>
      <span class="tc-badge badge-${cat === 'high' ? 'high' : cat === 'review' ? 'review' : 'not'}" style="font-size:12px;padding:5px 12px">${pct}%</span>
    </div>
    <div class="detail-body">
      <div class="detail-section">
        <div class="detail-section-title">Score Components</div>
        <div class="score-components">
          ${renderScoreComp('Coordination Score', c.coordination_score)}
          ${renderScoreComp('Post Volume', Math.min(c.post_ids.length / 100, 1), c.post_ids.length + ' posts')}
          ${renderScoreComp('Is Coordinated', c.is_coordinated ? 1 : 0, c.is_coordinated ? 'YES' : 'NO')}
          ${renderScoreComp('Score Band', cat === 'high' ? 1 : cat === 'review' ? 0.5 : 0.1, categoryLabel(cat))}
        </div>
      </div>
      <div class="detail-section">
        <div class="detail-section-title">Score Bar</div>
        <div class="cluster-bar" style="height:8px;margin-bottom:8px">
          <div class="cluster-bar-fill" style="width:${pct}%;background:${cat === 'high' ? 'linear-gradient(90deg,#34d399,#10b981)' : cat === 'review' ? 'linear-gradient(90deg,#fbbf24,#f59e0b)' : 'linear-gradient(90deg,rgba(129,140,248,0.5),rgba(167,139,250,0.5))'}"></div>
        </div>
        <div style="font-size:12px;color:var(--text-muted)">${pct}% coordination score</div>
      </div>
      
      ${extraMetadata ? `
      <div class="detail-section">
        <div class="detail-section-title">Extra Fields & Metadata</div>
        <div style="background: rgba(255,255,255,0.02); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 12px; max-height: 180px; overflow-y: auto;">
          ${extraMetadata}
        </div>
      </div>
      ` : ''}

      <div class="detail-section">
        <div class="detail-section-title">Post IDs (${c.post_ids.length})</div>
        <div class="post-ids-list">
          ${c.post_ids.map(pid => `<span class="post-id-chip" onclick="copyToClipboard('${pid}',this)">${pid}</span>`).join('')}
        </div>
      </div>
    </div>
  `;
}

function renderScoreComp(label, value, overrideVal) {
  const pct = (value * 100).toFixed(0);
  const display = overrideVal !== undefined ? overrideVal : pct + '%';
  return `
    <div class="score-comp">
      <div class="score-comp-label">${label}</div>
      <div class="score-comp-bar"><div class="score-comp-fill" style="width:${pct}%"></div></div>
      <div class="score-comp-val">${display}</div>
    </div>
  `;
}

window.copyToClipboard = function(text, el) {
  navigator.clipboard.writeText(text).then(() => {
    showToast('Copied: ' + text);
    el.style.background = 'rgba(52,211,153,0.15)';
    el.style.borderColor = 'rgba(52,211,153,0.4)';
    setTimeout(() => {
      el.style.background = '';
      el.style.borderColor = '';
    }, 1000);
  });
};

/* ── Modal ── */
function openModal(c, rank) {
  const cat = category(c);
  const pct = (c.coordination_score * 100).toFixed(2);
  const scoreColor = cat === 'high' ? 'var(--high)' : cat === 'review' ? 'var(--review)' : 'var(--text-secondary)';

  $('modal-content').innerHTML = `
    <div class="modal-title">Cluster #${rank + 1}</div>
    <div class="modal-score-row">
      <div class="modal-score" style="color:${scoreColor}">${pct}%</div>
      <div class="modal-meta">
        <div class="modal-meta-item">Decision: <strong style="color:${scoreColor}">${categoryLabel(cat)}</strong></div>
        <div class="modal-meta-item">Is Coordinated: <strong>${c.is_coordinated ? '✓ YES' : '✗ NO'}</strong></div>
        <div class="modal-meta-item">Raw Score: <strong style="font-family:'JetBrains Mono'">${fmtScoreRaw(c.coordination_score)}</strong></div>
      </div>
    </div>

    <div class="modal-section">
      <div class="modal-section-label">Score Breakdown</div>
      <div class="cluster-bar" style="height:10px;margin-bottom:8px">
        <div class="cluster-bar-fill" style="width:${pct}%;background:${cat === 'high' ? 'linear-gradient(90deg,#34d399,#10b981)' : cat === 'review' ? 'linear-gradient(90deg,#fbbf24,#f59e0b)' : 'linear-gradient(90deg,rgba(129,140,248,0.5),rgba(167,139,250,0.5))'}"></div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">
        ${renderScoreComp('Coordination Score', c.coordination_score)}
        ${renderScoreComp('Post Volume (rel.)', Math.min(c.post_ids.length / 100, 1), c.post_ids.length + ' posts')}
      </div>
    </div>

    <div class="modal-section">
      <div class="modal-section-label">Post IDs (${c.post_ids.length} total)</div>
      <div class="post-id-list">
        ${c.post_ids.map(pid => `<span class="modal-pill" style="cursor:pointer" onclick="copyToClipboard('${pid}',this)" title="Click to copy">${pid}</span>`).join('')}
      </div>
    </div>

    <div style="margin-top:16px;font-size:11px;color:var(--text-muted);line-height:1.6;border-top:1px solid var(--border);padding-top:14px">
      <strong style="color:var(--text-secondary)">Interpretation:</strong>
      ${cat === 'high'
        ? 'This cluster has been flagged as <strong style="color:var(--high)">HIGH CONFIDENCE</strong> coordinated activity. The accounts in this group show strong patterns of coordinated behavior including recurring co-membership, shared rare artifacts, and tight temporal bursts. Still requires human review before final labeling.'
        : cat === 'review'
        ? 'This cluster shows <strong style="color:var(--review)">moderate coordination signals</strong> but did not pass the full HIGH_CONFIDENCE threshold. It may represent borderline coordination or a false positive. Recommend manual review.'
        : 'This cluster scored below the coordination threshold and is likely <strong style="color:var(--text-secondary)">organic crowd behavior</strong> — a popular topic, trending hashtag, or natural community discussion.'}
    </div>
  `;

  $('modal-overlay').style.display = 'flex';
  document.body.style.overflow = 'hidden';
}

$('modal-close')?.addEventListener('click', closeModal);
$('modal-overlay')?.addEventListener('click', e => {
  if (e.target === $('modal-overlay')) closeModal();
});

function closeModal() {
  $('modal-overlay').style.display = 'none';
  document.body.style.overflow = '';
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeModal();
});

/* ── Drag and drop on landing ── */
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => {
  e.preventDefault();
  const file = e.dataTransfer?.files?.[0];
  if (file && file.name.endsWith('.json')) handleFile(file);
  else showToast('⚠️ Please drop a .json file');
});

/* ── Initial state: show landing ── */
(function init() {
  Object.values(views).forEach(v => { if (v) v.style.display = 'none'; });
  views.landing.style.display = 'block';
  views.landing.classList.add('active');
})();
