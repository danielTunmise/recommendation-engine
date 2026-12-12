// Dashboard script: fetches from the API and draws tables.
// Every element id used here exists in index.html.

const MODEL_LABELS = {
  pop: 'Popularity', popularity: 'Popularity', mf: 'Matrix Factorization',
  ncf: 'Neural CF', content: 'Content-based', hybrid: 'Hybrid'
};
const MODEL_ORDER = ['pop', 'mf', 'ncf', 'content', 'hybrid'];
const METRIC_COLUMNS = [
  ['ndcg@10', 'NDCG@10'], ['precision@10', 'Precision@10'], ['recall@10', 'Recall@10'],
  ['map@10', 'MAP@10'], ['hit_rate@10', 'Hit Rate@10']
];

async function getJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    let detail = response.statusText;
    try { const body = await response.json(); if (body.detail) detail = body.detail; } catch (e) { /* ignore */ }
    throw new Error('HTTP ' + response.status + ': ' + detail);
  }
  return response.json();
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showMessage(container, text, kind) {
  container.replaceChildren(el('div', 'message message-' + (kind || 'info'), text));
}

// Draws a table whose column headers sort the rows when clicked.
// columns: [{label, key, numeric, format}]
function renderTable(container, columns, rows, options) {
  options = options || {};
  const state = { key: options.sortKey || null, desc: true };
  const wrap = el('div', 'table-container');
  container.replaceChildren(wrap);

  function draw() {
    const data = rows.slice();
    if (state.key) {
      const col = columns.find(c => c.key === state.key);
      data.sort((a, b) => {
        const x = a[state.key], y = b[state.key];
        const cmp = col && col.numeric ? (Number(x) - Number(y)) : String(x).localeCompare(String(y));
        return state.desc ? -cmp : cmp;
      });
    }
    const table = el('table', 'table');
    const headRow = el('tr');
    columns.forEach(col => {
      const th = el('th', col.numeric ? 'text-right' : '');
      th.scope = 'col';
      if (state.key === col.key) th.setAttribute('aria-sort', state.desc ? 'descending' : 'ascending');
      const btn = el('button', 'sort-btn', col.label + (state.key === col.key ? (state.desc ? ' ▾' : ' ▴') : ''));
      btn.type = 'button';
      btn.addEventListener('click', () => {
        if (state.key === col.key) state.desc = !state.desc; else { state.key = col.key; state.desc = true; }
        draw();
      });
      th.appendChild(btn);
      headRow.appendChild(th);
    });
    const thead = el('thead'); thead.appendChild(headRow);
    const tbody = el('tbody');
    data.forEach(row => {
      const tr = el('tr', options.highlight && options.highlight(row) ? 'highlight' : '');
      columns.forEach(col => {
        const v = row[col.key];
        const text = v === null || v === undefined || v === '' ? '-' : (col.format ? col.format(v) : String(v));
        tr.appendChild(el('td', col.numeric ? 'text-right table-cell-numerics' : '', text));
      });
      tbody.appendChild(tr);
    });
    table.append(thead, tbody);
    wrap.replaceChildren(table);
  }
  draw();
}

const ITEM_COLUMNS = [
  { label: 'Item ID', key: 'item_id', numeric: true },
  { label: 'Score', key: 'score', numeric: true, format: v => Number(v).toFixed(4) },
  { label: 'Category ID', key: 'category_id', numeric: true }
];

async function loadTrending(k, days) {
  const box = document.getElementById('trending-results');
  showMessage(box, 'Loading trending products...');
  try {
    const data = await getJson('/recommendations/trending?k=' + (k || 10) + '&days=' + (days || 7));
    if (!data.items || !data.items.length) return showMessage(box, 'No trending products found.');
    renderTable(box, ITEM_COLUMNS, data.items, { sortKey: 'score' });
  } catch (e) { showMessage(box, 'Error loading trending: ' + e.message, 'error'); }
}

async function loadUserRecommendations(userId, model) {
  const box = document.getElementById('user-results');
  showMessage(box, 'Loading recommendations...');
  try {
    const data = await getJson('/recommendations/' + userId + '?k=10&model=' + encodeURIComponent(model));
    if (!data.items || !data.items.length) return showMessage(box, 'No recommendations found.');
    const table = document.createElement('div');
    box.replaceChildren(table);
    if (data.cold_start) {
      table.appendChild(el('div', 'message message-info',
        'This visitor has no history in the training data, so these are the trending products instead.'));
    }
    const holder = el('div');
    table.appendChild(holder);
    renderTable(holder, ITEM_COLUMNS, data.items, { sortKey: 'score' });
  } catch (e) { showMessage(box, 'Error loading recommendations: ' + e.message, 'error'); }
}

async function loadSimilarItems(itemId) {
  const box = document.getElementById('similar-results');
  showMessage(box, 'Loading similar products...');
  try {
    const data = await getJson('/recommendations/similar/' + itemId + '?k=10');
    if (!data.items || !data.items.length) {
      return showMessage(box, 'No similar products found. The product ID may not be in the data.');
    }
    renderTable(box, ITEM_COLUMNS, data.items, { sortKey: 'score' });
  } catch (e) { showMessage(box, 'Error loading similar products: ' + e.message, 'error'); }
}

async function loadModelComparison() {
  const box = document.getElementById('model-results');
  showMessage(box, 'Loading evaluation results...');
  try {
    const data = await getJson('/evaluation');
    const results = (data.results || []).filter(r => r.split === 'test');
    if (!results.length) return showMessage(box, 'No evaluation results found. Run run_pipeline.py first.');
    const byModel = {};
    results.forEach(r => {
      byModel[r.model] = byModel[r.model] || { model: r.model };
      byModel[r.model][r.metric] = r.value;
    });
    const rows = Object.values(byModel).map(r => {
      r.label = MODEL_LABELS[r.model] || r.model;
      return r;
    });
    rows.sort((a, b) => MODEL_ORDER.indexOf(a.model) - MODEL_ORDER.indexOf(b.model));
    const best = Math.max.apply(null, rows.map(r => r['ndcg@10'] || 0));
    const columns = [{ label: 'Model', key: 'label' }].concat(
      METRIC_COLUMNS.map(m => ({ label: m[1], key: m[0], numeric: true, format: v => Number(v).toFixed(4) })));
    renderTable(box, columns, rows, { sortKey: 'ndcg@10', highlight: r => (r['ndcg@10'] || 0) === best });
  } catch (e) { showMessage(box, 'Error loading model comparison: ' + e.message, 'error'); }
}

document.addEventListener('DOMContentLoaded', function () {
  document.getElementById('user-form').addEventListener('submit', function (e) {
    e.preventDefault();
    const id = document.getElementById('user-id').value.trim();
    const box = document.getElementById('user-results');
    if (!/^\d+$/.test(id)) return showMessage(box, 'Please enter a whole number for the user ID.', 'error');
    loadUserRecommendations(id, document.getElementById('user-model').value);
  });
  document.getElementById('similar-form').addEventListener('submit', function (e) {
    e.preventDefault();
    const id = document.getElementById('similar-item-id').value.trim();
    const box = document.getElementById('similar-results');
    if (!/^\d+$/.test(id)) return showMessage(box, 'Please enter a whole number for the product ID.', 'error');
    loadSimilarItems(id);
  });
  document.getElementById('trending-refresh').addEventListener('click', function () { loadTrending(10, 7); });
  loadTrending(10, 7);
  loadModelComparison();
});
