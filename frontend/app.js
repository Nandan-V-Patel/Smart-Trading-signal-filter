/* Frontend logic for 5-tab Constraint-Aware Signal Filter PoC */
let simAbortController = null;
let lastSimData = null;

function isValidHttpUrl(u) {
    if (typeof u !== 'string') return false;
    const trimmed = u.trim();
    return /^https?:\/\/[^/\s]+/i.test(trimmed) && !trimmed.includes('null') && !trimmed.startsWith('file:');
}

function isLocalHost(host) {
    return host === '127.0.0.1' || host === 'localhost';
}

function defaultApiBase() {
    const proto = window.location.protocol;
    if (proto === 'http:' || proto === 'https:') {
        return window.location.origin;
    }
    return 'http://127.0.0.1:8000';
}

function initApiBase() {
    const saved = localStorage.getItem('sim_api_base');
    const host = window.location.hostname;
    const isRemote = (window.location.protocol === 'http:' || window.location.protocol === 'https:') && !isLocalHost(host);
    const pointsLocal = typeof saved === 'string' && /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?(\/|$)/i.test(saved.trim());
    if (isValidHttpUrl(saved) && !(isRemote && pointsLocal)) {
        document.getElementById('api-base').value = saved.trim().replace(/\/+$/, '');
    } else {
        localStorage.removeItem('sim_api_base');
        document.getElementById('api-base').value = defaultApiBase();
    }
}

function apiBase() {
    const raw = document.getElementById('api-base').value.trim().replace(/\/+$/, '');
    if (isValidHttpUrl(raw)) return raw;
    const fallback = defaultApiBase();
    document.getElementById('api-base').value = fallback;
    return fallback;
}

async function reconnectApi() {
    localStorage.setItem('sim_api_base', apiBase());
    await checkHealth();
    await runSim();
}

async function resetApi() {
    localStorage.removeItem('sim_api_base');
    document.getElementById('api-base').value = defaultApiBase();
    await checkHealth();
    await runSim();
}

function fmtNum(v, digits = 2) {
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(digits) : (0).toFixed(digits);
}

function fmtInt(v) {
    const n = Number(v);
    return Number.isFinite(n) ? Math.round(n).toLocaleString() : '0';
}

function switchTab(t) {
    ['sim', 'filter', 'data', 'paper', 'sys'].forEach(k => {
        document.getElementById('view-' + k).classList.toggle('hidden', k !== t);
        const btn = document.getElementById('tab-' + k);
        btn.className = k === t
            ? 'px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-blue-600 text-white shadow-sm transition'
            : 'px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-sky-50 text-slate-700 border border-blue-200 hover:bg-blue-100 transition';
    });
    if (t === 'filter' && lastSimData) renderFilterTabCharts(lastSimData);
    if (t === 'data') renderDataCalibrationCharts();
    if (t === 'paper') loadPaperResults();
    if (t === 'sys') checkHealth();
}

function syncLabels() {
    document.getElementById('lbl-coins').textContent = document.getElementById('n_coins').value;
    document.getElementById('lbl-days').textContent = document.getElementById('days').value + 'd';
    document.getElementById('lbl-cap').textContent = document.getElementById('max_open').value + ' slots';
    document.getElementById('lbl-fee').textContent = document.getElementById('fee_rt_bps').value + ' bps';
    document.getElementById('lbl-delay').textContent = document.getElementById('delay_base_sec').value + ' s';
    document.getElementById('lbl-jit').textContent = document.getElementById('jitter_median_sec').value + ' s';
    document.getElementById('lbl-k').textContent = document.getElementById('k_bps_sqrt_s').value;
    document.getElementById('lbl-rate').textContent = document.getElementById('rate_limit').value;
    document.getElementById('lbl-lam').textContent = document.getElementById('lam').value;
    document.getElementById('lbl-hurdle').textContent = document.getElementById('hurdle_bps').value + ' bps';
    document.getElementById('lbl-edge').textContent = document.getElementById('edge_bps').value + ' bps';
    document.getElementById('lbl-prob').textContent = Math.round(document.getElementById('active_prob').value * 100) + '%';
    document.getElementById('lbl-rho').textContent = document.getElementById('rho').value;
}

function highlightPreset(activeName) {
    document.querySelectorAll('.preset-btn').forEach(btn => {
        const isCurrent = btn.dataset.preset === activeName;
        const isColSpan = btn.classList.contains('col-span-2') ? 'col-span-2 ' : '';
        btn.className = isCurrent
            ? `${isColSpan}preset-btn px-2.5 py-2 text-xs font-semibold rounded-lg border-2 border-blue-600 bg-blue-50 text-blue-900 text-left transition`
            : `${isColSpan}preset-btn px-2.5 py-2 text-xs font-semibold rounded-lg border border-slate-200 hover:border-blue-500 hover:bg-blue-50 text-slate-700 text-left transition`;
    });
}

function applyPreset(name) {
    highlightPreset(name);
    const set = (id, v) => { document.getElementById(id).value = v; };
    // Keeps n_coins and days sticky across preset switches
    set('ma_pair', '10,30'); set('hold_min', 15);
    set('jitter_median_sec', 0.5); set('rate_policy', 'drop'); set('lam', 0.5); set('hurdle_bps', 0);

    if (name === 'no_edge') {
        set('edge_mode', 'none'); set('edge_bps', 0); set('fee_rt_bps', 20); set('delay_base_sec', 0); set('k_bps_sqrt_s', 1.4); set('rate_limit', 6); set('max_open', 5);
    } else if (name === 'sweet') {
        set('edge_mode', 'mixture'); set('edge_bps', 35); set('active_prob', 0.20); set('rho', 0.75); set('fee_rt_bps', 20); set('delay_base_sec', 0); set('k_bps_sqrt_s', 1.4); set('rate_limit', 6); set('max_open', 5);
    } else if (name === 'breakeven') {
        set('edge_mode', 'gaussian'); set('edge_bps', 20); set('rho', 0.70); set('fee_rt_bps', 20); set('delay_base_sec', 0); set('k_bps_sqrt_s', 1.4); set('rate_limit', 6); set('max_open', 5);
    } else if (name === 'tight_rate') {
        set('edge_mode', 'mixture'); set('edge_bps', 35); set('active_prob', 0.20); set('rho', 0.75); set('fee_rt_bps', 20); set('delay_base_sec', 0); set('k_bps_sqrt_s', 1.4); set('rate_limit', 2); set('max_open', 5);
    } else if (name === 'high_delay') {
        set('edge_mode', 'mixture'); set('edge_bps', 35); set('active_prob', 0.20); set('rho', 0.75); set('fee_rt_bps', 20); set('delay_base_sec', 120); set('k_bps_sqrt_s', 1.4); set('rate_limit', 6); set('max_open', 5);
    } else if (name === 'crash') {
        set('edge_mode', 'mixture'); set('edge_bps', 35); set('active_prob', 0.20); set('rho', 0.75); set('fee_rt_bps', 20); set('delay_base_sec', 0); set('k_bps_sqrt_s', 16.0); set('rate_limit', 6); set('max_open', 5);
    } else if (name === 'high_loose') {
        set('edge_mode', 'mixture'); set('edge_bps', 45); set('active_prob', 0.80); set('rho', 0.75); set('fee_rt_bps', 10); set('delay_base_sec', 0); set('k_bps_sqrt_s', 1.4); set('rate_limit', 50); set('max_open', 18);
    }
    syncLabels();
    runSim();
}

/* Interactive Hover Uplift for Overlapping Curves */
function highlightEquityTrace(activeIdx) {
    const el = document.getElementById('equity-chart');
    if (!el || !el.data || activeIdx < 0 || activeIdx >= el.data.length) return;
    const widths = [0, 1, 2, 3].map(i => (i === activeIdx ? 4.5 : 1.5));
    const opacities = [0, 1, 2, 3].map(i => (i === activeIdx ? 1.0 : 0.22));
    Plotly.restyle(el, { 'line.width': widths, opacity: opacities });
}

function resetEquityHighlight() {
    const el = document.getElementById('equity-chart');
    if (!el || !el.data) return;
    Plotly.restyle(el, { 'line.width': [3.0, 2.2, 2.0, 2.2], opacity: [1.0, 0.9, 0.85, 0.9] });
}

function renderEquityChart(data) {
    const keys = ['greedy_filter', 'naive_filter', 'top_n', 'send_all'];
    const colors = { greedy_filter: '#059669', naive_filter: '#2563EB', top_n: '#D97706', send_all: '#DC2626' };
    const names = { greedy_filter: 'Greedy Filter (Ours)', naive_filter: 'Naive Filter', top_n: 'Top-N Baseline', send_all: 'Send-All Baseline' };
    const dashes = { greedy_filter: 'solid', naive_filter: 'dot', top_n: 'dash', send_all: 'solid' };

    const traces = keys.map(k => ({
        x: data.curves[k].days,
        y: data.curves[k].cum_bps,
        name: names[k],
        mode: 'lines',
        opacity: k === 'greedy_filter' ? 1.0 : 0.9,
        line: { color: colors[k], width: k === 'greedy_filter' ? 3.0 : 2.2, dash: dashes[k] }
    }));

    const gPts = data.curves.greedy_filter;
    const aPts = data.curves.send_all;
    const gx = gPts.days[gPts.days.length - 1];
    const gy = gPts.cum_bps[gPts.cum_bps.length - 1];
    const ax = aPts.days[aPts.days.length - 1];
    const ay = aPts.cum_bps[aPts.cum_bps.length - 1];

    const annotations = [
        {
            x: gx, y: gy,
            text: `<b>Greedy Filter:</b> ${gy >= 0 ? '+' : ''}${Math.round(gy).toLocaleString()} bps`,
            showarrow: true, arrowhead: 2, ax: -55, ay: -28,
            font: { size: 11, color: '#065F46' },
            bgcolor: '#ECFDF5', bordercolor: '#6EE7B7', borderwidth: 1, borderpad: 4
        },
        {
            x: ax, y: ay,
            text: `<b>Send-All:</b> ${ay >= 0 ? '+' : ''}${Math.round(ay).toLocaleString()} bps`,
            showarrow: true, arrowhead: 2, ax: -55, ay: ay <= gy ? 28 : -32,
            font: { size: 11, color: '#991B1B' },
            bgcolor: '#FEF2F2', bordercolor: '#FCA5A5', borderwidth: 1, borderpad: 4
        }
    ];

    const chartEl = document.getElementById('equity-chart');
    Plotly.newPlot(chartEl, traces, {
        margin: { t: 18, r: 24, l: 65, b: 42 },
        paper_bgcolor: '#FFFFFF',
        plot_bgcolor: '#F8FAFC',
        hovermode: 'x unified',
        xaxis: { title: 'Out-of-Sample Days', gridcolor: '#E2E8F0' },
        yaxis: { title: 'Cumulative Net Return (bps)', gridcolor: '#E2E8F0', zeroline: true, zerolinecolor: '#94A3B8' },
        legend: { orientation: 'h', y: 1.14, font: { size: 11 } },
        annotations: annotations
    }, { responsive: true, displayModeBar: false });

    chartEl.on('plotly_hover', ev => {
        if (ev && ev.points && ev.points.length) highlightEquityTrace(ev.points[0].curveNumber);
    });
    chartEl.on('plotly_unhover', () => resetEquityHighlight());
}

function renderFilterTabCharts(data) {
    const polLabels = data.table.map(r => r.label);
    const gRow = data.table.find(r => r.label === 'greedy_filter');

    const funnelTraces = [
        { x: polLabels, y: data.table.map(r => r.filled), name: 'Filled Trades', type: 'bar', marker: { color: '#059669' } },
        { x: polLabels, y: data.table.map(r => r.skipped_filter), name: 'Skipped by Filter', type: 'bar', marker: { color: '#2563EB' } },
        { x: polLabels, y: data.table.map(r => r.dropped_rate), name: 'Dropped (Rate Cap)', type: 'bar', marker: { color: '#DC2626' } },
        { x: polLabels, y: data.table.map(r => r.rej_capital), name: 'Blocked (Capital Cap)', type: 'bar', marker: { color: '#D97706' } },
    ];

    Plotly.newPlot('funnel-chart', funnelTraces, {
        barmode: 'stack',
        margin: { t: 18, r: 20, l: 65, b: 42 },
        paper_bgcolor: '#FFFFFF',
        plot_bgcolor: '#F8FAFC',
        yaxis: { title: 'Signal Count', gridcolor: '#E2E8F0' },
        legend: { orientation: 'h', y: 1.15, font: { size: 10 } },
        annotations: [{
            x: 'greedy_filter',
            y: data.eval_signals * 0.55,
            text: `<b>${fmtInt(gRow.skipped_filter)}</b> weak signals filtered out`,
            showarrow: true, arrowhead: 2, ax: -45, ay: -25,
            font: { size: 10, color: '#1E40AF' },
            bgcolor: '#EFF6FF', bordercolor: '#93C5FD', borderwidth: 1, borderpad: 4
        }]
    }, { responsive: true, displayModeBar: false });

    const sp = data.spread_curve;
    const endDiff = sp.diff_bps[sp.diff_bps.length - 1] || 0;
    Plotly.newPlot('spread-chart', [{
        x: sp.days,
        y: sp.diff_bps,
        name: 'Greedy − Naive (bps)',
        mode: 'lines',
        fill: 'tozeroy',
        fillcolor: 'rgba(37, 99, 235, 0.12)',
        line: { color: '#2563EB', width: 2.5 }
    }], {
        margin: { t: 18, r: 20, l: 65, b: 42 },
        paper_bgcolor: '#FFFFFF',
        plot_bgcolor: '#F8FAFC',
        xaxis: { title: 'Out-of-Sample Days', gridcolor: '#E2E8F0' },
        yaxis: { title: 'Net Advantage (bps)', gridcolor: '#E2E8F0', zeroline: true, zerolinecolor: '#94A3B8' },
        annotations: [{
            x: sp.days[sp.days.length - 1],
            y: endDiff,
            text: `Final Spread: <b>${endDiff >= 0 ? '+' : ''}${endDiff.toLocaleString()} bps</b>`,
            showarrow: true, arrowhead: 2, ax: -55, ay: -25,
            font: { size: 10, color: '#1E40AF' },
            bgcolor: '#EFF6FF', bordercolor: '#93C5FD', borderwidth: 1, borderpad: 4
        }]
    }, { responsive: true, displayModeBar: false });
}

async function runSim() {
    if (simAbortController) simAbortController.abort();
    const controller = new AbortController();
    simAbortController = controller;

    const btn = document.getElementById('btn-run');
    btn.disabled = true;
    btn.textContent = 'Running Simulation...';

    const [fast, slow] = document.getElementById('ma_pair').value.split(',').map(Number);
    const payload = {
        n_coins: Number(document.getElementById('n_coins').value),
        days: Number(document.getElementById('days').value),
        fast, slow,
        hold_min: Number(document.getElementById('hold_min').value),
        max_open: Number(document.getElementById('max_open').value),
        fee_rt_bps: Number(document.getElementById('fee_rt_bps').value),
        delay_base_sec: Number(document.getElementById('delay_base_sec').value),
        jitter_median_sec: Number(document.getElementById('jitter_median_sec').value),
        k_bps_sqrt_s: Number(document.getElementById('k_bps_sqrt_s').value),
        rate_limit: Number(document.getElementById('rate_limit').value),
        rate_policy: document.getElementById('rate_policy').value,
        lam: Number(document.getElementById('lam').value),
        hurdle_bps: Number(document.getElementById('hurdle_bps').value),
        edge_mode: document.getElementById('edge_mode').value,
        edge_bps: Number(document.getElementById('edge_bps').value),
        active_prob: Number(document.getElementById('active_prob').value),
        rho: Number(document.getElementById('rho').value),
    };

    try {
        const res = await fetch(apiBase() + '/api/simulate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
            signal: controller.signal,
        });
        if (!res.ok) {
            const errBody = await res.text();
            throw new Error(`HTTP ${res.status}: ${errBody.slice(0, 180)}`);
        }
        const data = await res.json();
        if (simAbortController !== controller) return;
        lastSimData = data;

        const byPol = Object.fromEntries(data.table.map(r => [r.label, r]));
        const g = byPol['greedy_filter'], a = byPol['send_all'];
        document.getElementById('kpi-greedy').textContent = (g.net_total >= 0 ? '+' : '') + Number(g.net_total).toLocaleString() + ' bps';
        document.getElementById('kpi-greedy-sub').textContent = `${fmtInt(g.filled)} filled • ${fmtNum(g.hit_rate, 1)}% hit`;
        document.getElementById('kpi-all').textContent = (a.net_total >= 0 ? '+' : '') + Number(a.net_total).toLocaleString() + ' bps';
        document.getElementById('kpi-all-sub').textContent = `${fmtInt(a.filled)} filled • ${fmtNum(a.hit_rate, 1)}% hit`;
        document.getElementById('kpi-gain').textContent = (g.loss_avoided >= 0 ? '+' : '') + Number(g.loss_avoided).toLocaleString() + ' bps';
        document.getElementById('kpi-ms').textContent = data.elapsed_ms + ' ms';
        document.getElementById('kpi-sig').textContent = `${data.coins_used.length} coins • ${fmtInt(data.eval_signals)} signals`;

        document.getElementById('diag-regime').textContent = data.diagnostic.regime;
        document.getElementById('diag-bottleneck').textContent = 'Bottleneck: ' + data.diagnostic.bottleneck;
        document.getElementById('equity-explain-text').textContent = data.diagnostic.equity_explain;
        document.getElementById('funnel-explain-text').textContent = data.diagnostic.funnel_explain;
        document.getElementById('spread-explain-text').textContent = data.diagnostic.spread_explain;
        document.getElementById('diag-bullets').innerHTML = data.diagnostic.bullets.map(b => `<li>${b}</li>`).join('');

        renderEquityChart(data);
        if (!document.getElementById('view-filter').classList.contains('hidden')) {
            renderFilterTabCharts(data);
        }

        const traceIdxMap = { greedy_filter: 0, naive_filter: 1, top_n: 2, send_all: 3 };
        document.getElementById('sim-tbody').innerHTML = data.table.map(r => {
            const idx = traceIdxMap[r.label];
            const hoverAttr = idx !== undefined ? `onmouseenter="highlightEquityTrace(${idx})"` : '';
            return `
        <tr ${hoverAttr} class="${r.label === 'greedy_filter' ? 'bg-emerald-50/80 font-semibold' : 'hover:bg-sky-50/70'} cursor-pointer transition">
          <td class="px-4 py-2 font-mono">${r.label}</td>
          <td class="px-3 py-2 text-right">${fmtInt(r.skipped_filter)}</td>
          <td class="px-3 py-2 text-right">${fmtInt(r.dropped_rate)}</td>
          <td class="px-3 py-2 text-right">${fmtInt(r.rej_capital)}</td>
          <td class="px-3 py-2 text-right">${fmtInt(r.filled)}</td>
          <td class="px-3 py-2 text-right">${fmtNum(r.net_per_trade, 2)}</td>
          <td class="px-3 py-2 text-right ${Number(r.net_total) >= 0 ? 'text-emerald-700' : 'text-red-600'}">${Number(r.net_total).toLocaleString()}</td>
          <td class="px-3 py-2 text-right">${fmtNum(r.hit_rate, 1)}%</td>
          <td class="px-4 py-2 text-right text-blue-700">${(Number(r.loss_avoided) >= 0 ? '+' : '') + Number(r.loss_avoided).toLocaleString()}</td>
        </tr>`;
        }).join('');
    } catch (err) {
        if (err && err.name === 'AbortError') return;
        document.getElementById('diag-regime').textContent = 'Request Error';
        document.getElementById('equity-explain-text').textContent =
            `Could not reach ${apiBase()}/api/simulate (${err.message || err}). Ensure Uvicorn is running locally or click Reset.`;
    } finally {
        if (simAbortController === controller) {
            btn.disabled = false;
            btn.textContent = 'Run Simulation';
        }
    }
}

function renderDataCalibrationCharts() {
    Plotly.newPlot('calib-k-chart', [
        { x: ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'], y: [0.70, 1.50, 1.41], name: 'May 2025 (Calm)', type: 'bar', marker: { color: '#2563EB' } },
        { x: ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'], y: [11.80, 16.70, 16.10], name: 'Oct 10, 2025 (Flash Crash)', type: 'bar', marker: { color: '#DC2626' } }
    ], {
        barmode: 'group', margin: { t: 18, r: 15, l: 55, b: 38 }, paper_bgcolor: '#FFFFFF', plot_bgcolor: '#F8FAFC',
        yaxis: { title: 'Slippage Constant k (bps / √s)', gridcolor: '#E2E8F0' },
        legend: { orientation: 'h', y: 1.15 },
        annotations: [{
            x: 'ETHUSDT', y: 16.70, text: '<b>11×–17× Crash Spike</b>', showarrow: true, arrowhead: 2, ax: 0, ay: -25,
            font: { size: 10, color: '#991B1B' }, bgcolor: '#FEF2F2', bordercolor: '#FCA5A5', borderwidth: 1, borderpad: 3
        }]
    }, { responsive: true, displayModeBar: false });

    Plotly.newPlot('calib-ic-chart', [
        { x: ['h = 5 min', 'h = 15 min', 'h = 60 min', 'h = 240 min'], y: [0.18, 0.40, 0.73, -1.83], name: 'Gross Return (bps/trade)', type: 'bar', marker: { color: '#059669' } },
        { x: ['h = 5 min', 'h = 15 min', 'h = 60 min', 'h = 240 min'], y: [-19.82, -19.60, -19.27, -21.83], name: 'Net Return @ 20 bps Fee', type: 'bar', marker: { color: '#DC2626' } }
    ], {
        barmode: 'group', margin: { t: 18, r: 15, l: 55, b: 38 }, paper_bgcolor: '#FFFFFF', plot_bgcolor: '#F8FAFC',
        yaxis: { title: 'Return per Trade (bps)', gridcolor: '#E2E8F0' },
        legend: { orientation: 'h', y: 1.15 },
        annotations: [{
            x: 'h = 60 min', y: -19.27, text: '<b>20 bps Fee Swamps +0.73 bps Edge</b>', showarrow: true, arrowhead: 2, ax: 0, ay: 26,
            font: { size: 10, color: '#991B1B' }, bgcolor: '#FEF2F2', bordercolor: '#FCA5A5', borderwidth: 1, borderpad: 3
        }]
    }, { responsive: true, displayModeBar: false });
}

async function loadPaperResults() {
    try {
        const res = await fetch(apiBase() + '/api/results');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (d.sealed && d.sealed.length) {
            const scens = [...new Set(d.sealed.map(r => r.scenario))];
            const pols = ['send_all', 'top_n', 'greedy_filter'];
            const pColors = { send_all: '#DC2626', top_n: '#D97706', greedy_filter: '#059669' };
            const traces = pols.map(p => ({
                x: scens,
                y: scens.map(s => (d.sealed.find(r => r.scenario === s && r.policy === p) || {}).net_total_mean || 0),
                name: p, type: 'bar', marker: { color: pColors[p] }
            }));
            Plotly.newPlot('paper-chart', traces, {
                barmode: 'group', margin: { t: 22, r: 20, l: 70, b: 45 },
                paper_bgcolor: '#FFFFFF', plot_bgcolor: '#F8FAFC',
                yaxis: { title: 'Mean Net Total (bps)', gridcolor: '#E2E8F0' },
                annotations: [{
                    x: '2_mixture_sweet_spot', y: 136287, text: '<b>+1.87M bps Gain Over Send-All</b>', showarrow: true, arrowhead: 2, ax: 0, ay: -30,
                    font: { size: 10, color: '#065F46' }, bgcolor: '#ECFDF5', bordercolor: '#6EE7B7', borderwidth: 1, borderpad: 4
                }]
            }, { responsive: true, displayModeBar: false });

            document.getElementById('sealed-tbody').innerHTML = d.sealed.map(r => `
        <tr class="${r.policy === 'greedy_filter' ? 'bg-emerald-50/80 font-semibold' : ''}">
          <td class="px-3 py-1.5">${r.scenario}</td><td class="px-2.5 py-1.5 font-mono">${r.policy}</td>
          <td class="px-2.5 py-1.5 text-right">${fmtInt(r.filled_mean)}</td>
          <td class="px-2.5 py-1.5 text-right">${fmtNum(r.net_pt_mean, 1)}</td>
          <td class="px-2.5 py-1.5 text-right">${fmtInt(r.net_total_mean)}</td>
          <td class="px-3 py-1.5 text-right text-blue-700">${fmtInt(r.loss_avoided_mean)}</td>
        </tr>`).join('');
        }
        if (d.sweeps && d.sweeps.length) {
            document.getElementById('sweeps-tbody').innerHTML = d.sweeps.filter(r => ['send_all', 'top_n', 'greedy_filter'].includes(r.policy)).map(r => `
        <tr class="${r.policy === 'greedy_filter' ? 'bg-emerald-50/80 font-semibold' : ''}">
          <td class="px-3 py-1.5">${r.sweep}</td><td class="px-2.5 py-1.5">${r.param}</td><td class="px-2.5 py-1.5 font-mono">${r.policy}</td>
          <td class="px-2.5 py-1.5 text-right">${fmtInt(r.net_total_mean)}</td>
          <td class="px-3 py-1.5 text-right text-blue-700">${fmtInt(r.loss_avoided_mean)}</td>
        </tr>`).join('');
        }
    } catch (e) {
        document.getElementById('sealed-tbody').innerHTML = `<tr><td colspan="6" class="px-3 py-3 text-red-600">Could not load CSV results from ${apiBase()}/api/results (${e.message}).</td></tr>`;
    }
}

async function checkHealth() {
    const badge = document.getElementById('conn-badge');
    const target = apiBase();
    try {
        const res = await fetch(target + '/api/health');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        const maxCoins = Number(data.loaded_coins_count) || 18;
        const maxDays = Math.max(30, Math.floor((Number(data.minutes_per_coin) || 525600) / 1440));
        const coinSlider = document.getElementById('n_coins');
        const daySlider = document.getElementById('days');
        coinSlider.max = String(maxCoins);
        if (Number(coinSlider.value) > maxCoins) coinSlider.value = String(maxCoins);
        daySlider.min = maxDays <= 90 ? '30' : '90';
        daySlider.step = maxDays <= 90 ? '30' : '90';
        daySlider.max = String(maxDays);
        if (Number(daySlider.value) > maxDays) daySlider.value = String(maxDays);
        syncLabels();

        const modeLabels = {
            full_18_coins_24m: '18-Coin Full • 730d',
            cloud_18_coins_6m: '18-Coin Cloud • 180d',
            sample_2_coins_3m: '2-Coin Sample • 90d',
        };
        const modeTag = modeLabels[data.data_mode] || `${maxCoins} Coins`;
        badge.textContent = `Connected (${modeTag})`;
        badge.className = 'px-2.5 py-0.5 text-[11px] font-semibold rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200';
        document.getElementById('health-json').textContent = JSON.stringify(data, null, 2);
        if (data.loaded_coins) {
            document.getElementById('coin-chips').innerHTML = data.loaded_coins.map(c =>
                `<span class="px-2.5 py-1 text-xs font-mono font-semibold rounded-md bg-sky-50 text-blue-900 border border-blue-200">${c}</span>`
            ).join('');
        }
    } catch (e) {
        badge.textContent = `Offline (${e.message || 'Unreachable'})`;
        badge.className = 'px-2.5 py-0.5 text-[11px] font-semibold rounded-full bg-red-50 text-red-700 border border-red-200';
        document.getElementById('health-json').textContent = `Failed to reach ${target}/api/health: ${e.message || e}`;
    }
}

initApiBase();
syncLabels();
checkHealth();
runSim();