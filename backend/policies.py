"""Baselines, walk-forward edge calibration, and naive/greedy signal filters (Step 5a)."""
import heapq
import numpy as np
from scipy.stats import norm
from broker import Signals, run_broker, FILLED


def plant_mixture_edge(sig, active_prob=0.20, edge_bps=35.0, rho=0.70, seed=1):
    """Test-only mixture overlay: a fraction `active_prob` of signals carry `edge_bps`,
    positively correlated with visible `strength`; the rest carry 0 edge."""
    rng = np.random.default_rng(seed)
    n = len(sig)
    if n == 0:
        return sig
    z_str = norm.ppf((np.argsort(np.argsort(sig.strength)) + 0.5) / n)
    latent = rho * z_str + np.sqrt(max(0.0, 1.0 - rho ** 2)) * rng.standard_normal(n)
    cutoff = np.quantile(latent, 1.0 - active_prob)
    e = np.where(latent >= cutoff, float(edge_bps), 0.0)
    return Signals(sig.coin, sig.idx, sig.side, sig.strength, e, sig.sid, sig.n_all)


def _window_ids(sig, window_sec):
    return np.floor((sig.idx + 1) * 60.0 / float(window_sec)).astype(np.int64)


def _window_cap(cfg):
    if cfg.rate_limit <= 0:
        return 10 ** 9
    return max(1, cfg.rate_limit // cfg.orders_per_trade)


def policy_send_all(sig, cfg):
    return sig


def policy_first_n(sig, cfg):
    """Baseline: keep the first N arriving signals in each fixed rate window."""
    if len(sig) == 0 or cfg.rate_limit <= 0:
        return sig
    cap = _window_cap(cfg)
    w = _window_ids(sig, cfg.rate_window_sec)
    starts = np.flatnonzero(np.r_[True, w[1:] != w[:-1]])
    first = np.repeat(starts, np.diff(np.r_[starts, len(w)]))
    return sig.take((np.arange(len(w)) - first) < cap)


def policy_top_n(sig, cfg):
    """Baseline: keep top N signals by raw visible strength per fixed rate window."""
    if len(sig) == 0 or cfg.rate_limit <= 0:
        return sig
    cap = _window_cap(cfg)
    w = _window_ids(sig, cfg.rate_window_sec)
    order = np.lexsort((-sig.strength, w))
    w_ord = w[order]
    starts = np.flatnonzero(np.r_[True, w_ord[1:] != w_ord[:-1]])
    first = np.repeat(starts, np.diff(np.r_[starts, len(w_ord)]))
    keep = np.zeros(len(sig), dtype=bool)
    keep[order[(np.arange(len(w_ord)) - first) < cap]] = True
    return sig.take(keep)


def fit_edge_model(train_sig, train_mkt, cfg, n_bins=10):
    """Calibrate expected gross edge (bps) from visible strength on EARLIER data only.
    Runs broker with zero fee/rate/capital friction so observed gross reflects signal skill."""
    if len(train_sig) == 0:
        return dict(edges=np.array([np.inf]), means=np.array([0.0]))
    cal_cfg = cfg.with_(fee_rt_bps=0.0, rate_limit=0, max_open=0, one_per_coin=False)
    res = run_broker(train_sig, train_mkt, cal_cfg)
    f = res["status"] == FILLED
    if f.sum() < n_bins * 5:
        mu = float(np.nanmean(res["gross"][f])) if f.any() else 0.0
        return dict(edges=np.array([np.inf]), means=np.array([mu]))
    st, gr = train_sig.strength[f], res["gross"][f]
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(st, qs[1:-1])
    bins = np.digitize(st, edges)
    means = np.array([float(gr[bins == b].mean()) if np.any(bins == b) else 0.0 for b in range(n_bins)])
    means = np.maximum.accumulate(means)  # enforce monotone non-decreasing skill with strength
    return dict(edges=edges, means=means)


def predict_gross_bps(strength, model):
    bins = np.digitize(strength, model["edges"])
    return model["means"][bins]


def expected_net_score(sig, cfg, model, lam=0.5):
    """Paper Eq. (4): v_i = mu_i - c - lam * k * sqrt(delta_i)."""
    mu_hat = predict_gross_bps(sig.strength, model)
    delta_sec = max(0.0, cfg.delay_base_sec + cfg.jitter_median_sec)
    risk_pen = lam * cfg.k_bps_sqrt_s * np.sqrt(delta_sec)
    return mu_hat - cfg.fee_rt_bps - risk_pen


def policy_naive_filter(sig, cfg, model, hurdle_bps=0.0, lam=0.5):
    """Filter: keep signals clearing hurdle_bps, then take top N by strength per window."""
    if len(sig) == 0:
        return sig
    v = expected_net_score(sig, cfg, model, lam=lam)
    elig = sig.take(v > hurdle_bps)
    return policy_top_n(elig, cfg)


def policy_greedy_filter(sig, cfg, model, hurdle_bps=0.0, lam=0.5):
    """Filter: rank eligible signals (v_i > hurdle) by net score per window while
    respecting both the per-window order cap and simulated open capital / per-coin limits."""
    if len(sig) == 0:
        return sig
    v = expected_net_score(sig, cfg, model, lam=lam)
    elig_idx = np.flatnonzero(v > hurdle_bps)
    if len(elig_idx) == 0:
        return sig.take(np.zeros(len(sig), dtype=bool))
    cap = _window_cap(cfg)
    w_all = _window_ids(sig, cfg.rate_window_sec)
    order = elig_idx[np.lexsort((-v[elig_idx], w_all[elig_idx]))]
    keep = np.zeros(len(sig), dtype=bool)
    heap, open_n, busy = [], 0, {}
    cur_w, used_w = -1, 0
    h = cfg.hold_min
    for i in order.tolist():
        w = int(w_all[i])
        if w != cur_w:
            cur_w, used_w = w, 0
        if used_w >= cap:
            continue
        ent_est = int(sig.idx[i]) + 1
        while heap and heap[0][0] <= ent_est:
            _, cc = heapq.heappop(heap)
            open_n -= 1
            busy[cc] = False
        c = int(sig.coin[i])
        if (cfg.one_per_coin and busy.get(c, False)) or (cfg.max_open > 0 and open_n >= cfg.max_open):
            continue
        keep[i] = True
        used_w += 1
        if cfg.one_per_coin or cfg.max_open > 0:
            heapq.heappush(heap, (ent_est + h, c))
            open_n += 1
            busy[c] = True
    return sig.take(keep)