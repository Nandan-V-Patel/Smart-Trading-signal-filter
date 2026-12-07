"""
ic_v2.py  -  Unbiased IC and event-return evaluation against calibrated null bands.

Implements three null-calibrated evaluation methods on the LEARN PERIOD ONLY
(strictly before 2025-12-01 UTC):
  - Method A: Pooled non-overlapping time-series Spearman IC (sampled every H min)
  - Method B: Cross-sectional Spearman IC across 18 coins (vol-scaled score)
  - Method C: Mean signed forward return in bps on +1/-1 crossover events,
              compared against the 10 bps round-trip cost hurdle (PLACEHOLDER).

Outputs (written to backend/results/ic_v2/):
  - method_a_ts_ic.csv
  - method_b_xs_ic.csv
  - method_c_event_bps.csv
  - null_distributions.csv
  - method_a_ts_ic.png, method_b_xs_ic.png, method_c_event_bps.png
  - ic_v2_decay.csv (only if any cells pass the null-band + >=5/6 fold gate)

Usage
-----
  python backend/ic_v2.py
  python backend/ic_v2.py --n_null 100 --n_boot 300
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Standing cutoff rule & paths
# ---------------------------------------------------------------------------
CUTOFF = pd.Timestamp("2025-12-01", tz="UTC")
BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data" / "clean"
OUT_DIR = BACKEND_DIR / "results" / "ic_v2"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from null_calibration import (  # noqa: E402
    UNIVERSE,
    VOL_WINDOW,
    _fast_forward_bps,
    _fast_ma_score_and_event,
    _fast_rolling_vol_bps,
    _make_null_arrays,
    assert_cutoff,
    load_learn_1m,
    null_distribution,
)
from signals import GRID  # noqa: E402

LEARN_START = pd.Timestamp("2023-12-01", tz="UTC")
CRASH_START = pd.Timestamp("2025-10-10 20:50", tz="UTC")
CRASH_END = pd.Timestamp("2025-10-10 22:10", tz="UTC")

FOLD_BOUNDARIES = [LEARN_START + pd.DateOffset(months=4 * i) for i in range(7)]
FOLDS = [(FOLD_BOUNDARIES[i], FOLD_BOUNDARIES[i + 1]) for i in range(6)]

HORIZONS = [5, 15, 60, 240]
DELAYS = [0, 1, 2, 5]

COST_HURDLE_BPS = 10.0  # PLACEHOLDER round-trip fee hurdle until official fee docs checked


# ---------------------------------------------------------------------------
# Helpers: week indexing, bootstrap, fold assignment
# ---------------------------------------------------------------------------

def _week_ids(open_times: pd.Series) -> np.ndarray:
    """Integer week index since LEARN_START (0..104) for week-block bootstrap."""
    days = (open_times - LEARN_START).dt.total_seconds().to_numpy() // 86400.0
    return (days // 7.0).astype(np.int32)


def _fold_ids(open_times: pd.Series) -> np.ndarray:
    """Integer fold index 1..6 (0 if outside learn bounds)."""
    fids = np.zeros(len(open_times), dtype=np.int8)
    for fi, (fs, fe) in enumerate(FOLDS, start=1):
        m = ((open_times >= fs) & (open_times < fe)).to_numpy()
        fids[m] = fi
    return fids


def _week_bootstrap_spearman(
    x: np.ndarray,
    y: np.ndarray,
    weeks: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """
    Fast week-block bootstrap 95% CI for Spearman correlation.
    Uses global average ranks aggregated into weekly sufficient statistics,
    which matches re-ranked week bootstrap to O(1/N) while running in <1 ms.
    """
    if len(x) < 30:
        return np.nan, np.nan
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)

    uniq_w, inv = np.unique(weeks, return_inverse=True)
    nw = len(uniq_w)
    if nw < 4:
        return np.nan, np.nan

    n_w = np.bincount(inv, minlength=nw).astype(np.float64)
    sx = np.bincount(inv, weights=rx, minlength=nw)
    sy = np.bincount(inv, weights=ry, minlength=nw)
    sxx = np.bincount(inv, weights=rx * rx, minlength=nw)
    syy = np.bincount(inv, weights=ry * ry, minlength=nw)
    sxy = np.bincount(inv, weights=rx * ry, minlength=nw)

    idx = rng.integers(0, nw, size=(n_boot, nw))
    N = n_w[idx].sum(axis=1)
    SX = sx[idx].sum(axis=1)
    SY = sy[idx].sum(axis=1)
    SXX = sxx[idx].sum(axis=1)
    SYY = syy[idx].sum(axis=1)
    SXY = sxy[idx].sum(axis=1)

    vx = np.maximum(SXX - (SX * SX) / N, 0.0)
    vy = np.maximum(SYY - (SY * SY) / N, 0.0)
    denom = np.sqrt(vx * vy)
    valid = denom > 0
    if valid.sum() < 10:
        return np.nan, np.nan
    rhos = (SXY[valid] - (SX[valid] * SY[valid]) / N[valid]) / denom[valid]
    return float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


def _week_bootstrap_mean(
    vals: np.ndarray,
    weeks: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Exact week-block bootstrap 95% CI for a sample mean."""
    if len(vals) < 10:
        return np.nan, np.nan
    uniq_w, inv = np.unique(weeks, return_inverse=True)
    nw = len(uniq_w)
    if nw < 4:
        return np.nan, np.nan

    n_w = np.bincount(inv, minlength=nw).astype(np.float64)
    s_w = np.bincount(inv, weights=vals, minlength=nw)

    idx = rng.integers(0, nw, size=(n_boot, nw))
    tot_n = n_w[idx].sum(axis=1)
    tot_s = s_w[idx].sum(axis=1)
    valid = tot_n > 0
    if valid.sum() < 10:
        return np.nan, np.nan
    means = tot_s[valid] / tot_n[valid]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _consistent_5_of_6(fold_vals: list[float]) -> bool:
    valid = [v for v in fold_vals if np.isfinite(v)]
    if len(valid) < 5:
        return False
    n_pos = sum(v > 0 for v in valid)
    n_neg = sum(v < 0 for v in valid)
    return max(n_pos, n_neg) >= 5


# ---------------------------------------------------------------------------
# Null distribution calibration across all (setting, horizon) & coins
# ---------------------------------------------------------------------------

def compute_null_distributions(
    coins: list[str],
    n_sims: int = 200,
    seed_base: int = 42,
) -> pd.DataFrame:
    """
    Compute empirical null distributions (random_walk and block_shuffle) for
    Methods A, B, and C in a single shared pass per null kind.
    """
    rows = []

    for kind in ["random_walk", "block_shuffle"]:
        print(f"  Null sims ({kind}, n_sims={n_sims}) for Methods A, B, C ...", flush=True)
        mc_samples = {(coin, f, s, h): [] for coin in coins for f, s in GRID for h in HORIZONS}
        ma_samples = {(f, s, h): [] for f, s in GRID for h in HORIZONS}
        mb_samples = {(f, s, h): [] for f, s in GRID for h in HORIZONS}

        for sim_i in range(n_sims):
            seed = seed_base + sim_i
            coin_z = {(f, s): [] for f, s in GRID}
            coin_f = {h: [] for h in HORIZONS}

            for j, coin in enumerate(coins):
                open_p, close, trad, _ = _make_null_arrays(coin, kind, seed * 100 + j)
                n_len = len(open_p)
                vol = _fast_rolling_vol_bps(close, VOL_WINDOW)

                # Forward returns sampled every H (for Method B, and Method A on BTCUSDT)
                fwds_full = {h: _fast_forward_bps(open_p, trad, 0, h) for h in HORIZONS}
                for h in HORIZONS:
                    coin_f[h].append(fwds_full[h][::h])

                is_rep = (coin == "BTCUSDT")
                for f, s in GRID:
                    score, event = _fast_ma_score_and_event(close, f, s)
                    coin_z[(f, s)].append((score / vol))

                    # Method C: evaluate directly at crossover indices (much faster than full array)
                    ev_idx = np.flatnonzero(event)
                    for h in HORIZONS:
                        e_idx = ev_idx + 1
                        x_idx = ev_idx + 1 + h
                        valid_m = x_idx < n_len
                        e_i = e_idx[valid_m]
                        x_i = x_idx[valid_m]
                        ev_i = ev_idx[valid_m]
                        ok = trad[e_i] & trad[x_i] & (open_p[e_i] > 0)
                        if ok.any():
                            fbps = (open_p[x_i[ok]] / open_p[e_i[ok]] - 1.0) * 1e4
                            signed = event[ev_i[ok]].astype(np.float64) * fbps
                            mc_samples[(coin, f, s, h)].append(float(np.mean(signed)))

                        if is_rep:
                            sc_sub = score[::h]
                            fw_sub = fwds_full[h][::h]
                            g = np.isfinite(sc_sub) & np.isfinite(fw_sub)
                            if g.sum() >= 30:
                                ma_samples[(f, s, h)].append(
                                    float(stats.spearmanr(sc_sub[g], fw_sub[g]).statistic)
                                )

            # Method B cross-sectional IC for this sim
            for h in HORIZONS:
                F = np.column_stack(coin_f[h])
                for f, s in GRID:
                    Z = np.column_stack([arr[::h] for arr in coin_z[(f, s)]])
                    vm = np.isfinite(Z) & np.isfinite(F)
                    nv = vm.sum(axis=1)
                    full = np.where(nv == len(coins))[0]
                    if len(full) > 0:
                        rz = stats.rankdata(Z[full], axis=1)
                        rf = stats.rankdata(F[full], axis=1)
                        rz -= rz.mean(axis=1, keepdims=True)
                        rf -= rf.mean(axis=1, keepdims=True)
                        den = np.sqrt((rz ** 2).sum(axis=1) * (rf ** 2).sum(axis=1))
                        ok = den > 0
                        if ok.sum() > 0:
                            mb_samples[(f, s, h)].append(
                                float(np.mean(((rz * rf).sum(axis=1))[ok] / den[ok]))
                            )

            if (sim_i + 1) % 50 == 0:
                print(f"    {kind}: {sim_i + 1}/{n_sims} sims done", flush=True)

        for f, s in GRID:
            for h in HORIZONS:
                for method_tag, c_label, arr_raw in [
                    ("A", "ALL", ma_samples[(f, s, h)]),
                    ("B", "ALL", mb_samples[(f, s, h)]),
                ] + [("C", coin, mc_samples[(coin, f, s, h)]) for coin in coins]:
                    arr = np.asarray(arr_raw, dtype=np.float64)
                    m_v = float(np.mean(arr))
                    sd_v = float(np.std(arr, ddof=1))
                    se_v = sd_v / np.sqrt(len(arr))
                    rows.append({
                        "method": method_tag,
                        "kind": kind,
                        "coin": c_label,
                        "fast": f,
                        "slow": s,
                        "horizon_min": h,
                        "n_sims": len(arr),
                        "null_mean": m_v,
                        "null_std": sd_v,
                        "null_se": se_v,
                        "null_z": m_v / se_v if se_v > 0 else np.nan,
                        "null_lo_95": float(np.percentile(arr, 2.5)),
                        "null_hi_95": float(np.percentile(arr, 97.5)),
                    })

    return pd.DataFrame(rows)


def _lookup_null_band(
    null_df: pd.DataFrame,
    method: str,
    coin: str,
    fast: int,
    slow: int,
    horizon: int,
) -> tuple[float, float, float]:
    """
    Combine random_walk and block_shuffle 95% null bands conservatively:
      band_lo = min(rw_lo, bs_lo), band_hi = max(rw_hi, bs_hi).
    Returns (null_mean_avg, band_lo, band_hi).
    """
    c_key = coin if method == "C" else "ALL"
    sub = null_df[
        (null_df["method"] == method)
        & (null_df["coin"] == c_key)
        & (null_df["fast"] == fast)
        & (null_df["slow"] == slow)
        & (null_df["horizon_min"] == horizon)
    ]
    return (
        float(sub["null_mean"].mean()),
        float(sub["null_lo_95"].min()),
        float(sub["null_hi_95"].max()),
    )


# ---------------------------------------------------------------------------
# Real-data evaluation: Methods A, B, C
# ---------------------------------------------------------------------------

def evaluate_all_methods(
    coins: list[str],
    null_df: pd.DataFrame,
    n_boot: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Methods A, B, and C on the real learn-period data across the full grid."""
    rng = np.random.default_rng(123)

    rows_a: list[dict] = []
    rows_c: list[dict] = []

    # Cache vol-scaled scores & forward returns across coins for Method B
    # Structure: xs_cache[exc][coin] = (scores_z_dict, fwds_dict, weeks, folds)
    xs_cache: dict[bool, dict[str, dict]] = {False: {}, True: {}}

    print("\nEvaluating Methods A & C per coin (and caching Method B inputs) ...", flush=True)
    for coin in coins:
        df_raw = load_learn_1m(coin)
        assert_cutoff(df_raw, coin)
        print(f"  {coin} max={df_raw['open_time'].max().isoformat()}", end="", flush=True)

        for exc in [False, True]:
            if exc:
                mask = (df_raw["open_time"] >= CRASH_START) & (df_raw["open_time"] < CRASH_END)
                df = df_raw[~mask].reset_index(drop=True)
                assert_cutoff(df, f"{coin}_no_crash")
            else:
                df = df_raw

            open_p = df["open"].to_numpy(dtype=np.float64)
            close = df["close"].to_numpy(dtype=np.float64)
            trad = df["tradable"].to_numpy(dtype=bool)
            weeks = _week_ids(df["open_time"])
            folds = _fold_ids(df["open_time"])

            # Precompute forward returns for all (delay, horizon)
            # Note: on crash-excluded DF, timestamps are not contiguous across crash gap,
            # so use timestamp-based forward return for exact alignment.
            if exc:
                df_idx = df.set_index("open_time")
                ot = df["open_time"]
                fwds = {}
                for d in DELAYS:
                    for h in HORIZONS:
                        e_t = ot + pd.Timedelta(minutes=1 + d)
                        x_t = ot + pd.Timedelta(minutes=1 + d + h)
                        e_op = df_idx["open"].reindex(e_t).to_numpy(dtype=np.float64)
                        x_op = df_idx["open"].reindex(x_t).to_numpy(dtype=np.float64)
                        e_tr = df_idx["tradable"].reindex(e_t).fillna(False).to_numpy(dtype=bool)
                        x_tr = df_idx["tradable"].reindex(x_t).fillna(False).to_numpy(dtype=bool)
                        g = np.isfinite(e_op) & np.isfinite(x_op) & e_tr & x_tr & (e_op > 0)
                        arr = np.full(len(df), np.nan, dtype=np.float64)
                        arr[g] = (x_op[g] / e_op[g] - 1.0) * 1e4
                        fwds[(d, h)] = arr
            else:
                fwds = {
                    (d, h): _fast_forward_bps(open_p, trad, d, h)
                    for d in DELAYS for h in HORIZONS
                }

            vol = _fast_rolling_vol_bps(close, VOL_WINDOW)
            ma_cache = {
                (f, s): _fast_ma_score_and_event(close, f, s)
                for f, s in GRID
            }

            xs_cache[exc][coin] = {
                "open_time": df["open_time"],
                "z_scores": {(f, s): ma_cache[(f, s)][0] / vol for f, s in GRID},
                "fwds": fwds,
                "weeks": weeks,
                "folds": folds,
            }

            for f, s in GRID:
                score, event = ma_cache[(f, s)]
                ev_nz = event != 0

                for h in HORIZONS:
                    for d in DELAYS:
                        fwd = fwds[(d, h)]

                        # --- Method A: non-overlapping every h minutes ---
                        sc_s = score[::h]
                        fw_s = fwd[::h]
                        wk_s = weeks[::h]
                        fd_s = folds[::h]
                        g_a = np.isfinite(sc_s) & np.isfinite(fw_s)

                        if g_a.sum() >= 30:
                            x_a, y_a = sc_s[g_a], fw_s[g_a]
                            w_a, f_a = wk_s[g_a], fd_s[g_a]
                            ic_a = float(stats.spearmanr(x_a, y_a).statistic)
                            ci_lo_a, ci_hi_a = _week_bootstrap_spearman(x_a, y_a, w_a, n_boot, rng)

                            fold_ics_a = []
                            for fi in range(1, 7):
                                mf = f_a == fi
                                if mf.sum() >= 30:
                                    fold_ics_a.append(float(stats.spearmanr(x_a[mf], y_a[mf]).statistic))
                                else:
                                    fold_ics_a.append(np.nan)
                        else:
                            ic_a = ci_lo_a = ci_hi_a = np.nan
                            fold_ics_a = [np.nan] * 6

                        null_m_a, band_lo_a, band_hi_a = _lookup_null_band(null_df, "A", coin, f, s, h)
                        outside_a = bool(np.isfinite(ic_a) and (ic_a < band_lo_a or ic_a > band_hi_a))
                        cons_a = _consistent_5_of_6(fold_ics_a)
                        rows_a.append({
                            "coin": coin, "fast": f, "slow": s,
                            "horizon_min": h, "delay_min": d, "exclude_crash": exc,
                            "n_samples": int(g_a.sum()),
                            "ic": ic_a, "ci_lo_95": ci_lo_a, "ci_hi_95": ci_hi_a,
                            "null_mean": null_m_a, "null_lo_95": band_lo_a, "null_hi_95": band_hi_a,
                            "outside_null_band": outside_a,
                            "consistent_sign": cons_a,
                            "is_real": bool(outside_a and cons_a),
                            **{f"fold{fi}_ic": fold_ics_a[fi - 1] for fi in range(1, 7)},
                        })

                        # --- Method C: +1 / -1 crossover event forward bps ---
                        g_c = ev_nz & np.isfinite(fwd)
                        if g_c.sum() >= 10:
                            ev_g = event[g_c]
                            fw_g = fwd[g_c]
                            w_c = weeks[g_c]
                            f_c = folds[g_c]
                            signed = ev_g.astype(np.float64) * fw_g
                            buy_m = ev_g == 1
                            sell_m = ev_g == -1
                            mean_buy = float(np.mean(fw_g[buy_m])) if buy_m.any() else np.nan
                            mean_sell = float(np.mean(-fw_g[sell_m])) if sell_m.any() else np.nan
                            mean_all = float(np.mean(signed))
                            ci_lo_c, ci_hi_c = _week_bootstrap_mean(signed, w_c, n_boot, rng)

                            fold_bps_c = []
                            for fi in range(1, 7):
                                mf = f_c == fi
                                fold_bps_c.append(float(np.mean(signed[mf])) if mf.sum() >= 5 else np.nan)
                        else:
                            mean_buy = mean_sell = mean_all = ci_lo_c = ci_hi_c = np.nan
                            buy_m = sell_m = np.array([], dtype=bool)
                            fold_bps_c = [np.nan] * 6

                        null_m_c, band_lo_c, band_hi_c = _lookup_null_band(null_df, "C", coin, f, s, h)
                        outside_c = bool(np.isfinite(mean_all) and (mean_all < band_lo_c or mean_all > band_hi_c))
                        cons_c = _consistent_5_of_6(fold_bps_c)
                        rows_c.append({
                            "coin": coin, "fast": f, "slow": s,
                            "horizon_min": h, "delay_min": d, "exclude_crash": exc,
                            "n_buy": int(buy_m.sum()) if g_c.sum() >= 10 else 0,
                            "n_sell": int(sell_m.sum()) if g_c.sum() >= 10 else 0,
                            "n_events": int(g_c.sum()),
                            "mean_bps_buy": mean_buy,
                            "mean_bps_sell_signed": mean_sell,
                            "mean_bps_all": mean_all,
                            "ci_lo_95": ci_lo_c, "ci_hi_95": ci_hi_c,
                            "cost_hurdle_bps": COST_HURDLE_BPS,
                            "cost_hurdle_is_placeholder": True,
                            "net_after_placeholder_bps": (mean_all - COST_HURDLE_BPS) if np.isfinite(mean_all) else np.nan,
                            "null_mean_bps": null_m_c, "null_lo_95_bps": band_lo_c, "null_hi_95_bps": band_hi_c,
                            "outside_null_band": outside_c,
                            "consistent_sign": cons_c,
                            "is_real": bool(outside_c and cons_c),
                            **{f"fold{fi}_bps": fold_bps_c[fi - 1] for fi in range(1, 7)},
                        })
        print(" done", flush=True)

    # --- Method B: cross-sectional IC across the 18 coins ---
    print("\nEvaluating Method B (cross-sectional across 18 coins) ...", flush=True)
    rows_b: list[dict] = []
    for exc in [False, True]:
        # Align timestamps across all 18 coins (they share the exact same 1m grid)
        ref_ot = xs_cache[exc][coins[0]]["open_time"]
        ref_weeks = xs_cache[exc][coins[0]]["weeks"]
        ref_folds = xs_cache[exc][coins[0]]["folds"]

        for f, s in GRID:
            for h in HORIZONS:
                for d in DELAYS:
                    Z = np.column_stack([
                        xs_cache[exc][c]["z_scores"][(f, s)][::h] for c in coins
                    ])
                    F = np.column_stack([
                        xs_cache[exc][c]["fwds"][(d, h)][::h] for c in coins
                    ])
                    w_s = ref_weeks[::h]
                    f_s = ref_folds[::h]

                    vm = np.isfinite(Z) & np.isfinite(F)
                    nv = vm.sum(axis=1)
                    full = np.where(nv == len(coins))[0]
                    partial = np.where((nv >= 10) & (nv < len(coins)))[0]

                    rhos = np.full(len(nv), np.nan, dtype=np.float64)
                    if len(full) > 0:
                        rz = stats.rankdata(Z[full], axis=1)
                        rf = stats.rankdata(F[full], axis=1)
                        rz -= rz.mean(axis=1, keepdims=True)
                        rf -= rf.mean(axis=1, keepdims=True)
                        den = np.sqrt((rz ** 2).sum(axis=1) * (rf ** 2).sum(axis=1))
                        ok = den > 0
                        r_full = np.full(len(full), np.nan)
                        r_full[ok] = ((rz * rf).sum(axis=1))[ok] / den[ok]
                        rhos[full] = r_full
                    for r_idx in partial:
                        m = vm[r_idx]
                        rx = stats.rankdata(Z[r_idx, m])
                        ry = stats.rankdata(F[r_idx, m])
                        rx -= rx.mean()
                        ry -= ry.mean()
                        den = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
                        if den > 0:
                            rhos[r_idx] = np.dot(rx, ry) / den

                    valid = np.isfinite(rhos)
                    if valid.sum() >= 30:
                        r_v = rhos[valid]
                        w_v = w_s[valid]
                        fd_v = f_s[valid]
                        mean_b = float(np.mean(r_v))
                        ci_lo_b, ci_hi_b = _week_bootstrap_mean(r_v, w_v, n_boot, rng)
                        fold_ics_b = [
                            float(np.mean(r_v[fd_v == fi])) if (fd_v == fi).sum() >= 10 else np.nan
                            for fi in range(1, 7)
                        ]
                    else:
                        mean_b = ci_lo_b = ci_hi_b = np.nan
                        fold_ics_b = [np.nan] * 6

                    null_m_b, band_lo_b, band_hi_b = _lookup_null_band(null_df, "B", "ALL", f, s, h)
                    outside_b = bool(np.isfinite(mean_b) and (mean_b < band_lo_b or mean_b > band_hi_b))
                    cons_b = _consistent_5_of_6(fold_ics_b)
                    rows_b.append({
                        "fast": f, "slow": s,
                        "horizon_min": h, "delay_min": d, "exclude_crash": exc,
                        "n_moments": int(valid.sum()),
                        "mean_xs_ic": mean_b, "ci_lo_95": ci_lo_b, "ci_hi_95": ci_hi_b,
                        "null_mean": null_m_b, "null_lo_95": band_lo_b, "null_hi_95": band_hi_b,
                        "outside_null_band": outside_b,
                        "consistent_sign": cons_b,
                        "is_real": bool(outside_b and cons_b),
                        **{f"fold{fi}_ic": fold_ics_b[fi - 1] for fi in range(1, 7)},
                    })

    return pd.DataFrame(rows_a), pd.DataFrame(rows_b), pd.DataFrame(rows_c)


# ---------------------------------------------------------------------------
# Conditional decay fit (only on cells passing null band + >= 5/6 folds)
# ---------------------------------------------------------------------------

def conditional_decay_fit(df_a: pd.DataFrame, out_dir: Path) -> None:
    """
    Redo decay fit IC(delay) = IC0 * exp(-delay / tau) ONLY on (coin, fast, slow, horizon, exclude_crash)
    groups where cells pass the null-band + >=5/6-fold consistency gate.
    If none pass (or no group has all delays passing), state so plainly and do not fit a curve.
    """
    passing = df_a[df_a["is_real"]].copy()
    print(f"\n--- Conditional Decay Fit Check ---")
    print(f"Method A cells passing (outside 95% null band AND >=5/6 folds): {len(passing)} / {len(df_a)}")

    if passing.empty:
        print("No Method A cells passed both the null band and >=5/6-fold gate. Not fitting a decay curve.")
        return

    # Check if pooled across coins for any (fast, slow, exclude_crash) has >= 2 delays where
    # majority of cells pass, OR fit per passing (coin, fast, slow, horizon, exclude_crash) group
    # that has >= 3 passing delays.
    def exp_decay(d, ic0, tau):
        return ic0 * np.exp(-d / tau)

    fit_rows = []
    for (coin, f, s, h, exc), grp in passing.groupby(
        ["coin", "fast", "slow", "horizon_min", "exclude_crash"]
    ):
        if len(grp) < 3:
            continue
        grp = grp.sort_values("delay_min")
        x = grp["delay_min"].to_numpy(dtype=float)
        y = grp["ic"].to_numpy(dtype=float)
        try:
            popt, _ = curve_fit(
                exp_decay, x, y,
                p0=[y[0], 10.0],
                bounds=([-np.inf, 1e-3], [np.inf, 1e4]),
                maxfev=5000,
            )
            sse_exp = float(np.sum((y - exp_decay(x, *popt)) ** 2))
            sse_flat = float(np.sum((y - y.mean()) ** 2))
            fit_rows.append({
                "coin": coin, "fast": f, "slow": s, "horizon_min": h, "exclude_crash": exc,
                "n_delays_passing": len(grp),
                "ic0": float(popt[0]), "tau_min": float(popt[1]),
                "rmse_exp": float(np.sqrt(sse_exp / len(x))),
                "rmse_flat": float(np.sqrt(sse_flat / len(x))),
            })
        except Exception:
            continue

    if not fit_rows:
        print("No (coin, setting, horizon) group had >= 3 delays passing both gates. Not fitting a decay curve.")
        return

    df_fit = pd.DataFrame(fit_rows)
    df_fit.to_csv(out_dir / "ic_v2_decay.csv", index=False)
    print(f"Fitted decay on {len(df_fit)} passing groups; wrote {out_dir / 'ic_v2_decay.csv'}")


# ---------------------------------------------------------------------------
# Plotting (with null band shaded behind real results)
# ---------------------------------------------------------------------------

def make_plots(df_a: pd.DataFrame, df_b: pd.DataFrame, df_c: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) Method A plot
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, h in zip(axes.flatten(), HORIZONS):
        sub_h = df_a[df_a["horizon_min"] == h]
        lo = sub_h["null_lo_95"].iloc[0]
        hi = sub_h["null_hi_95"].iloc[0]
        ax.axhspan(lo, hi, color="lightgray", alpha=0.65, label="95% null band (luck)")
        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")

        for (f, s), grp in sub_h.groupby(["fast", "slow"]):
            for exc, ls in [(False, "-"), (True, "--")]:
                g2 = grp[grp["exclude_crash"] == exc].groupby("delay_min")["ic"].mean()
                lbl = f"({f},{s})" + (" -crash" if exc else "")
                ax.plot(g2.index, g2.values, marker="o", linestyle=ls, label=lbl)

        ax.set_title(f"Horizon = {h} min")
        ax.set_xlabel("Entry delay (min)")
        ax.set_ylabel("Pooled non-overlapping IC")
        ax.set_xticks(DELAYS)
        ax.legend(fontsize=7, ncol=2)

    fig.suptitle("Method A: Pooled Non-Overlapping Time-Series IC vs 95% Null Band (18 coins mean)")
    fig.tight_layout()
    fig.savefig(out_dir / "method_a_ts_ic.png", dpi=150)
    plt.close(fig)

    # 2) Method B plot
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, h in zip(axes.flatten(), HORIZONS):
        sub_h = df_b[df_b["horizon_min"] == h]
        lo = sub_h["null_lo_95"].iloc[0]
        hi = sub_h["null_hi_95"].iloc[0]
        ax.axhspan(lo, hi, color="lightgray", alpha=0.65, label="95% null band (luck)")
        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")

        for (f, s), grp in sub_h.groupby(["fast", "slow"]):
            for exc, ls in [(False, "-"), (True, "--")]:
                g2 = grp[grp["exclude_crash"] == exc].sort_values("delay_min")
                lbl = f"({f},{s})" + (" -crash" if exc else "")
                ax.plot(g2["delay_min"], g2["mean_xs_ic"], marker="s", linestyle=ls, label=lbl)

        ax.set_title(f"Horizon = {h} min")
        ax.set_xlabel("Entry delay (min)")
        ax.set_ylabel("Cross-sectional IC (18 coins)")
        ax.set_xticks(DELAYS)
        ax.legend(fontsize=7, ncol=2)

    fig.suptitle("Method B: Cross-Sectional IC (Vol-Scaled Score) vs 95% Null Band")
    fig.tight_layout()
    fig.savefig(out_dir / "method_b_xs_ic.png", dpi=150)
    plt.close(fig)

    # 3) Method C plot
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for ax, h in zip(axes.flatten(), HORIZONS):
        sub_h = df_c[df_c["horizon_min"] == h]
        lo = sub_h["null_lo_95_bps"].mean()
        hi = sub_h["null_hi_95_bps"].mean()
        ax.axhspan(lo, hi, color="lightgray", alpha=0.65, label="Mean 95% null band")
        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.axhline(COST_HURDLE_BPS, color="crimson", linewidth=1.2, linestyle="--",
                   label=f"Cost hurdle ({COST_HURDLE_BPS:.0f} bps PLACEHOLDER)")

        for (f, s), grp in sub_h.groupby(["fast", "slow"]):
            for exc, ls in [(False, "-"), (True, "--")]:
                g2 = grp[grp["exclude_crash"] == exc].groupby("delay_min")["mean_bps_all"].mean()
                lbl = f"({f},{s})" + (" -crash" if exc else "")
                ax.plot(g2.index, g2.values, marker="^", linestyle=ls, label=lbl)

        ax.set_title(f"Horizon = {h} min")
        ax.set_xlabel("Entry delay (min)")
        ax.set_ylabel("Mean signed event return (bps)")
        ax.set_xticks(DELAYS)
        ax.legend(fontsize=7, ncol=2)

    fig.suptitle("Method C: Event-Direction Mean Return (bps) vs Null Band & 10 bps Cost Hurdle (Placeholder)")
    fig.tight_layout()
    fig.savefig(out_dir / "method_c_event_bps.png", dpi=150)
    plt.close(fig)
    print(f"Saved plots in {out_dir}")


# ---------------------------------------------------------------------------
# Reporting & CLI
# ---------------------------------------------------------------------------

def _report_multiple_testing(name: str, df: pd.DataFrame, val_col: str) -> None:
    n_total = len(df)
    n_out = int(df["outside_null_band"].sum())
    n_real = int(df["is_real"].sum())
    exp_band = round(n_total * 0.05, 1)
    # Under pure symmetric noise, ~5% fall outside 95% band and ~10.9% (7/64) share sign in >=5/6 folds
    exp_joint = round(n_total * 0.05 * (14 / 64), 1)
    print(f"\n[{name}]")
    print(f"  Cells tested                   : {n_total}")
    print(f"  Expected outside 95% null (~5%): {exp_band}")
    print(f"  Actually outside 95% null band : {n_out}")
    print(f"  Expected real by luck (~1.1%)  : {exp_joint}")
    print(f"  Real (outside band & >=5/6)    : {n_real}")
    print(f"  Mean {val_col:<25s}: {df[val_col].mean():+.5f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Unbiased IC evaluation (v2)")
    parser.add_argument("--n_null", type=int, default=200, help="Null simulations per cell")
    parser.add_argument("--n_boot", type=int, default=500, help="Week-block bootstrap replicates")
    parser.add_argument("--skip_gate", action="store_true", help="Skip initial gate print")
    parser.add_argument("--reuse_nulls", action="store_true", help="Reuse existing null_distributions.csv if present")
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Gate check: verify all three methods pass null calibration before running full grid
    if not args.skip_gate:
        print("=== Running Calibration Gate (Methods A, B, C on BTCUSDT/18-coin nulls) ===", flush=True)
        for kind in ["random_walk", "block_shuffle"]:
            for m_key in ["method_a", "method_b", "method_c"]:
                g = null_distribution(m_key, n_sims=min(args.n_null, 100), kind=kind)
                print(f"  [{g['gate']}] {m_key} ({kind}): mean={g['mean']:+.5f}, SE={g['se']:.5f}, z={g['z_score']:+.2f}", flush=True)
                if not g["passed"]:
                    raise RuntimeError(f"Calibration gate failed for {m_key} on {kind}!")

    null_csv_path = OUT_DIR / "null_distributions.csv"
    if args.reuse_nulls and null_csv_path.exists():
        null_df = pd.read_csv(null_csv_path)
        print(f"\n=== Reusing {null_csv_path} ({len(null_df)} rows) ===", flush=True)
    else:
        print("\n=== Computing Full Null Distributions ===", flush=True)
        null_df = compute_null_distributions(UNIVERSE, n_sims=args.n_null)
        null_df.to_csv(null_csv_path, index=False)
        print(f"Wrote {null_csv_path} ({len(null_df)} rows)")

    df_a, df_b, df_c = evaluate_all_methods(UNIVERSE, null_df, n_boot=args.n_boot)

    df_a.to_csv(OUT_DIR / "method_a_ts_ic.csv", index=False)
    df_b.to_csv(OUT_DIR / "method_b_xs_ic.csv", index=False)
    df_c.to_csv(OUT_DIR / "method_c_event_bps.csv", index=False)
    print(f"\nWrote CSVs in {OUT_DIR}:")
    print(f"  method_a_ts_ic.csv     ({len(df_a)} rows)")
    print(f"  method_b_xs_ic.csv     ({len(df_b)} rows)")
    print(f"  method_c_event_bps.csv ({len(df_c)} rows)")

    _report_multiple_testing("Method A (Pooled Non-Overlapping IC)", df_a, "ic")
    _report_multiple_testing("Method B (Cross-Sectional IC)", df_b, "mean_xs_ic")
    _report_multiple_testing("Method C (Event-Direction bps)", df_c, "mean_bps_all")

    print(
        f"\nMethod C vs Cost Hurdle ({COST_HURDLE_BPS:.1f} bps round-trip — PLACEHOLDER until official fee docs checked):"
    )
    print(
        f"  Max mean_bps_all = {df_c['mean_bps_all'].max():+.3f} bps | "
        f"Cells >= {COST_HURDLE_BPS:.1f} bps = {int((df_c['mean_bps_all'] >= COST_HURDLE_BPS).sum())} / {len(df_c)}"
    )

    conditional_decay_fit(df_a, OUT_DIR)
    make_plots(df_a, df_b, df_c, OUT_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()
