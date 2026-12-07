"""
null_calibration.py  -  Null price generators and calibration gate for IC methods.

Generates synthetic "no-skill" price series (random_walk and block_shuffle) on
the LEARN PERIOD ONLY (strictly before 2025-12-01 UTC) and tests whether an IC
method has mean ~ 0 (within 2 standard errors of zero) on those null series.

Usage
-----
  python backend/null_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Standing cutoff rule & paths
# ---------------------------------------------------------------------------
CUTOFF = pd.Timestamp("2025-12-01", tz="UTC")
BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data" / "clean"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from signals import GRID, ma_crossover  # noqa: E402

UNIVERSE = [
    "AAVEUSDT", "ADAUSDT", "AVAXUSDT", "BCHUSDT", "BNBUSDT",
    "BTCUSDT",  "DOGEUSDT", "DOTUSDT", "ETHUSDT", "FILUSDT",
    "LINKUSDT", "LTCUSDT",  "NEARUSDT", "SOLUSDT", "TRXUSDT",
    "UNIUSDT",  "XLMUSDT",  "XRPUSDT",
]

VOL_WINDOW = 240  # causal rolling window (minutes) for Method B vol scaling

_COIN_META_CACHE: dict[str, dict] = {}


def assert_cutoff(df: pd.DataFrame, label: str = "") -> None:
    """Raise if any row is on or after CUTOFF (2025-12-01 UTC)."""
    if len(df) == 0:
        return
    if "open_time" in df.columns:
        mx = df["open_time"].max()
    else:
        mx = df.index.max()
    assert mx < CUTOFF, (
        f"[CUTOFF VIOLATION] {label}: max timestamp {mx} >= {CUTOFF}. "
        "Refusing to use sealed-test data."
    )


def load_learn_1m(coin: str) -> pd.DataFrame:
    """Load 1m candles for *coin*, keeping only rows strictly before CUTOFF."""
    path = DATA_DIR / f"{coin}_1m.parquet"
    df = pd.read_parquet(path, columns=["open_time", "open", "close", "tradable"])
    if df["open_time"].dt.tz is None:
        df["open_time"] = df["open_time"].dt.tz_localize("UTC")
    df = df[df["open_time"] < CUTOFF].copy()
    assert_cutoff(df, coin)
    assert len(df) > 0, f"No learn-period rows for {coin}"
    assert df["open_time"].iloc[-1] < CUTOFF
    return df.reset_index(drop=True)


def _get_coin_meta(coin: str) -> dict:
    """Cache real coin metadata and demeaned daily simple-return blocks."""
    if coin in _COIN_META_CACHE:
        return _COIN_META_CACHE[coin]

    df = load_learn_1m(coin)
    close = df["close"].to_numpy(dtype=np.float64)
    sr = np.zeros(len(close), dtype=np.float64)
    sr[1:] = close[1:] / close[:-1] - 1.0
    sigma = float(sr[1:].std())

    dates = df["open_time"].dt.date.to_numpy()
    _, starts = np.unique(dates, return_index=True)
    ends = np.append(starts[1:], len(dates))
    day_blocks = [sr[a:b] - sr[a:b].mean() for a, b in zip(starts, ends)]
    uniform_days = all(len(b) == 1440 for b in day_blocks)
    blocks_2d = np.vstack(day_blocks) if uniform_days else None

    meta = {
        "open_time": df["open_time"],
        "tradable": df["tradable"],
        "dates": dates,
        "c0": float(close[0]),
        "o0": float(df["open"].iloc[0]),
        "n": len(df),
        "sigma": sigma,
        "day_blocks": day_blocks,
        "blocks_2d": blocks_2d,
    }
    _COIN_META_CACHE[coin] = meta
    return meta


def _make_null_arrays(coin: str, kind: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Fast array-level null price generator (returns open, close, tradable, meta)."""
    meta = _get_coin_meta(coin)
    rng = np.random.default_rng(seed)

    if kind == "random_walk":
        r = rng.normal(0.0, meta["sigma"], meta["n"])
        r[0] = 0.0
        r = np.clip(r, -0.95, 5.0)
    elif kind == "block_shuffle":
        blocks_2d = meta["blocks_2d"]
        if blocks_2d is not None:
            n_days, day_len = blocks_2d.shape
            perm = rng.permutation(n_days)
            col_idx = rng.integers(0, day_len, size=(n_days, day_len))
            r = blocks_2d[perm[:, None], col_idx].ravel()
        else:
            blocks = meta["day_blocks"]
            perm = rng.permutation(len(blocks))
            r = np.concatenate([
                rng.choice(blocks[i], size=len(blocks[i]), replace=True) for i in perm
            ])
        r[0] = 0.0
        r = np.clip(r, -0.95, 5.0)
    else:
        raise ValueError(f"Unknown null kind: {kind!r}")

    close = meta["c0"] * np.cumprod(1.0 + r)
    open_p = np.empty_like(close)
    open_p[0] = meta["o0"]
    open_p[1:] = close[:-1]
    trad = meta["tradable"].to_numpy(dtype=bool)
    return open_p, close, trad, meta


def make_null_prices(coin: str, kind: str, seed: int) -> pd.DataFrame:
    """
    Generate synthetic null 1m candles for *coin* on the learn period only.

    kind:
      - "random_walk": i.i.d. Gaussian minute returns matching coin volatility.
      - "block_shuffle": 1-day blocks of real 1m returns permuted across days
        and resampled (demeaned per day) within each 1-day block, preserving
        daily volatility clustering and fat tails while destroying past-future links.
    """
    open_p, close, _, meta = _make_null_arrays(coin, kind, seed)
    out = pd.DataFrame({
        "open_time": meta["open_time"].copy(),
        "open": open_p,
        "close": close,
        "tradable": meta["tradable"].copy(),
    })
    assert_cutoff(out, f"null_{kind}_{coin}")
    return out


# ---------------------------------------------------------------------------
# Fast vectorized evaluators matching signals.py and ic_v2.py definitions
# ---------------------------------------------------------------------------

def _fast_ma_score_and_event(close: np.ndarray, fast: int, slow: int):
    """Exact NumPy equivalent of signals.ma_crossover(df, fast, slow)."""
    cs = np.empty(len(close) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(close, out=cs[1:])

    sma_f = np.full(len(close), np.nan, dtype=np.float64)
    sma_s = np.full(len(close), np.nan, dtype=np.float64)
    sma_f[fast - 1:] = (cs[fast:] - cs[:-fast]) / fast
    sma_s[slow - 1:] = (cs[slow:] - cs[:-slow]) / slow

    score = (sma_f - sma_s) / sma_s * 1e4
    side = np.sign(score)
    prev = np.empty_like(side)
    prev[0] = np.nan
    prev[1:] = side[:-1]

    event = np.zeros(len(close), dtype=np.int8)
    event[(side > 0) & (prev <= 0)] = 1
    event[(side < 0) & (prev >= 0)] = -1
    return score, event


def _fast_rolling_vol_bps(close: np.ndarray, window: int = VOL_WINDOW) -> np.ndarray:
    """Causal rolling std of 1m simple returns in bps (exact ddof=1 via cumsum)."""
    n = len(close)
    ret = np.zeros(n, dtype=np.float64)
    ret[1:] = (close[1:] / close[:-1] - 1.0) * 1e4

    # ret[0] is placeholder; valid returns start at index 1, so rolling window
    # of size `window` is valid starting at index `window`.
    cs1 = np.empty(n + 1, dtype=np.float64)
    cs2 = np.empty(n + 1, dtype=np.float64)
    cs1[0] = 0.0
    cs2[0] = 0.0
    np.cumsum(ret, out=cs1[1:])
    np.cumsum(ret * ret, out=cs2[1:])

    vol = np.full(n, np.nan, dtype=np.float64)
    s1 = cs1[window + 1:] - cs1[1:n - window + 1]
    s2 = cs2[window + 1:] - cs2[1:n - window + 1]
    var = np.maximum((s2 - (s1 * s1) / window) / (window - 1), 0.0)
    v = np.sqrt(var)
    v[v <= 0] = np.nan
    vol[window:] = v
    return vol


def _fast_forward_bps(
    open_p: np.ndarray,
    tradable: np.ndarray,
    delay: int,
    horizon: int,
) -> np.ndarray:
    """Exact index-aligned forward return in bps for a regular 1m grid."""
    n = len(open_p)
    e_shift = 1 + delay
    x_shift = 1 + delay + horizon
    fwd = np.full(n, np.nan, dtype=np.float64)
    valid_len = n - x_shift
    if valid_len <= 0:
        return fwd

    e_op = open_p[e_shift:e_shift + valid_len]
    x_op = open_p[x_shift:x_shift + valid_len]
    e_tr = tradable[e_shift:e_shift + valid_len]
    x_tr = tradable[x_shift:x_shift + valid_len]
    good = e_tr & x_tr & np.isfinite(e_op) & np.isfinite(x_op) & (e_op > 0)

    out_slice = np.full(valid_len, np.nan, dtype=np.float64)
    out_slice[good] = (x_op[good] / e_op[good] - 1.0) * 1e4
    fwd[:valid_len] = out_slice
    return fwd


def _eval_old_daily_arrays(open_p: np.ndarray, close: np.ndarray, trad: np.ndarray,
                           dates: np.ndarray, fast: int, slow: int,
                           delay: int, horizon: int) -> float:
    score, _ = _fast_ma_score_and_event(close, fast, slow)
    fwd = _fast_forward_bps(open_p, trad, delay, horizon)
    valid = np.isfinite(score) & np.isfinite(fwd)
    s_arr = score[valid]
    f_arr = fwd[valid]
    d_arr = dates[valid]

    _, starts = np.unique(d_arr, return_index=True)
    ends = np.append(starts[1:], len(d_arr))
    rankdata = stats.rankdata
    ics = []
    for a, b in zip(starts, ends):
        if b - a < 30:
            continue
        rx = rankdata(s_arr[a:b])
        ry = rankdata(f_arr[a:b])
        rx -= rx.mean()
        ry -= ry.mean()
        denom = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
        if denom > 0:
            ics.append(float(np.dot(rx, ry) / denom))
    return float(np.mean(ics)) if ics else np.nan


def _eval_method_a_arrays(open_p: np.ndarray, close: np.ndarray, trad: np.ndarray,
                          fast: int, slow: int, delay: int, horizon: int) -> float:
    score, _ = _fast_ma_score_and_event(close, fast, slow)
    fwd = _fast_forward_bps(open_p, trad, delay, horizon)
    s_sub = score[::horizon]
    f_sub = fwd[::horizon]
    good = np.isfinite(s_sub) & np.isfinite(f_sub)
    if good.sum() < 30:
        return np.nan
    return float(stats.spearmanr(s_sub[good], f_sub[good]).statistic)


def _eval_method_b_arrays(arrays_by_coin: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                          fast: int, slow: int, delay: int, horizon: int,
                          min_coins: int = 10) -> float:
    z_cols, f_cols = [], []
    for open_p, close, trad in arrays_by_coin:
        score, _ = _fast_ma_score_and_event(close, fast, slow)
        vol = _fast_rolling_vol_bps(close, VOL_WINDOW)
        fwd = _fast_forward_bps(open_p, trad, delay, horizon)
        z_cols.append((score / vol)[::horizon])
        f_cols.append(fwd[::horizon])

    Z = np.column_stack(z_cols)
    F = np.column_stack(f_cols)
    valid_mask = np.isfinite(Z) & np.isfinite(F)
    n_valid = valid_mask.sum(axis=1)
    n_coins = len(arrays_by_coin)

    full_rows = np.where(n_valid == n_coins)[0]
    partial_rows = np.where((n_valid >= min_coins) & (n_valid < n_coins))[0]

    rhos = []
    if len(full_rows) > 0:
        rz = stats.rankdata(Z[full_rows], axis=1)
        rf = stats.rankdata(F[full_rows], axis=1)
        rz -= rz.mean(axis=1, keepdims=True)
        rf -= rf.mean(axis=1, keepdims=True)
        num = (rz * rf).sum(axis=1)
        den = np.sqrt((rz ** 2).sum(axis=1) * (rf ** 2).sum(axis=1))
        ok = den > 0
        rhos.append(num[ok] / den[ok])

    if len(partial_rows) > 0:
        p_rhos = []
        for r_idx in partial_rows:
            m = valid_mask[r_idx]
            rx = stats.rankdata(Z[r_idx, m])
            ry = stats.rankdata(F[r_idx, m])
            rx -= rx.mean()
            ry -= ry.mean()
            den = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
            if den > 0:
                p_rhos.append(np.dot(rx, ry) / den)
        if p_rhos:
            rhos.append(np.array(p_rhos, dtype=np.float64))

    if not rhos:
        return np.nan
    all_rhos = np.concatenate(rhos)
    return float(np.mean(all_rhos)) if len(all_rhos) > 0 else np.nan


def _eval_method_c_arrays(open_p: np.ndarray, close: np.ndarray, trad: np.ndarray,
                          fast: int, slow: int, delay: int, horizon: int) -> float:
    _, event = _fast_ma_score_and_event(close, fast, slow)
    fwd = _fast_forward_bps(open_p, trad, delay, horizon)
    ev_mask = (event != 0) & np.isfinite(fwd)
    if ev_mask.sum() == 0:
        return np.nan
    return float(np.mean(event[ev_mask].astype(np.float64) * fwd[ev_mask]))


def eval_old_daily_ic(df: pd.DataFrame, fast: int = 10, slow: int = 30,
                      delay: int = 0, horizon: int = 60) -> float:
    """Old biased day-by-day Spearman IC (mean over UTC days with >= 30 pairs)."""
    return _eval_old_daily_arrays(
        df["open"].to_numpy(dtype=np.float64),
        df["close"].to_numpy(dtype=np.float64),
        df["tradable"].to_numpy(dtype=bool),
        df["open_time"].dt.date.to_numpy(),
        fast, slow, delay, horizon,
    )


def eval_method_a(df: pd.DataFrame, fast: int = 10, slow: int = 30,
                  delay: int = 0, horizon: int = 60) -> float:
    """Method A: pooled non-overlapping Spearman IC sampled every horizon_min minutes."""
    return _eval_method_a_arrays(
        df["open"].to_numpy(dtype=np.float64),
        df["close"].to_numpy(dtype=np.float64),
        df["tradable"].to_numpy(dtype=bool),
        fast, slow, delay, horizon,
    )


def eval_method_b(dfs_by_coin: dict[str, pd.DataFrame], fast: int = 10, slow: int = 30,
                  delay: int = 0, horizon: int = 60, min_coins: int = 10) -> float:
    """
    Method B: cross-sectional Spearman IC across coins at non-overlapping moments
    (every horizon_min minutes), using causal volatility-scaled MA scores.
    """
    coins = sorted(dfs_by_coin.keys())
    arrs = [
        (
            dfs_by_coin[c]["open"].to_numpy(dtype=np.float64),
            dfs_by_coin[c]["close"].to_numpy(dtype=np.float64),
            dfs_by_coin[c]["tradable"].to_numpy(dtype=bool),
        )
        for c in coins
    ]
    return _eval_method_b_arrays(arrs, fast, slow, delay, horizon, min_coins=min_coins)


def eval_method_c(df: pd.DataFrame, fast: int = 10, slow: int = 30,
                  delay: int = 0, horizon: int = 60) -> float:
    """Method C: mean signed forward return in bps on +1/-1 crossover events."""
    return _eval_method_c_arrays(
        df["open"].to_numpy(dtype=np.float64),
        df["close"].to_numpy(dtype=np.float64),
        df["tradable"].to_numpy(dtype=bool),
        fast, slow, delay, horizon,
    )


def null_distribution(
    method: str | Callable,
    n_sims: int = 200,
    kind: str = "random_walk",
    coin: str = "BTCUSDT",
    coins: list[str] | None = None,
    fast: int = 10,
    slow: int = 30,
    delay: int = 0,
    horizon: int = 60,
    seed_base: int = 42,
) -> dict:
    """
    Run *method* on *n_sims* null price simulations and return summary statistics
    plus the acceptance gate verdict: PASS iff |mean| <= 2 * se.

    *method* may be a callable taking (df) or one of
    {"old_daily", "method_a", "method_b", "method_c"}.
    """
    if coins is None:
        coins = UNIVERSE

    vals = []
    for i in range(n_sims):
        seed = seed_base + i
        if method == "method_b":
            arrs = [_make_null_arrays(c, kind, seed * 100 + j)[:3] for j, c in enumerate(coins)]
            v = _eval_method_b_arrays(arrs, fast=fast, slow=slow, delay=delay, horizon=horizon)
        elif method == "old_daily":
            open_p, close, trad, meta = _make_null_arrays(coin, kind, seed)
            v = _eval_old_daily_arrays(open_p, close, trad, meta["dates"], fast, slow, delay, horizon)
        elif method == "method_a":
            open_p, close, trad, _ = _make_null_arrays(coin, kind, seed)
            v = _eval_method_a_arrays(open_p, close, trad, fast, slow, delay, horizon)
        elif method == "method_c":
            open_p, close, trad, _ = _make_null_arrays(coin, kind, seed)
            v = _eval_method_c_arrays(open_p, close, trad, fast, slow, delay, horizon)
        elif callable(method):
            df = make_null_prices(coin, kind, seed)
            v = float(method(df))
        else:
            raise ValueError(f"Unknown method: {method!r}")
        if np.isfinite(v):
            vals.append(v)

    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    se = float(std / np.sqrt(n))
    z = float(mean / se) if se > 0 else np.nan
    lo = float(np.percentile(arr, 2.5))
    hi = float(np.percentile(arr, 97.5))
    passed = bool(np.isfinite(z) and abs(mean) <= 2.0 * se)

    return {
        "method": str(method),
        "kind": kind,
        "n_sims": n,
        "mean": mean,
        "std": std,
        "se": se,
        "z_score": z,
        "null_lo_95": lo,
        "null_hi_95": hi,
        "gate": "PASS" if passed else "FAIL",
        "passed": passed,
        "samples": arr,
    }


def run_calibration_gate(n_sims: int = 200) -> list[dict]:
    """Run all 4 methods through both null generators and print PASS/FAIL table."""
    methods = [
        ("old_daily", "Old Day-by-Day IC (BTCUSDT, MA 10/30, H=60)"),
        ("method_a",  "Method A: Pooled Non-Overlapping IC (BTCUSDT, MA 10/30, H=60)"),
        ("method_b",  "Method B: Cross-Sectional IC (18 coins, MA 10/30, H=60)"),
        ("method_c",  "Method C: Event-Direction Mean bps (BTCUSDT, MA 10/30, H=60)"),
    ]
    results = []
    print(f"Null Calibration Gate  (n_sims={n_sims}, cutoff={CUTOFF.date()})", flush=True)
    print("Rule: PASS iff |null_mean| <= 2 * SE\n", flush=True)

    for kind in ["random_walk", "block_shuffle"]:
        print(f"--- Null type: {kind} ---", flush=True)
        for key, label in methods:
            res = null_distribution(
                key, n_sims=n_sims, kind=kind,
                coin="BTCUSDT", coins=UNIVERSE,
                fast=10, slow=30, delay=0, horizon=60,
            )
            results.append({k: v for k, v in res.items() if k != "samples"})
            unit = "bps" if key == "method_c" else "IC"
            print(
                f"  [{res['gate']}] {label}\n"
                f"         mean={res['mean']:+.5f} {unit}  std={res['std']:.5f}  "
                f"SE={res['se']:.5f}  z={res['z_score']:+.2f}  "
                f"95% band=[{res['null_lo_95']:+.5f}, {res['null_hi_95']:+.5f}]",
                flush=True,
            )
        print(flush=True)
    return results


if __name__ == "__main__":
    run_calibration_gate(n_sims=200)
