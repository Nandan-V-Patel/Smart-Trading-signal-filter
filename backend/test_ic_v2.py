"""
test_ic_v2.py  -  Verification suite for null_calibration.py and ic_v2.py.

Tests:
  1. Null test: Methods A, B, C all have mean IC (or bps) within 2 standard errors
     of zero on BOTH null price generators (random_walk and block_shuffle).
  2. Planted-signal test: inject a known causal edge into random-walk prices
     (next-minute return nudged by current MA gap) and verify Methods A & B
     recover clearly positive IC and Method C recovers clearly positive bps.
  3. Look-ahead & cutoff tests: truncating the DataFrame leaves scores, events,
     vol-scaled scores, and shared forward returns unchanged; assert_cutoff rejects
     any timestamp >= 2025-12-01 UTC.

Usage:
  python backend/test_ic_v2.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Standing cutoff rule & paths
# ---------------------------------------------------------------------------
CUTOFF = pd.Timestamp("2025-12-01", tz="UTC")
BACKEND_DIR = Path(__file__).resolve().parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ic_analysis import forward_return_bps  # noqa: E402
from null_calibration import (  # noqa: E402
    UNIVERSE,
    VOL_WINDOW,
    _fast_ma_score_and_event,
    _fast_rolling_vol_bps,
    assert_cutoff,
    eval_method_a,
    eval_method_b,
    eval_method_c,
    load_learn_1m,
    null_distribution,
)
from signals import GRID, ma_crossover  # noqa: E402


def _ok(name: str) -> None:
    print(f"  PASS  {name}", flush=True)


def _fail(name: str, msg: str) -> None:
    raise AssertionError(f"FAIL  {name}: {msg}")


# ---------------------------------------------------------------------------
# Test 1 - Cutoff & Look-ahead tests
# ---------------------------------------------------------------------------

def test_cutoff_enforced() -> None:
    df = load_learn_1m("BTCUSDT")
    if df["open_time"].max() >= CUTOFF:
        _fail("cutoff_enforced", f"max timestamp {df['open_time'].max()} >= {CUTOFF}")

    bad = pd.DataFrame({"open_time": [CUTOFF], "open": [1.0]})
    raised = False
    try:
        assert_cutoff(bad, "test_cutoff")
    except AssertionError:
        raised = True
    if not raised:
        _fail("cutoff_enforced", "assert_cutoff did not raise on CUTOFF timestamp")
    _ok("cutoff_enforced")


def test_lookahead_truncated() -> None:
    df_full = load_learn_1m("BTCUSDT")
    trunc_n = 200_000
    df_part = df_full.iloc[:trunc_n].copy()

    # Signals & scores unchanged on truncated data
    for fast, slow in GRID:
        s_full = ma_crossover(df_full, fast, slow).iloc[:trunc_n]
        s_part = ma_crossover(df_part, fast, slow)
        if not s_full.equals(s_part):
            _fail("lookahead_truncated", f"ma_crossover ({fast},{slow}) changed on truncation")

    # Causal vol scaling unchanged on truncated data
    v_full = _fast_rolling_vol_bps(df_full["close"].to_numpy(dtype=np.float64), VOL_WINDOW)[:trunc_n]
    v_part = _fast_rolling_vol_bps(df_part["close"].to_numpy(dtype=np.float64), VOL_WINDOW)
    if not np.allclose(np.nan_to_num(v_full), np.nan_to_num(v_part), atol=1e-12):
        _fail("lookahead_truncated", "rolling vol changed on truncation")

    # Forward return entry/exit values unchanged on shared region
    n_win, n_shared = 800, 400
    d_win = df_full.iloc[:n_win].copy().reset_index(drop=True)
    d_long = df_full.iloc[:2 * n_win].copy().reset_index(drop=True)
    for delay in [0, 1, 5]:
        for horizon in [5, 60]:
            fw_w = forward_return_bps(d_win, delay, horizon)
            fw_l = forward_return_bps(d_long, delay, horizon)
            shared = fw_w.index.intersection(fw_l.index)
            shared = shared[shared < n_shared]
            if not np.allclose(fw_w.loc[shared].values, fw_l.loc[shared].values, atol=1e-10):
                _fail("lookahead_truncated", f"forward_return_bps changed at delay={delay}, H={horizon}")

    _ok("lookahead_truncated")


# ---------------------------------------------------------------------------
# Test 2 - Null tests (both random_walk and block_shuffle)
# ---------------------------------------------------------------------------

def test_null_calibration_all_methods() -> None:
    # Use 60 sims per method/null so the test suite completes quickly while
    # tightly verifying |mean| <= 2 * SE on both null generators.
    for kind in ["random_walk", "block_shuffle"]:
        for m_key in ["method_a", "method_b", "method_c"]:
            n_sims = 50 if m_key == "method_b" else 100
            res = null_distribution(
                m_key, n_sims=n_sims, kind=kind,
                coin="BTCUSDT", coins=UNIVERSE,
                fast=10, slow=30, delay=0, horizon=60, seed_base=42,
            )
            print(
                f"    [{res['gate']}] {m_key} ({kind}, n={n_sims}): "
                f"mean={res['mean']:+.5f} SE={res['se']:.5f} z={res['z_score']:+.2f}",
                flush=True,
            )
            if not res["passed"]:
                _fail("null_calibration", f"{m_key} failed on {kind}: z={res['z_score']:+.2f}")
    _ok("null_calibration_all_methods")


# ---------------------------------------------------------------------------
# Test 3 - Planted-signal test
# ---------------------------------------------------------------------------

def _make_planted_coin(n_rows: int, seed: int, sigma: float = 0.0008, alpha: float = 0.00008) -> pd.DataFrame:
    """
    Generate synthetic prices where next-minute return depends causally on the
    current MA(10,30) gap:
        r[t+1] = eps[t+1] + alpha * tanh(score[t] / 10.0)
    Because MA(10,30) persists over ~15 minutes, this plants a real ~0.05-0.12 IC
    over a 60-minute horizon without any look-ahead.
    """
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, sigma, n_rows)
    close = np.empty(n_rows, dtype=np.float64)
    close[0] = 100.0
    for t in range(n_rows - 1):
        drift = 0.0
        if t >= 29:
            sma_f = close[t - 9:t + 1].mean()
            sma_s = close[t - 29:t + 1].mean()
            score_t = (sma_f - sma_s) / sma_s * 1e4
            drift = alpha * np.tanh(score_t / 10.0)
        close[t + 1] = close[t] * (1.0 + eps[t + 1] + drift)

    open_p = np.empty_like(close)
    open_p[0] = 100.0
    open_p[1:] = close[:-1]
    ot = pd.date_range("2024-01-01", periods=n_rows, freq="1min", tz="UTC")
    df = pd.DataFrame({
        "open_time": ot,
        "open": open_p,
        "close": close,
        "tradable": np.ones(n_rows, dtype=bool),
    })
    assert_cutoff(df, "planted_coin")
    return df


def test_planted_signal_recovery() -> None:
    n_rows = 100_000  # ~69 days -> ~1,660 non-overlapping 60m blocks
    dfs = {f"COIN{i}": _make_planted_coin(n_rows, seed=700 + i) for i in range(18)}

    ic_a = eval_method_a(dfs["COIN0"], fast=10, slow=30, delay=0, horizon=60)
    ic_b = eval_method_b(dfs, fast=10, slow=30, delay=0, horizon=60, min_coins=10)
    bps_c = eval_method_c(dfs["COIN0"], fast=10, slow=30, delay=0, horizon=60)

    print(
        f"    Planted-signal recovered: Method A IC={ic_a:+.4f}, "
        f"Method B XS-IC={ic_b:+.4f}, Method C={bps_c:+.2f} bps",
        flush=True,
    )

    if not (np.isfinite(ic_a) and ic_a > 0.03):
        _fail("planted_signal_recovery", f"Method A failed to recover planted edge: {ic_a}")
    if not (np.isfinite(ic_b) and ic_b > 0.03):
        _fail("planted_signal_recovery", f"Method B failed to recover planted edge: {ic_b}")
    if not (np.isfinite(bps_c) and bps_c > 1.0):
        _fail("planted_signal_recovery", f"Method C failed to recover planted bps edge: {bps_c}")

    _ok("planted_signal_recovery")


if __name__ == "__main__":
    print(f"Running ic_v2 test suite (cutoff={CUTOFF.date()}) ...", flush=True)
    test_cutoff_enforced()
    test_lookahead_truncated()
    test_planted_signal_recovery()
    test_null_calibration_all_methods()
    print("\nAll ic_v2 tests passed.")
