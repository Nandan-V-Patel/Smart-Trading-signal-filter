"""
test_ic.py  –  Look-ahead and cutoff tests for ic_analysis.py.

Tests
-----
1. Cutoff guard: load_learn_1m() must not return any row on or after 2025-12-01.
2. Score stability: truncating the DataFrame to the first N rows must not change
   the scores or signal times for those N rows (no look-ahead bias).
3. Forward return no-look-ahead: entry times computed on a truncated DataFrame
   must equal those computed on the full DataFrame for the same rows.
4. Forward return NaN on tradable=False: injecting a non-tradable candle causes
   the corresponding forward return to be NaN (dropped).
5. Cutoff assertion raises: assert_cutoff() must raise if data contains post-cutoff rows.

Usage
-----
  python test_ic.py          # all pass → exit 0
"""

import numpy as np
import pandas as pd

from scipy import stats

from ic_analysis import (
    CUTOFF,
    assert_cutoff,
    load_learn_1m,
    ma_score,
    forward_return_bps,
    daily_ic,
    GRID,
)

COIN     = "BTCUSDT"
TRUNC_N  = 200_000     # rows used for the truncation test

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _ok(name: str) -> None:
    print(f"  PASS  {name}")


def _fail(name: str, msg: str) -> None:
    raise AssertionError(f"FAIL  {name}: {msg}")


# ---------------------------------------------------------------------------
# Test 1 – Cutoff guard
# ---------------------------------------------------------------------------

def test_cutoff_loads_learn_only() -> None:
    df = load_learn_1m(COIN)
    if df["open_time"].max() >= CUTOFF:
        _fail("cutoff_loads_learn_only",
              f"max timestamp {df['open_time'].max()} >= {CUTOFF}")
    _ok("cutoff_loads_learn_only")


# ---------------------------------------------------------------------------
# Test 2 – Score look-ahead
# ---------------------------------------------------------------------------

def test_score_no_lookahead() -> None:
    df_full = load_learn_1m(COIN)
    df_part = df_full.iloc[:TRUNC_N].copy()

    for fast, slow in GRID:
        s_full = ma_score(df_full, fast, slow).iloc[:TRUNC_N]
        s_part = ma_score(df_part, fast, slow)

        # Align on positional index
        s_full_vals = s_full.values
        s_part_vals = s_part.values

        # First `slow` rows are NaN in both (insufficient history) – skip them
        skip = slow
        if not np.allclose(
            np.nan_to_num(s_full_vals[skip:], nan=0.0),
            np.nan_to_num(s_part_vals[skip:], nan=0.0),
            atol=1e-10,
        ):
            _fail("score_no_lookahead",
                  f"({fast},{slow}): scores differ when DataFrame is truncated to {TRUNC_N} rows")
    _ok("score_no_lookahead")


# ---------------------------------------------------------------------------
# Test 3 – Forward return look-ahead
# ---------------------------------------------------------------------------

def test_forward_return_no_lookahead() -> None:
    df_full = load_learn_1m(COIN)

    # Use a window that includes warmup for (50,200) + room for the largest horizon (240).
    # Shared region: rows 0..N_SHARED-1 must give identical results in both slices.
    N_WINDOW = 800   # rows passed to forward_return_bps
    N_SHARED = 400   # rows whose fwd values we compare

    df_window = df_full.iloc[:N_WINDOW].copy().reset_index(drop=True)

    # Build a "full" version that is slightly longer (not the whole 1M-row DF,
    # just big enough to cover exits).  Using the first 2*N_WINDOW rows is enough.
    df_long = df_full.iloc[:2 * N_WINDOW].copy().reset_index(drop=True)

    for delay in [0, 1, 5]:
        for horizon in [5, 15]:
            fwd_window = forward_return_bps(df_window, delay, horizon)
            fwd_long   = forward_return_bps(df_long,   delay, horizon)

            # Shared valid indices (present in both and within N_SHARED)
            shared = fwd_window.index.intersection(fwd_long.index)
            shared = shared[shared < N_SHARED]

            if len(shared) == 0:
                continue

            if not np.allclose(
                fwd_window.loc[shared].values,
                fwd_long.loc[shared].values,
                atol=1e-10,
            ):
                _fail("forward_return_no_lookahead",
                      f"delay={delay} horizon={horizon}: fwd returns differ on shared rows")
    _ok("forward_return_no_lookahead")


# ---------------------------------------------------------------------------
# Test 4 – Non-tradable candle produces NaN
# ---------------------------------------------------------------------------

def test_nontradable_gives_nan() -> None:
    df = load_learn_1m(COIN).iloc[:600].copy()

    # For signal at row i (delay=0, horizon=5):
    #   entry candle = row i+1  (open_time[i] + 1 min)
    #   exit  candle = row i+6  (open_time[i] + 6 min)
    # Mark the entry candle for signal-row 300 as non-tradable:
    # entry for row 300 is row 301.
    target_row = 301
    df.at[target_row, "tradable"] = False   # entry candle for signal at row 300

    fwd = forward_return_bps(df, entry_delay_min=0, horizon_min=5)

    # Row 300 should not appear in the result (entry non-tradable → NaN → dropped)
    if 300 in fwd.index:
        _fail("nontradable_gives_nan",
              "row 300 (non-tradable entry candle at row 301) should have been dropped")
    _ok("nontradable_gives_nan")


# ---------------------------------------------------------------------------
# Test 5 – assert_cutoff raises on bad data
# ---------------------------------------------------------------------------

def test_assert_cutoff_raises() -> None:
    # Build a tiny DataFrame with one row past the cutoff
    bad_ts = CUTOFF + pd.Timedelta(days=1)
    df_bad = pd.DataFrame({
        "open_time": [bad_ts],
        "open":      [1.0],
    })
    raised = False
    try:
        assert_cutoff(df_bad, "test_bad")
    except AssertionError:
        raised = True

    if not raised:
        _fail("assert_cutoff_raises",
              "assert_cutoff() did not raise for a post-cutoff timestamp")
    _ok("assert_cutoff_raises")


def test_daily_ic_matches_spearman() -> None:
    rng = np.random.default_rng(7)
    idx1 = pd.date_range("2024-01-01", periods=50, freq="1min", tz="UTC")
    idx2 = pd.date_range("2024-01-02", periods=20, freq="1min", tz="UTC")  # < 30 pairs -> dropped
    idx = idx1.append(idx2)
    s = pd.Series(rng.normal(size=len(idx)), index=idx)
    f = pd.Series(s.values * 0.4 + rng.normal(scale=0.5, size=len(idx)), index=idx)
    # Introduce ties to verify tie handling
    s.iloc[:5] = 0.0
    dic = daily_ic(s, f)
    expected_rho, _ = stats.spearmanr(s.iloc[:50], f.iloc[:50])
    if len(dic) != 1 or not np.isclose(dic.iloc[0], expected_rho, atol=1e-12):
        _fail("daily_ic_matches_spearman", f"got {dic.to_dict()}, expected {expected_rho}")
    _ok("daily_ic_matches_spearman")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Running tests  (coin={COIN}, trunc_n={TRUNC_N:,})")
    test_cutoff_loads_learn_only()
    test_score_no_lookahead()
    test_forward_return_no_lookahead()
    test_nontradable_gives_nan()
    test_assert_cutoff_raises()
    test_daily_ic_matches_spearman()
    print("\nAll tests passed.")
