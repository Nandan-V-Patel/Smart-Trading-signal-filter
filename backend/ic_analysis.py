"""
ic_analysis.py  –  Information-Coefficient analysis of the MA crossover score.

Measures whether the MA score predicts forward returns at several entry delays and
holding horizons.  Uses the LEARN PERIOD ONLY (strictly before 2025-12-01 UTC).

Usage
-----
  python ic_analysis.py                    # full grid, all 18 coins
  python ic_analysis.py --coin BTCUSDT --quick   # single coin, quick sanity table
  python ic_analysis.py --shuffle          # shuffle scores across days (should give ~0 IC)

Outputs
-------
  results/ic/ic_summary.csv       – 864 rows (18 coins × 3 settings × 4 horizons × 4 delays)
  results/ic/ic_folds.csv         – long-form breakdown across 6 folds and crash flag
  results/ic/ic_daily_pooled.csv  – daily pooled ICs for bootstrap decay fit
  results/ic/plots/ic_vs_delay.png
  results/ic/plots/ic_by_fold.png
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CUTOFF = pd.Timestamp("2025-12-01", tz="UTC")   # sealed-test boundary — never cross
CRASH_START = pd.Timestamp("2025-10-10 20:50", tz="UTC")
CRASH_END   = pd.Timestamp("2025-10-10 22:10", tz="UTC")

LEARN_START = pd.Timestamp("2023-12-01", tz="UTC")
LEARN_END   = CUTOFF   # exclusive

# Walk-forward: 6 consecutive folds of 4 months each
FOLD_BOUNDARIES = [
    LEARN_START + pd.DateOffset(months=4 * i) for i in range(7)
]
FOLDS = [(FOLD_BOUNDARIES[i], FOLD_BOUNDARIES[i + 1]) for i in range(6)]

GRID       = [(10, 30), (20, 60), (50, 200)]
HORIZONS   = [5, 15, 60, 240]   # minutes
DELAYS     = [0, 1, 2, 5]       # minutes

UNIVERSE = [
    "AAVEUSDT", "ADAUSDT", "AVAXUSDT", "BCHUSDT", "BNBUSDT",
    "BTCUSDT",  "DOGEUSDT", "DOTUSDT", "ETHUSDT", "FILUSDT",
    "LINKUSDT", "LTCUSDT",  "NEARUSDT", "SOLUSDT", "TRXUSDT",
    "UNIUSDT",  "XLMUSDT",  "XRPUSDT",
]   # 18 coins – ETC and ATOM excluded per PROJECT_MAP

MIN_DAY_PAIRS = 30   # minimum valid (score, fwd) pairs for a day's IC to count

DATA_DIR   = Path("data/clean")
OUT_DIR    = Path("results/ic")
PLOT_DIR   = OUT_DIR / "plots"
OUT_CSV    = OUT_DIR / "ic_summary.csv"
FOLDS_CSV  = OUT_DIR / "ic_folds.csv"
POOLED_CSV = OUT_DIR / "ic_daily_pooled.csv"

# ---------------------------------------------------------------------------
# Cutoff guard  (re-used in every script, per PROJECT_MAP standing rule)
# ---------------------------------------------------------------------------

def assert_cutoff(df: pd.DataFrame, label: str = "") -> None:
    """Raise if any row is on or after CUTOFF.  Call after every load/filter."""
    if len(df) == 0:
        return
    col = "open_time" if "open_time" in df.columns else df.index.name
    if col == "open_time":
        mx = df["open_time"].max()
    else:
        mx = df.index.max()
    assert mx < CUTOFF, (
        f"[CUTOFF VIOLATION] {label}: max timestamp {mx} >= {CUTOFF}. "
        "Refusing to use sealed-test data."
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_learn_1m(coin: str) -> pd.DataFrame:
    """Load 1m candles for *coin*, keep only rows strictly before CUTOFF."""
    path = DATA_DIR / f"{coin}_1m.parquet"
    df = pd.read_parquet(path, columns=["open_time", "open", "close", "tradable"])

    # Ensure open_time is timezone-aware UTC
    if df["open_time"].dt.tz is None:
        df["open_time"] = df["open_time"].dt.tz_localize("UTC")

    df = df[df["open_time"] < CUTOFF].copy()
    assert_cutoff(df, coin)   # belt-and-suspenders

    # Must have data
    assert len(df) > 0, f"No learn-period rows for {coin}"
    # Last row must be strictly before cutoff
    assert df["open_time"].iloc[-1] < CUTOFF, (
        f"{coin}: last timestamp {df['open_time'].iloc[-1]} is not before {CUTOFF}"
    )
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Signal computation  (identical logic to signals.py, no changes)
# ---------------------------------------------------------------------------

def ma_score(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    """
    MA crossover score in bps.  Uses data up to the close of each candle only
    (rolling window is causal by construction).  Identical to signals.py.
    """
    close = df["close"]
    sma_f = close.rolling(fast).mean()
    sma_s = close.rolling(slow).mean()
    return (sma_f - sma_s) / sma_s * 1e4


# ---------------------------------------------------------------------------
# Forward return computation
# ---------------------------------------------------------------------------

def forward_return_bps(
    df: pd.DataFrame,
    entry_delay_min: int,
    horizon_min: int,
) -> pd.Series:
    """
    Forward return in bps for each candle row in *df*.

    Signal time = open_time + 1 min  (candle close is known at that point).
    Entry candle = the row whose open_time == signal_time + entry_delay_min.
    Exit  candle = the row whose open_time == entry_time + horizon_min.

    Entry price  = open of the entry candle.
    Exit  price  = open of the exit candle.

    Rules:
      – If the entry or exit timestamp is missing from *df* (e.g. rows were
        removed by crash-window exclusion) → NaN, dropped.
      – If the entry or exit candle has tradable == False → NaN, dropped.
      – NaN rows are dropped before returning.

    Returns a Series indexed like df (but NaN rows removed).

    Implementation: index df on open_time for O(1) reindexing, then compute
    all entry and exit prices in one vectorised step.
    """
    df_idx = df.set_index("open_time")
    ot     = df["open_time"]

    entry_td = pd.Timedelta(minutes=1 + entry_delay_min)
    exit_td  = pd.Timedelta(minutes=1 + entry_delay_min + horizon_min)

    entry_times = ot + entry_td
    exit_times  = ot + exit_td

    # Reindex to get prices and tradable flags at entry/exit times.
    # Pass the Series (not .values) to preserve timezone-aware dtype.
    entry_open = df_idx["open"].reindex(entry_times).values
    exit_open  = df_idx["open"].reindex(exit_times).values
    entry_tr   = df_idx["tradable"].reindex(entry_times).fillna(False).values
    exit_tr    = df_idx["tradable"].reindex(exit_times).fillna(False).values

    good = (
        np.isfinite(entry_open) & np.isfinite(exit_open)
        & (entry_tr == True) & (exit_tr == True)
        & (entry_open > 0)
    )

    fwd = np.full(len(df), np.nan)
    fwd[good] = (exit_open[good] / entry_open[good] - 1.0) * 1e4

    out = pd.Series(fwd, index=df.index, name="fwd_bps")
    return out.dropna()


# ---------------------------------------------------------------------------
# Daily IC
# ---------------------------------------------------------------------------

def daily_ic(
    score: pd.Series,
    fwd: pd.Series,
    dates: pd.Series | None = None,
) -> pd.Series:
    """
    Spearman rank correlation of *score* vs *fwd*, computed per UTC day.

    *dates* must be aligned with *score* and *fwd* (same index), or if None,
    derived from a DatetimeIndex. Days with fewer than MIN_DAY_PAIRS valid
    pairs are dropped.

    Returns a Series indexed by date (date object), values = Spearman rho.
    """
    if dates is None:
        if isinstance(score.index, pd.DatetimeIndex):
            dates = pd.Series(score.index.date, index=score.index)
        else:
            raise ValueError("dates must be provided when score index is not DatetimeIndex")

    valid = score.notna() & fwd.notna()
    s_arr = score.to_numpy(dtype=np.float64)[valid.to_numpy()]
    f_arr = fwd.to_numpy(dtype=np.float64)[valid.to_numpy()]
    d_arr = dates.to_numpy()[valid.to_numpy()]

    if len(s_arr) == 0:
        return pd.Series(dtype=float, name="daily_ic")

    # Sort once by date so each day is a contiguous slice (fast numpy Spearman)
    order = np.argsort(d_arr, kind="mergesort")
    s_arr = s_arr[order]
    f_arr = f_arr[order]
    d_arr = d_arr[order]

    uniq_days, start_idx = np.unique(d_arr, return_index=True)
    end_idx = np.append(start_idx[1:], len(d_arr))

    rankdata = stats.rankdata
    ics = {}
    for day, a, b in zip(uniq_days, start_idx, end_idx):
        n = b - a
        if n < MIN_DAY_PAIRS:
            continue
        sx = s_arr[a:b]
        fx = f_arr[a:b]
        rx = rankdata(sx)
        ry = rankdata(fx)
        rx -= rx.mean()
        ry -= ry.mean()
        denom = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
        if denom > 0:
            rho = float(np.dot(rx, ry) / denom)
            if np.isfinite(rho):
                ics[day] = rho

    return pd.Series(ics, name="daily_ic")


# ---------------------------------------------------------------------------
# IC summary stats
# ---------------------------------------------------------------------------

def summarise_ic(daily_ics: pd.Series) -> dict:
    """
    Summarise a series of per-day ICs.

    Block structure: neighbouring minutes overlap, so minutes are NOT
    independent observations.  The natural block is the trading day.
    All statistics below treat DAYS (not minutes) as the sample unit.

    Returns
    -------
    dict with keys: mean_ic, std_ic, ir, pct_positive, t_stat, n_days
    """
    if len(daily_ics) < 2:
        return {
            "mean_ic": np.nan, "std_ic": np.nan, "ir": np.nan,
            "pct_positive": np.nan, "t_stat": np.nan, "n_days": len(daily_ics),
        }
    mean = daily_ics.mean()
    std  = daily_ics.std(ddof=1)
    ir   = mean / std if std > 0 else np.nan
    t    = mean / (std / np.sqrt(len(daily_ics)))
    pct_pos = (daily_ics > 0).mean()

    return {
        "mean_ic":     mean,
        "std_ic":      std,
        "ir":          ir,
        "pct_positive": pct_pos,
        "t_stat":      t,
        "n_days":      len(daily_ics),
    }


# ---------------------------------------------------------------------------
# Single combination runner
# ---------------------------------------------------------------------------

def _shuffle_scores_across_days(
    score_a: pd.Series,
    open_times: pd.Series,
    rng: np.random.Generator,
) -> pd.Series:
    """
    Shuffle scores randomly across days by permuting whole-day score maps
    keyed by minute-of-day (handles unequal day lengths cleanly).
    """
    dates_a = open_times.dt.date.to_numpy()
    tod_a   = (open_times.dt.hour * 60 + open_times.dt.minute).to_numpy()
    vals_a  = score_a.to_numpy()

    uniq_days = np.unique(dates_a)
    perm_days = rng.permutation(uniq_days)

    day_maps = {}
    order = np.argsort(dates_a, kind="mergesort")
    d_sorted = dates_a[order]
    t_sorted = tod_a[order]
    v_sorted = vals_a[order]
    u_d, starts = np.unique(d_sorted, return_index=True)
    ends = np.append(starts[1:], len(d_sorted))
    for d, a, b in zip(u_d, starts, ends):
        day_maps[d] = dict(zip(t_sorted[a:b], v_sorted[a:b]))

    day_remap = dict(zip(uniq_days, perm_days))
    out = np.empty(len(vals_a), dtype=np.float64)
    for i, (d, t) in enumerate(zip(dates_a, tod_a)):
        out[i] = day_maps[day_remap[d]].get(t, np.nan)

    return pd.Series(out, index=score_a.index)


def _summarise_from_daily_ics(
    coin: str,
    fast: int,
    slow: int,
    horizon: int,
    delay: int,
    exclude_crash: bool,
    dic_all: pd.Series,
) -> list[dict]:
    """
    Build the 'all' row and 6 fold rows from a single precomputed daily_ic Series.
    """
    base_row = {
        "coin":          coin,
        "fast":          fast,
        "slow":          slow,
        "horizon_min":   horizon,
        "delay_min":     delay,
        "exclude_crash": exclude_crash,
    }

    rows = []
    summary = summarise_ic(dic_all)
    rows.append({**base_row, "fold": "all", **summary})

    fold_means = []
    dic_dates = pd.Index(dic_all.index)
    for fi, (fs, fe) in enumerate(FOLDS, start=1):
        fs_d, fe_d = fs.date(), fe.date()
        mask_f = (dic_dates >= fs_d) & (dic_dates < fe_d)
        dic_f = dic_all.iloc[mask_f]
        if len(dic_f) == 0:
            rows.append({**base_row, "fold": f"fold{fi}",
                         "mean_ic": np.nan, "std_ic": np.nan, "ir": np.nan,
                         "pct_positive": np.nan, "t_stat": np.nan, "n_days": 0})
            fold_means.append(np.nan)
        else:
            summ_f = summarise_ic(dic_f)
            rows.append({**base_row, "fold": f"fold{fi}", **summ_f})
            fold_means.append(summ_f["mean_ic"])

    valid_means = [m for m in fold_means if np.isfinite(m)]
    n_positive  = sum(m > 0 for m in valid_means)
    n_negative  = sum(m < 0 for m in valid_means)
    consistent  = max(n_positive, n_negative) >= 5 if len(valid_means) >= 5 else False
    rows[0]["consistent_sign"] = consistent

    return rows


# ---------------------------------------------------------------------------
# Main grid runner
# ---------------------------------------------------------------------------

def run_ic_grid(
    coins: list[str] | None = None,
    quick: bool = False,
    shuffle: bool = False,
    return_daily_pooled: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loop over coins, MA settings, horizons, and entry delays.

    quick=True  → single coin (BTCUSDT), one setting, reduced to test quickly.
    shuffle=True → randomise scores across days to validate the null distribution.

    Returns the long-form summary DataFrame (and optionally pooled daily ICs).
    """
    if coins is None:
        coins = UNIVERSE
    rng = np.random.default_rng(42) if shuffle else None

    all_rows: list[dict] = []
    # Accumulate daily IC sums/counts across coins & horizons for each (fast, slow, delay, exc, date)
    pooled_acc: dict[tuple[int, int, int, bool], dict] = {}

    settings = GRID if not quick else [(10, 30)]
    horizons = HORIZONS if not quick else [5, 60]
    delays   = DELAYS   if not quick else [0, 1]

    for coin in coins:
        print(f"  {coin} ...", end="", flush=True)
        df_learn = load_learn_1m(coin)
        # Print max timestamp used (required by acceptance check)
        print(f" max={df_learn['open_time'].max().isoformat()}", end="", flush=True)

        for exc in [False, True]:
            if exc:
                mask = (df_learn["open_time"] >= CRASH_START) & (df_learn["open_time"] < CRASH_END)
                df_w = df_learn[~mask].reset_index(drop=True)
                assert_cutoff(df_w, f"{coin} post-crash-exclusion")
            else:
                df_w = df_learn

            dates_col = df_w["open_time"].dt.date

            # Cache scores and forward returns per (coin, exclude_crash)
            scores_cache = {(f, s): ma_score(df_w, f, s) for f, s in settings}
            fwds_cache   = {(d, h): forward_return_bps(df_w, d, h) for d in delays for h in horizons}

            for fast, slow in settings:
                score = scores_cache[(fast, slow)]
                for horizon in horizons:
                    for delay in delays:
                        fwd = fwds_cache[(delay, horizon)]
                        idx = score.index.intersection(fwd.index)
                        score_a = score.loc[idx]
                        fwd_a   = fwd.loc[idx]
                        if shuffle and rng is not None:
                            score_a = _shuffle_scores_across_days(
                                score_a, df_w["open_time"].loc[idx], rng
                            )
                        dic_all = daily_ic(score_a, fwd_a, dates_col.loc[idx])
                        rows = _summarise_from_daily_ics(
                            coin, fast, slow, horizon, delay, exc, dic_all
                        )
                        all_rows.extend(rows)

                        if return_daily_pooled and len(dic_all) > 0:
                            key = (fast, slow, delay, exc)
                            bucket = pooled_acc.setdefault(key, {})
                            for d, val in dic_all.items():
                                if d in bucket:
                                    bucket[d][0] += val
                                    bucket[d][1] += 1
                                else:
                                    bucket[d] = [val, 1]
        print(" done")

    df_out = pd.DataFrame(all_rows)
    if not return_daily_pooled:
        return df_out

    pooled_rows = []
    for (fast, slow, delay, exc), day_dict in pooled_acc.items():
        for d, (tot, cnt) in sorted(day_dict.items()):
            pooled_rows.append({
                "fast": fast,
                "slow": slow,
                "delay_min": delay,
                "exclude_crash": exc,
                "date": d,
                "pooled_ic": tot / cnt,
                "n_obs": cnt,
            })
    return df_out, pd.DataFrame(pooled_rows)


# ---------------------------------------------------------------------------
# Multiple-testing report
# ---------------------------------------------------------------------------

def multiple_testing_report(df_summary: pd.DataFrame) -> None:
    """
    Print a brief multiple-testing summary to stdout.

    Grid size (full run): 18 coins × 3 settings × 4 horizons × 4 delays × 2 (crash/no-crash)
    = 1 728 "all" rows.  At α=0.05, ~87 cells would pass |t|>2 purely by chance.

    The flag `consistent_sign` (≥5 of 6 folds with same sign) is a stricter filter.
    """
    all_rows = df_summary[df_summary["fold"] == "all"].copy()
    n_total  = len(all_rows)
    n_sig    = (all_rows["t_stat"].abs() > 2).sum()
    expected_by_chance = round(n_total * 0.05)

    n_consistent = int(all_rows["consistent_sign"].fillna(False).astype(bool).sum())
    print("\n--- Multiple-testing summary ---")
    print(f"Total 'all-period' cells         : {n_total}")
    print(f"Cells with |t| > 2               : {n_sig}")
    print(f"Expected by chance alone (~5%)   : {expected_by_chance}")
    print(f"Cells also consistent (≥5/6 folds): {n_consistent}")
    print("NOTE: days (not minutes) are the sample; neighbouring minutes share data "
          "so minute-level statistics would overstate precision.")


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _setting_label(fast: int, slow: int) -> str:
    return f"({fast},{slow})"


def plot_ic_vs_delay(df_summary: pd.DataFrame, out_path: Path) -> None:
    """
    For each MA setting, plot mean IC vs entry delay, pooled over all coins.
    Two panels: include crash / exclude crash.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_rows = df_summary[df_summary["fold"] == "all"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    for ax, exc in zip(axes, [False, True]):
        sub = all_rows[all_rows["exclude_crash"] == exc]
        for fast, slow in GRID:
            grp = (
                sub[(sub["fast"] == fast) & (sub["slow"] == slow)]
                .groupby("delay_min")["mean_ic"]
                .mean()
            )
            ax.plot(grp.index, grp.values, marker="o",
                    label=_setting_label(fast, slow))

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Entry delay (minutes)")
        ax.set_ylabel("Mean daily IC (Spearman ρ)")
        crash_label = "excluding crash" if exc else "including crash"
        ax.set_title(f"IC vs Entry Delay\n({crash_label})")
        ax.legend(title="MA setting")
        ax.set_xticks(DELAYS)

    fig.suptitle(
        "Mean IC pooled over 18 coins and all horizons\n"
        "Sample unit = day; neighbouring minutes share data so minute-level SE would be biased"
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_ic_by_fold(df_summary: pd.DataFrame, out_path: Path) -> None:
    """
    For each MA setting and each horizon, plot mean IC across the 6 folds.
    One panel per horizon, pooled over coins.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fold_rows = df_summary[df_summary["fold"].str.startswith("fold")].copy()
    fold_rows["fold_num"] = fold_rows["fold"].str.replace("fold", "").astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=False)
    axes_flat = axes.flatten()

    for ax, horizon in zip(axes_flat, HORIZONS):
        for fast, slow in GRID:
            for exc, ls in [(False, "-"), (True, "--")]:
                sub = fold_rows[
                    (fold_rows["fast"] == fast)
                    & (fold_rows["slow"] == slow)
                    & (fold_rows["horizon_min"] == horizon)
                    & (fold_rows["exclude_crash"] == exc)
                    & (fold_rows["delay_min"] == 0)   # delay=0 for fold plot
                ]
                grp = sub.groupby("fold_num")["mean_ic"].mean()
                label = f"{_setting_label(fast, slow)}" + (" –crash" if exc else "")
                ax.plot(grp.index, grp.values, marker="s", linestyle=ls, label=label)

        ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
        ax.set_title(f"Horizon {horizon} min")
        ax.set_xlabel("Fold")
        ax.set_ylabel("Mean daily IC")
        ax.set_xticks(range(1, 7))
        ax.legend(fontsize=7, ncol=2)

    fold_dates = [f"{fs.strftime('%b %Y')}–{fe.strftime('%b %Y')}"
                  for fs, fe in FOLDS]
    fold_str   = "\n".join(f"  Fold {i+1}: {d}" for i, d in enumerate(fold_dates))
    fig.suptitle(
        f"Mean IC per fold (delay=0 min, pooled over coins)\n{fold_str}",
        fontsize=10,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_quick_table(df: pd.DataFrame, coin: str) -> None:
    """Print a compact IC table for --quick mode."""
    all_rows = df[(df["fold"] == "all") & (df["coin"] == coin)
                  & (df["exclude_crash"] == False)].copy()
    if all_rows.empty:
        print("No rows found.")
        return

    pivot = all_rows.pivot_table(
        index=["fast", "slow", "delay_min"],
        columns="horizon_min",
        values="mean_ic",
    ).round(4)
    pivot.index.names = ["fast", "slow", "delay"]
    print(f"\nMean daily IC for {coin}  (include crash, full learn period)")
    print("Columns = horizon (min); rows = (fast, slow, delay)")
    print(pivot.to_string())

    pivot_t = all_rows.pivot_table(
        index=["fast", "slow", "delay_min"],
        columns="horizon_min",
        values="t_stat",
    ).round(2)
    pivot_t.index.names = ["fast", "slow", "delay"]
    print(f"\nt-statistic (days as sample unit)")
    print(pivot_t.to_string())


def build_wide_summary(df_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse long-form rows into exactly 1 row per (coin, fast, slow, horizon_min, delay_min),
    i.e. 18 × 3 × 4 × 4 = 864 rows for the full run, keeping both include-crash and
    exclude-crash metrics side by side.
    """
    keys = ["coin", "fast", "slow", "horizon_min", "delay_min"]
    stat_cols = ["mean_ic", "std_ic", "ir", "pct_positive", "t_stat", "n_days", "consistent_sign"]

    inc = df_summary[(df_summary["fold"] == "all") & (~df_summary["exclude_crash"])][keys + stat_cols].copy()
    exc = df_summary[(df_summary["fold"] == "all") & (df_summary["exclude_crash"])][keys + stat_cols].copy()
    exc = exc.rename(columns={c: f"{c}_no_crash" for c in stat_cols})

    wide = inc.merge(exc, on=keys, how="outer")
    return wide.sort_values(keys).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MA-score IC analysis")
    parser.add_argument("--coin",    default=None, help="Single coin to analyse")
    parser.add_argument("--quick",   action="store_true",
                        help="One coin, one setting – runs in <1 min for a sanity check")
    parser.add_argument("--shuffle", action="store_true",
                        help="Shuffle scores across days (null-distribution check)")
    args = parser.parse_args(argv)

    coins = [args.coin] if args.coin else UNIVERSE
    if args.quick and not args.coin:
        coins = ["BTCUSDT"]

    print(f"Running IC grid  coins={coins}  quick={args.quick}  shuffle={args.shuffle}")
    print(f"Learn period: {LEARN_START.date()} – {LEARN_END.date()} (exclusive)")
    print(f"Folds: {len(FOLDS)} × 4-month blocks")
    print(f"Grid : {len(GRID)} settings × {len(HORIZONS)} horizons × {len(DELAYS)} delays")

    df_summary, df_pooled = run_ic_grid(
        coins=coins, quick=args.quick, shuffle=args.shuffle, return_daily_pooled=True
    )

    if not args.quick:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        wide = build_wide_summary(df_summary)
        print(f"\nic_summary rows: {len(wide)}  "
              f"(expected {len(coins)} × {len(GRID)} × {len(HORIZONS)} × {len(DELAYS)} = "
              f"{len(coins) * len(GRID) * len(HORIZONS) * len(DELAYS)})")

        if not args.shuffle:
            wide.to_csv(OUT_CSV, index=False)
            df_summary.to_csv(FOLDS_CSV, index=False)
            df_pooled.to_csv(POOLED_CSV, index=False)
            print(f"Wrote {OUT_CSV}, {FOLDS_CSV}, and {POOLED_CSV}")
        else:
            all_inc = df_summary[(df_summary["fold"] == "all") & (~df_summary["exclude_crash"])]
            print(f"\n[SHUFFLE SANITY CHECK] Mean IC across cells: {all_inc['mean_ic'].mean():.6f} "
                  f"(expected ~0.0), max |mean_ic|={all_inc['mean_ic'].abs().max():.6f}")

        multiple_testing_report(df_summary)

        if not args.shuffle:
            PLOT_DIR.mkdir(parents=True, exist_ok=True)
            print("\nGenerating plots ...")
            plot_ic_vs_delay(df_summary, PLOT_DIR / "ic_vs_delay.png")
            plot_ic_by_fold(df_summary,  PLOT_DIR / "ic_by_fold.png")

    else:
        coin = coins[0]
        _build_quick_table(df_summary, coin)
        expected = 1 * len([5, 60]) * len([0, 1]) * 2
        print(f"\n(quick mode: {len(df_summary[df_summary['fold']=='all'])} "
              f"'all' rows generated, {expected} expected)")

    print("\nDone.")


if __name__ == "__main__":
    main()
