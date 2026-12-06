"""
ic_decay_fit.py  –  Fit IC(delay) ≈ IC0 · exp(−delay / τ) for each MA setting,
pooled over all 18 coins.

Works on minute-level entry delays {0, 1, 2, 5}.  Uses the learn period only
(strictly before 2025-12-01 UTC).

Outputs
-------
  results/ic/ic_decay.csv           – τ, CI, IC0, flat-line IC, AIC comparison, per setting
  results/ic/plots/ic_decay_fit.png – fitted curves with bootstrap bands

Usage
-----
  python ic_decay_fit.py
  python ic_decay_fit.py --n_boot 200   # faster bootstrap
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy import stats

# ---------------------------------------------------------------------------
# Cutoff guard  (identical to ic_analysis.py – standing project rule)
# ---------------------------------------------------------------------------
CUTOFF = pd.Timestamp("2025-12-01", tz="UTC")


def assert_cutoff(df: pd.DataFrame, label: str = "") -> None:
    if len(df) == 0:
        return
    col = "open_time" if "open_time" in df.columns else df.index.name
    if col == "open_time":
        mx = df["open_time"].max()
    else:
        mx = df.index.max()
    assert mx < CUTOFF, (
        f"[CUTOFF VIOLATION] {label}: max timestamp {mx} >= {CUTOFF}."
    )


# ---------------------------------------------------------------------------
# Constants (must match ic_analysis.py)
# ---------------------------------------------------------------------------
DELAYS   = np.array([0, 1, 2, 5], dtype=float)
GRID     = [(10, 30), (20, 60), (50, 200)]

OUT_DIR    = Path("results/ic")
OUT_CSV    = OUT_DIR / "ic_decay.csv"
PLOT_DIR   = OUT_DIR / "plots"
IC_CSV     = OUT_DIR / "ic_summary.csv"
POOLED_CSV = OUT_DIR / "ic_daily_pooled.csv"

N_BOOT_DEFAULT = 500
TAU_MAX = 1e4


# ---------------------------------------------------------------------------
# Exponential and flat-line models
# ---------------------------------------------------------------------------

def exp_decay(delay: np.ndarray, ic0: float, tau: float) -> np.ndarray:
    """IC(delay) = IC0 * exp(−delay / τ).  τ > 0."""
    return ic0 * np.exp(-delay / tau)


def flat_line(delay: np.ndarray, ic0: float) -> np.ndarray:
    return np.full_like(delay, ic0, dtype=float)


def _sse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sum((y_true - y_pred) ** 2))


def _aic(sse: float, n: int, k: int) -> float:
    """AIC = n·ln(SSE/n) + 2k  (Gaussian likelihood approximation)."""
    if sse <= 0 or n <= k:
        return np.nan
    return n * np.log(sse / n) + 2 * k


# ---------------------------------------------------------------------------
# Bootstrap helpers
# ---------------------------------------------------------------------------

def _bootstrap_tau(
    daily_ic_by_delay: dict[int, pd.Series],
    ic0_init: float,
    tau_init: float,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Resample days with replacement (block bootstrap) and refit τ for each resample.
    Returns array of τ estimates, length = n_boot.
    """
    all_days = sorted(
        set().union(*[set(s.index) for s in daily_ic_by_delay.values()])
    )
    n_days = len(all_days)
    all_days_arr = np.array(all_days)

    taus = []
    for _ in range(n_boot):
        boot_days = rng.choice(all_days_arr, size=n_days, replace=True)

        y_vals: list[float] = []
        x_vals: list[float] = []
        for delay in DELAYS:
            s = daily_ic_by_delay.get(int(delay))
            if s is None or len(s) == 0:
                continue
            vals = s.reindex(boot_days).dropna()
            if len(vals) == 0:
                continue
            y_vals.append(float(vals.mean()))
            x_vals.append(delay)

        if len(x_vals) < 2:
            taus.append(np.nan)
            continue
        try:
            popt, _ = curve_fit(
                exp_decay, np.array(x_vals), np.array(y_vals),
                p0=[ic0_init, min(tau_init, TAU_MAX / 2)],
                bounds=([-np.inf, 1e-3], [np.inf, TAU_MAX]),
                maxfev=2000,
            )
            taus.append(popt[1])
        except Exception:
            taus.append(np.nan)

    return np.array(taus)


# ---------------------------------------------------------------------------
# Main fitting routine
# ---------------------------------------------------------------------------

def fit_decay_one_setting(
    ic_df: pd.DataFrame,
    pooled_df: pd.DataFrame | None,
    fast: int,
    slow: int,
    n_boot: int,
    rng: np.random.Generator,
    exclude_crash: bool,
) -> dict:
    """
    For one MA setting (fast, slow), fit the exponential decay model to the
    mean daily IC at each entry delay, pooled over all coins.

    Uses real day-level pooled ICs (when available) so the bootstrap resamples days.
    """
    daily_ic_by_delay: dict[int, pd.Series] = {}

    if pooled_df is not None:
        psub = pooled_df[
            (pooled_df["fast"] == fast)
            & (pooled_df["slow"] == slow)
            & (pooled_df["exclude_crash"] == exclude_crash)
        ]
        if psub.empty:
            return {}
        pooled = psub.groupby("delay_min")["pooled_ic"].mean().rename("mean_ic")
        for delay in DELAYS.astype(int):
            drows = psub[psub["delay_min"] == delay]
            if not drows.empty:
                daily_ic_by_delay[delay] = pd.Series(
                    drows["pooled_ic"].to_numpy(),
                    index=drows["date"].to_numpy(),
                )
    else:
        sub = ic_df[
            (ic_df["fast"] == fast)
            & (ic_df["slow"] == slow)
        ].copy()
        if sub.empty:
            return {}
        suffix = "_no_crash" if exclude_crash else ""
        mean_col = f"mean_ic{suffix}"
        std_col  = f"std_ic{suffix}"
        nd_col   = f"n_days{suffix}"
        pooled = (
            sub.groupby("delay_min")
            .apply(lambda g: np.average(g[mean_col], weights=g[nd_col]), include_groups=False)
            .rename("mean_ic")
        )
        rng_sim = np.random.default_rng(99)
        for delay in DELAYS.astype(int):
            rows = sub[sub["delay_min"] == delay]
            all_sims = [
                rng_sim.normal(r[mean_col], r[std_col], int(r[nd_col]))
                for _, r in rows.iterrows()
                if r[nd_col] >= 2 and np.isfinite(r[std_col])
            ]
            if all_sims:
                comb = np.concatenate(all_sims)
                daily_ic_by_delay[delay] = pd.Series(comb, index=np.arange(len(comb)))

    x = pooled.index.values.astype(float)
    y = pooled.values.astype(float)

    valid = np.isfinite(y)
    x_fit, y_fit = x[valid], y[valid]

    if len(x_fit) < 2:
        return {
            "fast": fast, "slow": slow, "exclude_crash": exclude_crash,
            "note": "insufficient data",
        }

    # --- Point estimate: exponential decay ---
    try:
        popt_exp, _ = curve_fit(
            exp_decay, x_fit, y_fit,
            p0=[y_fit[0] if y_fit[0] != 0 else 0.01, 10.0],
            bounds=([-np.inf, 1e-3], [np.inf, TAU_MAX]),
            maxfev=5000,
        )
        ic0_fit, tau_fit = popt_exp
        y_exp_pred = exp_decay(x_fit, ic0_fit, tau_fit)
        sse_exp    = _sse(y_fit, y_exp_pred)
    except Exception as e:
        return {
            "fast": fast, "slow": slow, "exclude_crash": exclude_crash,
            "note": f"exp fit failed: {e}",
        }

    # --- Flat line ---
    popt_flat, _ = curve_fit(flat_line, x_fit, y_fit, p0=[y_fit.mean()])
    ic0_flat  = popt_flat[0]
    sse_flat  = _sse(y_fit, flat_line(x_fit, ic0_flat))

    rmse_exp  = float(np.sqrt(sse_exp / len(x_fit)))
    rmse_flat = float(np.sqrt(sse_flat / len(x_fit)))
    aic_exp   = _aic(sse_exp,  len(x_fit), 2)
    aic_flat  = _aic(sse_flat, len(x_fit), 1)
    delta_aic = aic_exp - aic_flat   # negative = exp model wins

    # --- Bootstrap CI for τ ---
    tau_boots = _bootstrap_tau(
        daily_ic_by_delay, ic0_init=ic0_fit, tau_init=tau_fit,
        n_boot=n_boot, rng=rng,
    )
    tau_boots_clean = tau_boots[np.isfinite(tau_boots)]
    tau_ci_lo = float(np.percentile(tau_boots_clean, 2.5))  if len(tau_boots_clean) > 10 else np.nan
    tau_ci_hi = float(np.percentile(tau_boots_clean, 97.5)) if len(tau_boots_clean) > 10 else np.nan

    # Can the data tell exp from flat?
    # Indistinguishable if ΔAIC > -2, or τ hits the upper flat-line bound (≥ 1000 min),
    # or the CI spans flat-line territory.
    indistinguishable = bool(
        (not np.isfinite(delta_aic))
        or (delta_aic > -2.0)
        or (tau_fit >= 1000.0)
        or (np.isfinite(tau_ci_hi) and tau_ci_hi >= 1000.0)
    )

    return {
        "fast":          fast,
        "slow":          slow,
        "exclude_crash": exclude_crash,
        "ic0":           ic0_fit,
        "tau":           tau_fit,
        "tau_ci_lo_95":  tau_ci_lo,
        "tau_ci_hi_95":  tau_ci_hi,
        "ic0_flat":      ic0_flat,
        "rmse_exp":      rmse_exp,
        "rmse_flat":     rmse_flat,
        "sse_exp":       sse_exp,
        "sse_flat":      sse_flat,
        "aic_exp":       aic_exp,
        "aic_flat":      aic_flat,
        "delta_aic_exp_minus_flat": delta_aic,
        "indistinguishable": indistinguishable,
        "note": (
            "Exp and flat models cannot be told apart cleanly (ΔAIC > -2 or τ/CI extends to flat limit)."
            if indistinguishable else
            "Exp model has lower error and AIC support over flat line (ΔAIC < -2)."
        ),
        "pooled_mean_ic_by_delay": pooled.to_dict(),
        "n_boot": len(tau_boots_clean),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_decay(results: list[dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, exc in zip(axes, [False, True]):
        crash_label = "excluding crash" if exc else "including crash"
        for res in results:
            if res.get("exclude_crash") != exc:
                continue
            if "tau" not in res:
                continue

            fast, slow = res["fast"], res["slow"]
            label  = f"({fast},{slow})"
            pooled = res.get("pooled_mean_ic_by_delay", {})
            x_data = np.array(sorted(pooled.keys()), dtype=float)
            y_data = np.array([pooled[k] for k in sorted(pooled.keys())])

            x_smooth = np.linspace(0, max(DELAYS) + 0.5, 200)
            y_smooth = exp_decay(x_smooth, res["ic0"], res["tau"])

            line, = ax.plot(x_smooth, y_smooth, linewidth=2, label=label)
            ax.scatter(x_data, y_data, color=line.get_color(), zorder=5)

            # Bootstrap band
            if np.isfinite(res.get("tau_ci_lo_95", np.nan)):
                y_lo = exp_decay(x_smooth, res["ic0"], res["tau_ci_hi_95"])  # wider → lower curve
                y_hi = exp_decay(x_smooth, res["ic0"], res["tau_ci_lo_95"])  # narrower → higher
                ax.fill_between(x_smooth, y_lo, y_hi, alpha=0.15, color=line.get_color())

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Entry delay (minutes)")
        ax.set_ylabel("Mean daily IC (Spearman ρ)")
        ax.set_title(f"IC decay fit\n({crash_label})")
        ax.legend(title="MA setting")
        ax.set_xticks(DELAYS.astype(int))

    fig.suptitle(
        "IC(delay) = IC₀·exp(−delay/τ)  –  pooled over 18 coins\n"
        "Shaded band = 95% bootstrap CI on τ (day-level resampling)"
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit IC decay vs entry delay")
    parser.add_argument("--n_boot", type=int, default=N_BOOT_DEFAULT)
    args = parser.parse_args(argv)

    # Load the IC summary produced by ic_analysis.py
    if not IC_CSV.exists():
        sys.exit(
            f"ERROR: {IC_CSV} not found.  Run `python ic_analysis.py` first."
        )

    ic_df = pd.read_csv(IC_CSV)
    print(f"Loaded {len(ic_df)} rows from {IC_CSV}")

    pooled_df = None
    if POOLED_CSV.exists():
        pooled_df = pd.read_csv(POOLED_CSV)
        pooled_df["open_time"] = pd.to_datetime(pooled_df["date"], utc=True)
        assert_cutoff(pooled_df, "ic_daily_pooled")
        print(f"Loaded {len(pooled_df)} daily pooled rows from {POOLED_CSV} "
              f"(max={pooled_df['open_time'].max().date()})")

    rng = np.random.default_rng(42)
    results = []

    for exc in [False, True]:
        for fast, slow in GRID:
            print(f"  Fitting ({fast},{slow}), exclude_crash={exc} ...", end="", flush=True)
            res = fit_decay_one_setting(ic_df, pooled_df, fast, slow, args.n_boot, rng, exc)
            results.append(res)
            if "tau" in res:
                print(
                    f"  τ = {res['tau']:.2f} min  "
                    f"[{res.get('tau_ci_lo_95', np.nan):.2f}, {res.get('tau_ci_hi_95', np.nan):.2f}]  "
                    f"RMSE(exp={res['rmse_exp']:.6f}, flat={res['rmse_flat']:.6f})  "
                    f"ΔAIC={res.get('delta_aic_exp_minus_flat', np.nan):.1f}  "
                    f"{'⚠ indistinguishable from flat' if res.get('indistinguishable') else 'exp preferred'}"
                )
            else:
                print(f"  {res.get('note', 'failed')}")

    # Save
    # Flatten pooled_mean_ic_by_delay into separate columns
    flat_rows = []
    for res in results:
        row = {k: v for k, v in res.items() if k != "pooled_mean_ic_by_delay"}
        for delay, ic_val in res.get("pooled_mean_ic_by_delay", {}).items():
            row[f"pooled_ic_delay{int(delay)}"] = ic_val
        flat_rows.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(flat_rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")

    print("\nFitting summary:")
    for res in results:
        if "tau" not in res:
            continue
        flag = "⚠ INDISTINGUISHABLE" if res.get("indistinguishable") else "exp preferred"
        print(
            f"  ({res['fast']},{res['slow']}) excl_crash={res['exclude_crash']}  "
            f"τ={res['tau']:.2f}  "
            f"CI=[{res.get('tau_ci_lo_95', np.nan):.2f}, {res.get('tau_ci_hi_95', np.nan):.2f}]  "
            f"ΔAIC={res.get('delta_aic_exp_minus_flat', np.nan):.2f}  {flag}"
        )

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_decay(results, PLOT_DIR / "ic_decay_fit.png")

    print("\nDone.")


if __name__ == "__main__":
    import sys
    main()
