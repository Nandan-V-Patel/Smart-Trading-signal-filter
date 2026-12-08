"""ic_regime.py - Step 3c.2: Method-A IC split by ONE pre-decided volatility regime.
Regime at minute t: HIGH if trailing 24h vol of 1-min returns > its own expanding median
(hourly snapshots, past data only); LOW otherwise. First 30 days of each series = warm-up,
excluded. This is the ONLY definition tried (no tuning) - record that in the paper.
CI = week-block bootstrap (ranks fixed from the full sample; standard shortcut).
Run: python backend/ic_regime.py [--sims 100] [--no-crash] [--coins ...]"""
import argparse, bisect, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import core as C

WARM = 30 * 1440


def regime_flags(close, warm=WARM):
    """1 = high vol, 0 = low vol, -1 = not classified (warm-up / no data)."""
    n = len(close)
    vol = C.vol_bps(close, 1440)
    snaps = vol[::60]
    med, lst = np.full(len(snaps), np.nan), []
    for k, v in enumerate(snaps):
        if np.isfinite(v):
            bisect.insort(lst, v)
        if lst:
            med[k] = (lst[(len(lst) - 1) // 2] + lst[len(lst) // 2]) / 2
    med_t = np.r_[np.nan, med[(np.arange(1, n) - 1) // 60]]  # snapshot minute 60k <= t-1
    ok = np.isfinite(vol) & np.isfinite(med_t) & (np.arange(n) >= warm)
    flag = np.full(n, -1, np.int8)
    flag[ok] = (vol[ok] > med_t[ok]).astype(np.int8)
    return flag


def _pearson(S):
    n, sx, sy, sxx, syy, sxy = (S[..., i] for i in range(6))
    with np.errstate(all="ignore"):
        return (sxy - sx * sy / n) / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))


def regime_cell(score, fwd, t, week, fold, flag, h, nboot=0, rng=None):
    """Per regime: IC, week-block bootstrap CI, fold sign count. Also high-minus-low."""
    m = (t % h == 0) & np.isfinite(score) & np.isfinite(fwd) & (flag >= 0)
    idx = np.flatnonzero(m)
    if len(idx) < 100:
        return None
    w0, W = week.min(), week.max() - week.min() + 1
    res, mats = {}, {}
    for r, name in ((1, "high"), (0, "low")):
        s = idx[flag[idx] == r]
        if len(s) < 50:
            return None
        rx, ry, w = rankdata(score[s]), rankdata(fwd[s]), week[s] - w0
        cols = [np.ones(len(s)), rx, ry, rx * rx, ry * ry, rx * ry]
        S = np.stack([np.bincount(w, weights=c, minlength=W) for c in cols], axis=1)
        mats[name] = S
        res[name] = dict(n=len(s), ic=float(_pearson(S.sum(0))))
        if nboot:
            f_ic = [C.spearman(score[s][fold[s] == f], fwd[s][fold[s] == f]) for f in np.unique(fold[s])]
            f_ic = [x for x in f_ic if np.isfinite(x)]
            res[name]["folds_same_sign"] = int(sum(np.sign(x) == np.sign(res[name]["ic"]) for x in f_ic))
            res[name]["n_folds"] = len(f_ic)
    res["diff"] = dict(n=res["high"]["n"] + res["low"]["n"], ic=res["high"]["ic"] - res["low"]["ic"])
    if nboot:
        cnt = rng.multinomial(W, np.full(W, 1 / W), size=nboot)
        b = {k: _pearson(cnt @ mats[k]) for k in ("high", "low")}
        b["diff"] = b["high"] - b["low"]
        for k in b:
            res[k]["ci_lo"], res[k]["ci_hi"] = np.nanpercentile(b[k], [2.5, 97.5])
    return res


def null_bands(arr, hs, grid, kinds, n_sims, seed0=2000):
    acc = {}
    for kind in kinds:
        for s in range(n_sims):
            o, c = C.make_null(arr["close"], kind, seed0 + s)
            fl = regime_flags(c)
            for f, sl in grid:
                sc = C.ma_score(c, f, sl)
                for h in hs:
                    fw = C.forward_bps(o, arr["tradable"], 0, h)
                    r = regime_cell(sc, fw, arr["t"], arr["week"], arr["fold"], fl, h)
                    if r:
                        for k in ("high", "low", "diff"):
                            acc.setdefault((f, sl, h, k, kind), []).append(r[k]["ic"])
    bands = {}
    for (f, sl, h, k, kind), v in acc.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        b = bands.setdefault((f, sl, h, k), [np.inf, -np.inf, []])
        b[0], b[1] = min(b[0], lo), max(b[1], hi)
        b[2].append(float(np.mean(v)))
    return {k: (v[0], v[1], max(v[2], key=abs)) for k, v in bands.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--no-crash", action="store_true")
    ap.add_argument("--coins", default=",".join(C.UNIVERSE))
    ap.add_argument("--hs", default=",".join(map(str, C.HORIZONS)))
    ap.add_argument("--out", default=C.OUT_DIR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    coins, hs = a.coins.split(","), [int(x) for x in a.hs.split(",")]
    nullc = "BTCUSDT" if "BTCUSDT" in coins else coins[0]
    print(f"null bands from {nullc}: {a.sims} sims x 2 kinds ...", flush=True)
    bands = null_bands(C.load_arrays(nullc, drop_crash=a.no_crash), hs, C.GRID, ["random_walk", "vol_walk"], a.sims)
    rng, rows = np.random.default_rng(7), []
    for coin in coins:
        d = C.load_arrays(coin, drop_crash=a.no_crash)
        fl = regime_flags(d["close"])
        for f, sl in C.GRID:
            sc = C.ma_score(d["close"], f, sl)
            for h in hs:
                for dl in C.DELAYS:
                    fw = C.forward_bps(d["open"], d["tradable"], dl, h)
                    r = regime_cell(sc, fw, d["t"], d["week"], d["fold"], fl, h, a.nboot, rng)
                    if not r:
                        continue
                    for k in ("high", "low", "diff"):
                        lo, hi, bias = bands[(f, sl, h, k)]
                        x = r[k]
                        rows.append(dict(coin=coin, fast=f, slow=sl, h=h, delay=dl, regime=k, n=x["n"], ic=x["ic"],
                                         ci_lo=x["ci_lo"], ci_hi=x["ci_hi"], band_lo=lo, band_hi=hi, null_bias=bias,
                                         outside_band=not (lo <= x["ic"] <= hi),
                                         folds_same_sign=x.get("folds_same_sign", np.nan), n_folds=x.get("n_folds", np.nan)))
        print("done", coin, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"ic_regime_{'nocrash' if a.no_crash else 'crash'}.csv"), index=False)
    report(df, bands)


def report(df, bands):
    print("\n=== NULL CHECK (expected: high, low and high-minus-low all about 0) ===")
    for k in ("high", "low", "diff"):
        v = [abs(b[2]) for (f, sl, h, kk), b in bands.items() if kk == k]
        print(f"  {k:>4}: largest |avg null IC| over cells = {max(v):.4f}")
    d0 = df[(df.delay == 0) & (df.h <= 60)]
    print("\n=== REAL DATA, delay 0, h 5-60 (ONE regime definition, no tuning) ===")
    print("  EXPECTED: reversal (negative IC) in both regimes; no prior on which is stronger")
    for k in ("high", "low", "diff"):
        g = d0[d0.regime == k]
        print(f"  GOT {k:>4}: mean IC {g.ic.mean():+.4f}, outside null band {g.outside_band.mean():.0%}, "
              f"CI excludes 0 in {((g.ci_lo > 0) | (g.ci_hi < 0)).mean():.0%} of cells")
    g = d0[d0.regime != "diff"]
    print(f"  GOT: 'real' cells (outside band AND same sign in >=5 folds): "
          f"{int(((g.outside_band) & (g.folds_same_sign >= g.n_folds - 1)).sum())} of {len(g)}")


if __name__ == "__main__":
    main()
