"""ic_weekly.py - Step 3c.1: one Method-A IC per week (or K-week window) per coin/setting/
horizon/delay, then mean, std, IR = mean/std, share of positive weeks. Null band from fake prices.
Run: python backend/ic_weekly.py [--sims 100] [--win 1] [--no-crash] [--coins BTCUSDT,SOLUSDT]"""
import argparse, os
import numpy as np
import pandas as pd
import core as C


def weekly_ics(score, fwd, t, week, fold, h, win=1, min_frac=0.5):
    """Spearman IC per window; samples every h minutes on the global minute grid.
    Returns (window_ids, ics, fold_of_window). Windows with too few samples are skipped."""
    m = (t % h == 0) & np.isfinite(score) & np.isfinite(fwd)
    idx = np.flatnonzero(m)
    wid = week[idx] // win
    cuts = np.flatnonzero(np.diff(wid)) + 1
    need = min_frac * C.WEEK * win / h
    ids, ics, folds = [], [], []
    for seg in np.split(idx, cuts):
        if len(seg) < need:
            continue
        ic = C.spearman(score[seg], fwd[seg])
        if np.isfinite(ic):
            ids.append(week[seg[0]] // win); ics.append(ic); folds.append(fold[seg[0]])
    return np.array(ids), np.array(ics), np.array(folds)


def summarise(ics):
    n = len(ics)
    if n < 3:
        return dict(n_win=n, mean_ic=np.nan, std=np.nan, ir=np.nan, pos_share=np.nan, se=np.nan)
    sd = ics.std(ddof=1)
    return dict(n_win=n, mean_ic=ics.mean(), std=sd, ir=ics.mean() / sd if sd > 0 else np.nan,
                pos_share=(ics > 0).mean(), se=sd / np.sqrt(n))


def folds_same_sign(ics, folds):
    s = np.sign(ics.mean())
    fs = np.unique(folds)
    return int(sum(np.sign(ics[folds == f].mean()) == s for f in fs)), len(fs)


def null_bands(coin_arr, hs, grid, kinds, n_sims, win, seed0=1000):
    """Per (fast,slow,h): null distribution of mean IC and IR over simulated fake prices
    (delay 0). Combined conservatively over kinds (min of lows, max of highs)."""
    res = {}
    for kind in kinds:
        for s in range(n_sims):
            o, c = C.make_null(coin_arr["close"], kind, seed0 + s)
            for f, sl in grid:
                sc = C.ma_score(c, f, sl)
                for h in hs:
                    fw = C.forward_bps(o, coin_arr["tradable"], 0, h)
                    _, ics, _ = weekly_ics(sc, fw, coin_arr["t"], coin_arr["week"], coin_arr["fold"], h, win)
                    st = summarise(ics)
                    res.setdefault((f, sl, h, kind), []).append((st["mean_ic"], st["ir"]))
    bands = {}
    for (f, sl, h, kind), v in res.items():
        a = np.array(v)
        lo = np.nanpercentile(a, 2.5, axis=0); hi = np.nanpercentile(a, 97.5, axis=0)
        k = (f, sl, h)
        b = bands.setdefault(k, dict(mean_lo=np.inf, mean_hi=-np.inf, ir_lo=np.inf, ir_hi=-np.inf,
                                     bias=[], bias_se=[]))
        b["mean_lo"] = min(b["mean_lo"], lo[0]); b["mean_hi"] = max(b["mean_hi"], hi[0])
        b["ir_lo"] = min(b["ir_lo"], lo[1]); b["ir_hi"] = max(b["ir_hi"], hi[1])
        b["bias"].append(np.nanmean(a[:, 0])); b["bias_se"].append(np.nanstd(a[:, 0]) / np.sqrt(len(a)))
    for b in bands.values():
        b["null_bias"] = max(b["bias"], key=abs)
        b["null_bias_se"] = b["bias_se"][int(np.argmax(np.abs(b["bias"])))]
        b["biased"] = abs(b["null_bias"]) > max(2 * b["null_bias_se"], 0.002)
    return bands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--win", type=int, default=1, help="weeks per window (use 4 if null is biased)")
    ap.add_argument("--no-crash", action="store_true")
    ap.add_argument("--coins", default=",".join(C.UNIVERSE))
    ap.add_argument("--hs", default=",".join(map(str, C.HORIZONS)))
    ap.add_argument("--out", default=C.OUT_DIR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    coins, hs = a.coins.split(","), [int(x) for x in a.hs.split(",")]
    tag = ("nocrash" if a.no_crash else "crash") + f"_win{a.win}"
    nullc = "BTCUSDT" if "BTCUSDT" in coins else coins[0]
    print(f"null bands from {nullc}, {a.sims} sims x 2 kinds, delay 0 ...")
    bands = null_bands(C.load_arrays(nullc, drop_crash=a.no_crash), hs, C.GRID,
                       ["random_walk", "vol_walk"], a.sims, a.win)
    rows = []
    for coin in coins:
        d = C.load_arrays(coin, drop_crash=a.no_crash)
        for f, sl in C.GRID:
            sc = C.ma_score(d["close"], f, sl)
            for h in hs:
                b = bands[(f, sl, h)]
                for dl in C.DELAYS:
                    fw = C.forward_bps(d["open"], d["tradable"], dl, h)
                    _, ics, fo = weekly_ics(sc, fw, d["t"], d["week"], d["fold"], h, a.win)
                    st = summarise(ics)
                    if st["n_win"] < 3:
                        continue
                    fs, nf = folds_same_sign(ics, fo)
                    rows.append(dict(coin=coin, fast=f, slow=sl, h=h, delay=dl, win_weeks=a.win, **st,
                                     band_lo=b["mean_lo"], band_hi=b["mean_hi"],
                                     ir_band_lo=b["ir_lo"], ir_band_hi=b["ir_hi"],
                                     outside_band=not (b["mean_lo"] <= st["mean_ic"] <= b["mean_hi"]),
                                     folds_same_sign=fs, n_folds=nf, null_biased=b["biased"]))
        print("done", coin, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"ic_weekly_{tag}.csv"), index=False)
    report(df, bands)


def report(df, bands):
    print("\n=== NULL CHECK (fake prices, expected: mean IC about 0) ===")
    for (f, sl, h), b in sorted(bands.items()):
        print(f"  ({f},{sl}) h={h:>3}: avg null mean IC {b['null_bias']:+.4f} (se {b['null_bias_se']:.4f})"
              f"  band [{b['mean_lo']:+.4f},{b['mean_hi']:+.4f}]  {'BIASED' if b['biased'] else 'ok'}")
    d0 = df[(df.delay == 0) & (df.h <= 60)]
    print("\n=== REAL DATA, delay 0, h 5-60 min ===")
    print("  EXPECTED: mean weekly IC negative (about -0.01 to -0.04), TRX the only positive coin")
    print(f"  GOT: mean IC {d0.mean_ic.mean():+.4f}; negative in {(d0.mean_ic<0).mean():.0%} of cells; "
          f"outside null band {d0.outside_band.mean():.0%}")
    print(f"  GOT: mean weekly IR {d0.ir.mean():+.2f} (range {d0.ir.min():+.2f} to {d0.ir.max():+.2f}); "
          f"share of positive weeks {d0.pos_share.mean():.0%}")
    pos = sorted(set(d0[d0.mean_ic > 0].coin))
    print(f"  GOT: coins with any positive-mean cell: {pos}")
    print("\n=== h=240 ===")
    for (f, sl), g in df[(df.delay == 0) & (df.h == 240)].groupby(["fast", "slow"]):
        print(f"  ({f},{sl}): mean IC {g.mean_ic.mean():+.4f}, IR {g.ir.mean():+.2f}, null biased: {bool(g.null_biased.iloc[0])}")


if __name__ == "__main__":
    main()
