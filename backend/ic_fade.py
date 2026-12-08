"""ic_fade.py - Step 3c.3: fade the extremes of the MA score, turnover counted.
Trigger at candle t: score > its own past-7-day 95th pct -> SHORT; score < past-7-day 5th pct -> LONG.
Threshold = percentile of the last 7 days of scores (every 5th minute), refreshed hourly, using
data up to minute 60k only, applied from minute 60k+1 (strictly past). Hold h minutes, one position
per coin (next trade needs t' >= t + h), entry open(t+1+delay), never into tradable==False.
Reports trades/day, gross bps/trade, net at 10 and 20 bps round trip, week-block CI, null band.
Run: python backend/ic_fade.py [--sims 50] [--no-crash] [--coins ...]"""
import argparse, os
import numpy as np
import pandas as pd
import core as C

WIN, DEC, STEP = 2016, 5, 60  # 7 days at 5-min spacing; hourly refresh


def thresholds(score):
    """Per-minute (hi, lo) thresholds, strictly past data. NaN until 7 days are available."""
    n = len(score)
    d, ratio = score[::DEC], STEP // DEC
    K = (n - 2) // STEP + 1
    hi, lo = np.full(K, np.nan), np.full(K, np.nan)
    kmin = -(-(WIN - 1) // ratio)
    ks = np.arange(kmin, K)
    ks = ks[ratio * ks <= len(d) - 1]
    sw = np.lib.stride_tricks.sliding_window_view(d, WIN)
    for ch in np.array_split(ks, max(1, len(ks) // 3000)):
        if len(ch) == 0:
            continue
        p = np.percentile(sw[ratio * ch - (WIN - 1)], [5, 95], axis=1)
        lo[ch], hi[ch] = p[0], p[1]
    kk = (np.arange(1, n) - 1) // STEP
    return np.r_[np.nan, hi[kk]], np.r_[np.nan, lo[kk]]


def entry_ok_array(tradable, delay):
    n, e0 = len(tradable), 1 + delay
    ok = np.zeros(n, bool)
    ok[:n - e0] = tradable[e0:]
    return ok


def fade_trades(score, hi_t, lo_t, entry_ok, h):
    """Greedy one-position-at-a-time. Returns (candle indices, side) side=-1 short, +1 long."""
    short, long_ = score > hi_t, score < lo_t
    cand = np.flatnonzero((short | long_) & entry_ok)
    picks, i, n = [], 0, len(cand)
    while i < n:
        picks.append(cand[i])
        i = int(np.searchsorted(cand, cand[i] + h))
    tr = np.array(picks, dtype=np.int64)
    return tr, np.where(short[tr], -1.0, 1.0)


def fade_stats(tr, side, fwd, week, fold, n_days, nboot=0, rng=None):
    g = side * fwd[tr]
    fin = np.isfinite(g)
    out = dict(n_trades=int(fin.sum()), n_dropped=int((~fin).sum()),
               trades_per_day=len(tr) / n_days if n_days > 0 else np.nan)
    if fin.sum() < 20:
        return None
    g, w, fo = g[fin], week[tr][fin], fold[tr][fin]
    out["gross"] = g.mean()
    out["net10"], out["net20"] = g.mean() - 10, g.mean() - 20
    fm = [g[fo == f].mean() for f in np.unique(fo) if (fo == f).sum() >= 5]
    out["folds_pos"], out["n_folds"] = int(sum(x > 0 for x in fm)), len(fm)
    if nboot:
        w0 = week.min(); W = week.max() - w0 + 1
        sn = np.bincount(w - w0, minlength=W).astype(float)
        ss = np.bincount(w - w0, weights=g, minlength=W)
        cnt = rng.multinomial(W, np.full(W, 1 / W), size=nboot)
        with np.errstate(all="ignore"):
            b = (cnt @ ss) / (cnt @ sn)
        out["ci_lo"], out["ci_hi"] = np.nanpercentile(b, [2.5, 97.5])
    return out


def run_cell(d, sc, hi_t, lo_t, h, dl, close_open=None):
    fw = C.forward_bps(close_open if close_open is not None else d["open"], d["tradable"], dl, h)
    ok = entry_ok_array(d["tradable"], dl)
    tr, side = fade_trades(sc, hi_t, lo_t, ok, h)
    first = np.flatnonzero(np.isfinite(hi_t))
    days = (len(sc) - first[0]) / 1440 if len(first) else np.nan
    return tr, side, fw, days


def null_bands(arr, hs, grid, kinds, n_sims, seed0=3000):
    acc = {}
    for kind in kinds:
        for s in range(n_sims):
            o, c = C.make_null(arr["close"], kind, seed0 + s)
            for f, sl in grid:
                sc = C.ma_score(c, f, sl)
                hi_t, lo_t = thresholds(sc)
                for h in hs:
                    tr, side, fw, days = run_cell(arr, sc, hi_t, lo_t, h, 0, o)
                    st = fade_stats(tr, side, fw, arr["week"], arr["fold"], days)
                    if st:
                        acc.setdefault((f, sl, h, kind), []).append(st["gross"])
    bands = {}
    for (f, sl, h, kind), v in acc.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        b = bands.setdefault((f, sl, h), [np.inf, -np.inf, 0.0])
        b[0], b[1] = min(b[0], lo), max(b[1], hi)
        b[2] = max(b[2], abs(float(np.mean(v))), key=abs)
    return bands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=50)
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
    rng, rows = np.random.default_rng(11), []
    for coin in coins:
        d = C.load_arrays(coin, drop_crash=a.no_crash)
        for f, sl in C.GRID:
            sc = C.ma_score(d["close"], f, sl)
            hi_t, lo_t = thresholds(sc)
            for h in hs:
                lo, hi, bias = bands[(f, sl, h)]
                for dl in C.DELAYS:
                    tr, side, fw, days = run_cell(d, sc, hi_t, lo_t, h, dl)
                    st = fade_stats(tr, side, fw, d["week"], d["fold"], days, a.nboot, rng)
                    if st:
                        rows.append(dict(coin=coin, fast=f, slow=sl, h=h, delay=dl, **st, band_lo=lo, band_hi=hi,
                                         outside_band=not (lo <= st["gross"] <= hi)))
        print("done", coin, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, f"ic_fade_{'nocrash' if a.no_crash else 'crash'}.csv"), index=False)
    report(df, bands)


def report(df, bands):
    print("\n=== NULL CHECK (expected: gross bps/trade about 0 on fake prices) ===")
    print(f"  largest |avg null gross| over cells: {max(abs(b[2]) for b in bands.values()):.3f} bps")
    d0 = df[df.delay == 0]
    print("\n=== REAL DATA, delay 0 ===")
    print("  EXPECTED: gross about +0 to +3 bps/trade; net NEGATIVE at 10 and 20 bps; many trades/day at short h")
    print(f"  GOT: gross mean {d0.gross.mean():+.2f} bps (best {d0.gross.max():+.2f}, worst {d0.gross.min():+.2f}); "
          f"positive in {(d0.gross > 0).mean():.0%} of cells; outside null band {d0.outside_band.mean():.0%}")
    print(f"  GOT: net@10 > 0 in {(d0.net10 > 0).sum()} of {len(d0)} cells; net@20 > 0 in {(d0.net20 > 0).sum()}")
    print("  trades/day by horizon (mean over coins/settings): " +
          ", ".join(f"h={h}: {g.trades_per_day.mean():.1f}" for h, g in d0.groupby("h")))
    b = d0.loc[d0.gross.idxmax()]
    print(f"  best cell: {b.coin} ({int(b.fast)},{int(b.slow)}) h={int(b.h)}: gross {b.gross:+.2f} "
          f"CI [{b.ci_lo:+.2f},{b.ci_hi:+.2f}], net@10 {b.net10:+.2f}, folds positive {int(b.folds_pos)}/{int(b.n_folds)}")


if __name__ == "__main__":
    main()
