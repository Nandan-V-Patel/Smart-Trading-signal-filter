"""test_ic_extras.py - tests for Step 3c: core.py, ic_weekly.py, ic_regime.py, ic_fade.py.
Run: python backend/test_ic_extras.py   (set IC_DATA_DIR to the data_sample folder if needed)"""
import os, sys, tempfile
import numpy as np
import pandas as pd
import core as C
import ic_weekly as W
import ic_regime as R
import ic_fade as F

SAMPLE = os.environ.get("IC_DATA_DIR") or os.path.join(C.HERE, "data_sample")
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}")


def planted_prices(n=150_000, kappa=0.05, seed=3):
    """Random walk plus a HIDDEN reversal: each minute pulls back by kappa * (fast-slow gap, bps)."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n) * 5e-4
    c = np.empty(n); c[0] = 100.0
    f, s = 10, 30
    for i in range(1, n):
        lo = max(0, i - s)
        gap = 0.0
        if i >= s:
            gap = (c[i - f:i].mean() - c[lo:i].mean()) / c[lo:i].mean() * 1e4
        c[i] = c[i - 1] * (1 + eps[i] - kappa * gap * 1e-4)
    o = np.r_[c[0], c[:-1]]
    return o, c


def synth_arrays(o, c, start="2025-03-01"):
    n = len(c)
    ot = pd.Timestamp(start, tz="UTC") + pd.to_timedelta(np.arange(n), unit="min")
    t = ((ot - C.LEARN_START).total_seconds().to_numpy() // 60).astype(np.int64)
    return dict(t=t, week=t // C.WEEK, fold=np.zeros(n, int), open=o, close=c, tradable=np.ones(n, bool))


def test_basics():
    # forward return: hand-computed
    o = np.array([100., 101, 102, 103, 104, 105, 106, 107])
    tr = np.ones(8, bool)
    fw = C.forward_bps(o, tr, delay=1, h=3)  # entry o[t+2], exit o[t+5]
    check("forward_bps entry/exit indices", abs(fw[0] - (105 / 102 - 1) * 1e4) < 1e-9 and np.isnan(fw[3]))
    tr2 = tr.copy(); tr2[5] = False
    check("forward_bps NaN on non-tradable exit", np.isnan(C.forward_bps(o, tr2, 1, 3)[0]))
    # cutoff assert fires on sealed data
    bad = pd.DataFrame({"open_time": [pd.Timestamp("2025-12-01 00:00", tz="UTC")]})
    try:
        C.assert_cutoff(bad, "x"); check("cutoff assert fires", False)
    except AssertionError:
        check("cutoff assert fires", True)
    d = C.load_arrays("BTCUSDT", SAMPLE)
    check("loader: learn period only, consecutive", d["t"].max() < (C.CUTOFF - C.LEARN_START).total_seconds() / 60)
    # crash mask
    ot = pd.date_range("2025-10-10 20:00", periods=180, freq="min", tz="UTC")
    m = ((ot >= C.CRASH_START) & (ot < C.CRASH_END))
    check("crash window is 80 minutes", m.sum() == 80)


def test_no_lookahead():
    d = C.load_arrays("BTCUSDT", SAMPLE)
    n, cut = len(d["close"]), 90_000
    sc_full, sc_cut = C.ma_score(d["close"], 20, 60), C.ma_score(d["close"][:cut], 20, 60)
    check("truncation: MA score unchanged", np.allclose(sc_full[:cut], sc_cut, equal_nan=True, atol=1e-9))
    h, dl = 60, 2
    f_full = C.forward_bps(d["open"], d["tradable"], dl, h)
    f_cut = C.forward_bps(d["open"][:cut], d["tradable"][:cut], dl, h)
    k = cut - 1 - dl - h
    check("truncation: forward return unchanged where defined", np.allclose(f_full[:k], f_cut[:k], equal_nan=True))
    # weekly IC for weeks completely before the cut must match
    ids1, ic1, _ = W.weekly_ics(sc_full, f_full, d["t"], d["week"], d["fold"], h)
    ids2, ic2, _ = W.weekly_ics(sc_cut, f_cut, d["t"][:cut], d["week"][:cut], d["fold"][:cut], h)
    last_full_week = d["week"][cut - 1 - dl - h - 1] - 1
    a = dict(zip(ids1, ic1)); b = dict(zip(ids2, ic2))
    common = [w for w in b if w <= last_full_week]
    check("truncation: weekly IC of finished weeks unchanged", len(common) > 3 and all(abs(a[w] - b[w]) < 1e-12 for w in common),
          f"({len(common)} weeks)")


def test_null_and_planted():
    d = C.load_arrays("BTCUSDT", SAMPLE)
    for kind in ["random_walk", "vol_walk"]:
        for h in [15, 60]:
            means = []
            for s in range(60):
                o, c = C.make_null(d["close"], kind, 500 + s)
                sc = C.ma_score(c, 10, 30); fw = C.forward_bps(o, d["tradable"], 0, h)
                _, ics, _ = W.weekly_ics(sc, fw, d["t"], d["week"], d["fold"], h)
                means.append(ics.mean())
            m, se = np.mean(means), np.std(means) / np.sqrt(len(means))
            check(f"NULL weekly IC about 0 ({kind}, h={h})", abs(m) < max(3 * se, 0.003), f"mean {m:+.4f} se {se:.4f}")
    # planted: IC must be clearly negative and outside the null spread
    o, c = planted_prices()
    p = synth_arrays(o, c)
    got = {}
    for h in [15, 60]:
        sc = C.ma_score(c, 10, 30); fw = C.forward_bps(o, p["tradable"], 0, h)
        _, ics, _ = W.weekly_ics(sc, fw, p["t"], p["week"], p["fold"], h)
        nulls = []
        for k in range(10):
            o2, c2 = C.make_null(c, "random_walk", 9 + k)
            _, icn, _ = W.weekly_ics(C.ma_score(c2, 10, 30), C.forward_bps(o2, p["tradable"], 0, h), p["t"], p["week"], p["fold"], h)
            nulls.append(icn.mean())
        icn_lo = min(nulls); icn = np.array([np.mean(nulls)])
        got[h] = (ics.mean(), W.summarise(ics)["ir"], icn.mean())
        check(f"PLANTED reversal found (h={h})", ics.mean() < -0.03 and ics.mean() < icn_lo and got[h][1] < -1,
              f"IC {ics.mean():+.3f} IR {got[h][1]:+.2f} vs null {icn.mean():+.3f}")


def regime_planted(n=150_000, kappa=0.1, seed=5):
    """Reversal pull ONLY in high-vol blocks (3-day blocks alternate sigma 10 bps / 3 bps)."""
    rng = np.random.default_rng(seed)
    blk = (np.arange(n) // 4320) % 2 == 1
    sig = np.where(blk, 10e-4, 3e-4)
    eps = rng.standard_normal(n) * sig
    c = np.empty(n); c[0] = 100.0
    for i in range(1, n):
        gap = 0.0
        if i >= 30:
            gap = (c[i - 10:i].mean() - c[i - 30:i].mean()) / c[i - 30:i].mean() * 1e4
        c[i] = c[i - 1] * (1 + eps[i] - (kappa * gap * 1e-4 if blk[i] else 0.0))
    return np.r_[c[0], c[:-1]], c


def test_regime():
    d = C.load_arrays("BTCUSDT", SAMPLE)
    n, cut = len(d["close"]), 100_000
    f_full, f_cut = R.regime_flags(d["close"], warm=10080), R.regime_flags(d["close"][:cut], warm=10080)
    check("truncation: regime flags unchanged", np.array_equal(f_full[:cut], f_cut))
    check("regime warm-up excluded", (f_full[:10080] == -1).all() and (f_full[20000:] >= 0).mean() > 0.99)
    rng = np.random.default_rng(1)
    for kind in ["random_walk", "vol_walk"]:
        hi, lo, df_ = [], [], []
        for s in range(40):
            o, c = C.make_null(d["close"], kind, 900 + s)
            fl = R.regime_flags(c, warm=10080)
            r = R.regime_cell(C.ma_score(c, 10, 30), C.forward_bps(o, d["tradable"], 0, 15), d["t"], d["week"], d["fold"], fl, 15)
            hi.append(r["high"]["ic"]); lo.append(r["low"]["ic"]); df_.append(r["diff"]["ic"])
        for nm, v in (("high", hi), ("low", lo), ("diff", df_)):
            m, se = np.mean(v), np.std(v) / np.sqrt(len(v))
            check(f"NULL regime IC about 0 ({kind}, {nm})", abs(m) < max(3 * se, 0.004), f"mean {m:+.4f} se {se:.4f}")
    o, c = regime_planted(); p = synth_arrays(o, c)
    fl = R.regime_flags(c, warm=10080)
    sc, fw = C.ma_score(c, 10, 30), C.forward_bps(o, p["tradable"], 0, 15)
    r = R.regime_cell(sc, fw, p["t"], p["week"], p["fold"], fl, 15, nboot=500, rng=rng)
    nd = []
    for k in range(10):
        o2, c2 = C.make_null(c, "vol_walk", 40 + k)
        rr = R.regime_cell(C.ma_score(c2, 10, 30), C.forward_bps(o2, p["tradable"], 0, 15), p["t"], p["week"], p["fold"], R.regime_flags(c2, warm=10080), 15)
        nd.append(rr["diff"]["ic"])
    ok = r["high"]["ic"] < -0.05 and r["high"]["ci_hi"] < 0 and r["diff"]["ic"] < min(nd) and r["high"]["ic"] < r["low"]["ic"] - 0.03
    check("PLANTED high-vol-only reversal found", ok,
          f"high {r['high']['ic']:+.3f} low {r['low']['ic']:+.3f} diff {r['diff']['ic']:+.3f} (null diff min {min(nd):+.3f})")


def test_fade():
    d = C.load_arrays("BTCUSDT", SAMPLE)
    sc = C.ma_score(d["close"], 10, 30); cut = 100_000
    hi, lo = F.thresholds(sc); hi2, lo2 = F.thresholds(sc[:cut])
    check("truncation: fade thresholds unchanged", np.allclose(hi[:cut], hi2, equal_nan=True) and np.allclose(lo[:cut], lo2, equal_nan=True))
    check("fade thresholds: strictly past (hi > lo, NaN for first 7 days)", np.isnan(hi[:10000]).all() and (hi[20000:cut] > lo[20000:cut]).all())
    ok_full, ok_cut = F.entry_ok_array(d["tradable"], 2), F.entry_ok_array(d["tradable"][:cut], 2)
    t1, _ = F.fade_trades(sc, hi, lo, ok_full, 60); t2, _ = F.fade_trades(sc[:cut], hi2, lo2, ok_cut, 60)
    k = cut - 5
    check("truncation: same trades before the cut", np.array_equal(t1[t1 < k], t2[t2 < k]) and len(t2) > 20)
    check("one position at a time (gap >= h)", (np.diff(t1) >= 60).all())
    rng = np.random.default_rng(2)
    for kind in ["random_walk", "vol_walk"]:
        g = []
        for s in range(40):
            o, c = C.make_null(d["close"], kind, 1200 + s)
            s_ = C.ma_score(c, 10, 30); h_, l_ = F.thresholds(s_)
            tr, side, fw, days = F.run_cell(d, s_, h_, l_, 15, 0, o)
            g.append(F.fade_stats(tr, side, fw, d["week"], d["fold"], days)["gross"])
        m, se = np.mean(g), np.std(g) / np.sqrt(len(g))
        check(f"NULL fade gross about 0 ({kind})", abs(m) < max(3 * se, 0.3), f"mean {m:+.3f} bps se {se:.3f}")
    o, c = planted_prices(); p = synth_arrays(o, c)
    s_ = C.ma_score(c, 10, 30); h_, l_ = F.thresholds(s_)
    tr, side, fw, days = F.run_cell(p, s_, h_, l_, 15, 0)
    st = F.fade_stats(tr, side, fw, p["week"], p["fold"], days, 500, rng)
    gn = []
    for k_ in range(10):
        o2, c2 = C.make_null(c, "random_walk", 70 + k_); s2 = C.ma_score(c2, 10, 30); h2, l2 = F.thresholds(s2)
        a, b_, f_, dd = F.run_cell(p, s2, h2, l2, 15, 0, o2); gn.append(F.fade_stats(a, b_, f_, p["week"], p["fold"], dd)["gross"])
    check("PLANTED fade edge found", st["ci_lo"] > 0 and st["gross"] > max(gn) + 0.5, f"gross {st['gross']:+.2f} CI [{st['ci_lo']:+.2f},{st['ci_hi']:+.2f}] null max {max(gn):+.2f}")


def test_crosscheck():
    try:
        import null_calibration as N
    except Exception as e:
        print(f"[SKIP] cross-check vs null_calibration ({type(e).__name__}); run it on your machine"); return
    d = C.load_arrays("BTCUSDT", SAMPLE)
    check("UNIVERSE matches null_calibration", list(N.UNIVERSE) == C.UNIVERSE)
    s_old = N._fast_ma_score_and_event(d["close"], 20, 60)[0]; s_new = C.ma_score(d["close"], 20, 60)
    both = np.isfinite(s_old) & np.isfinite(s_new)
    check("MA score matches _fast_ma_score_and_event", both.sum() > 1e5 and np.allclose(s_old[both], s_new[both], atol=1e-6),
          f"(NaN pattern differs at {int((np.isfinite(s_old) != np.isfinite(s_new)).sum())} rows)")
    f_old = N._fast_forward_bps(d["open"], d["tradable"], 2, 60); f_new = C.forward_bps(d["open"], d["tradable"], 2, 60)
    both = np.isfinite(f_old) & np.isfinite(f_new)
    check("forward bps matches _fast_forward_bps", both.sum() > 1e5 and np.allclose(f_old[both], f_new[both], atol=1e-6),
          f"(NaN pattern differs at {int((np.isfinite(f_old) != np.isfinite(f_new)).sum())} rows)")
    v_old = N._fast_rolling_vol_bps(d["close"], 240); v_new = C.vol_bps(d["close"], 240)
    both = np.isfinite(v_old) & np.isfinite(v_new)
    cc = np.corrcoef(v_old[both], v_new[both])[0, 1]
    check("vol agrees with _fast_rolling_vol_bps (corr > 0.999)", cc > 0.999, f"corr {cc:.5f}, median ratio {np.median(v_new[both] / v_old[both]):.4f}")


if __name__ == "__main__":
    test_basics(); test_no_lookahead(); test_null_and_planted(); test_regime(); test_fade(); test_crosscheck()
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)
