"""Tests for broker.py / replay.py. Run: python backend\\test_broker.py"""
import os
import numpy as np
import pandas as pd
from broker import (Market, Signals, run_broker, FILLED, DROP_RATE, REJ_CAP, REJ_NOFILL, END_DATA)
from sim_config import SimConfig
import replay

PASSED = []


def ok(name, cond, info=""):
    assert cond, f"FAIL {name} {info}"
    PASSED.append(name)
    print(f"PASS {name} {info}")


def rw_market(ncoin=3, n=60 * 1440, seed=0):
    rng = np.random.default_rng(seed)
    px = [100 * np.exp(np.cumsum(rng.normal(0, 3e-4, n))) for _ in range(ncoin)]   # 3 bps per minute
    return Market.build([f"C{i}" for i in range(ncoin)], px, px, [np.ones(n, bool)] * ncoin)


def mk_sig(coin, idx, side=None, edge=None):
    n = len(idx)
    return Signals(np.asarray(coin), np.asarray(idx), np.ones(n) if side is None else np.asarray(side, float),
                   np.ones(n), np.zeros(n) if edge is None else np.asarray(edge, float), np.arange(n), n)


def rand_sig(mkt, per_coin=3000, seed=1, edge=0.0):
    rng = np.random.default_rng(seed)
    coin = np.repeat(np.arange(len(mkt.coins)), per_coin)
    idx = rng.integers(10, mkt.n - 500, len(coin))
    o = np.lexsort((coin, idx))
    return mk_sig(coin[o], idx[o], rng.choice([-1, 1], len(coin))[o], np.full(len(coin), edge)[o])


def t_null():
    m = rw_market(); s = rand_sig(m)
    r = run_broker(s, m, SimConfig(one_per_coin=False, rate_limit=0))
    g, n = r["gross"][r["status"] == FILLED], r["net"][r["status"] == FILLED]
    se = g.std() / np.sqrt(len(g))
    ok("null: gross ~ 0 on random prices", abs(g.mean()) < 3.5 * se, f"mean {g.mean():.3f} se {se:.3f}")
    ok("null: net ~ -fee", abs(n.mean() + 20) < 3.5 * se, f"mean {n.mean():.3f}")


def t_planted():
    m = rw_market(); s = rand_sig(m, edge=10.0)
    res = {}
    for d in (0, 120, 300):
        cfg = SimConfig(one_per_coin=False, rate_limit=0, delay_base_sec=d, tau_min=30.0)
        r = run_broker(s, m, cfg); f = r["status"] == FILLED
        res[d] = r["gross"][f].mean()
        exp = (10 * np.exp(-r["delay_s"][f] / 60 / 30)).mean()
        se = r["gross"][f].std() / np.sqrt(f.sum())
        ok(f"planted: edge recovered, delay {d}s", abs(res[d] - exp) < 3.5 * se, f"got {res[d]:.2f} expected {exp:.2f}")
    ok("planted: more delay -> less edge", res[0] > res[120] > res[300], str({k: round(v, 2) for k, v in res.items()}))


def t_truncation():
    m = rw_market(n=20000); s = rand_sig(m, per_coin=800)
    cfg = SimConfig(max_open=3)
    full = run_broker(s, m, cfg)
    N2 = 12000
    m2 = Market.build(m.coins, [o[:N2] for o in m.open], [o[:N2] for o in m.open], [t[:N2] for t in m.tradable])
    keep = s.idx < N2
    part = run_broker(s.take(keep), m2, cfg)
    f = part["status"] == FILLED
    same = (full["status"][keep][f] == FILLED).all() and np.allclose(full["gross"][keep][f], part["gross"][f])
    ok("truncation: earlier trades unchanged (no look-ahead)", same and f.sum() > 100, f"{f.sum()} trades compared")


def t_rate():
    n = 1000
    px = np.full(n, 100.0)
    m = Market.build(["A"], [px], [px], [np.ones(n, bool)])
    s = mk_sig(np.zeros(30, int), np.full(30, 100))
    base = SimConfig(rate_limit=20, orders_per_trade=2, one_per_coin=False, jitter_median_sec=0.0, k_bps_sqrt_s=0.0)
    r = run_broker(s, m, base.with_(rate_policy="drop"))
    ok("rate cap drop: 10 filled, 20 dropped", (r["status"] == FILLED).sum() == 10 and (r["status"] == DROP_RATE).sum() == 20)
    r = run_broker(s, m, base.with_(rate_policy="retry"))
    d = np.sort(r["delay_s"])
    ok("rate cap retry: all filled, waits 0/10/20 s", (r["status"] == FILLED).all() and set(np.round(d)) == {0, 10, 20}, str(sorted(set(np.round(d)))))
    r = run_broker(s, m, base.with_(rate_policy="retry", max_retry_windows=1))
    ok("rate cap retry: gives up after limit", (r["status"] == DROP_RATE).sum() == 10)
    r = run_broker(s, m, base.with_(rate_limit=0))
    ok("rate cap off: all filled", (r["status"] == FILLED).all())


def t_untradable_and_cap():
    n = 1000
    px = 100 + np.arange(n) * 0.01
    tr = np.ones(n, bool); tr[201] = False; tr[215] = False
    m = Market.build(["A"], [px], [px], [tr])
    cfg = SimConfig(jitter_median_sec=0.0, k_bps_sqrt_s=0.0, rate_limit=0, hold_min=15, one_per_coin=False)
    r = run_broker(mk_sig([0, 0], [200, 300]), m, cfg)      # first fills at minute 201 (untradable)
    ok("no fill in untradable minute", r["status"][0] == REJ_NOFILL and r["status"][1] == FILLED)
    r = run_broker(mk_sig([0], [199]), m, cfg)              # entry 200, exit 215 untradable -> 216
    ok("exit moves to next tradable minute", r["exit_idx"][0] == 216, f"exit {r['exit_idx'][0]}")
    r = run_broker(mk_sig([0, 0, 0], [400, 405, 420]), m, cfg.with_(max_open=1))
    ok("capital cap: overlap rejected, later ok", list(r["status"]) == [FILLED, REJ_CAP, FILLED], str(list(r["status"])))
    r = run_broker(mk_sig([0], [n - 5]), m, cfg)
    ok("end of data flagged", r["status"][0] == END_DATA)


def t_seed():
    m = rw_market(n=5000); s = rand_sig(m, per_coin=100)
    cfg = SimConfig(jitter_median_sec=20.0)
    a, b, c = run_broker(s, m, cfg), run_broker(s, m, cfg), run_broker(s, m, cfg.with_(seed=1))
    ok("same seed -> identical", np.array_equal(a["gross"], b["gross"], equal_nan=True))
    ok("other seed -> different", not np.array_equal(a["gross"], c["gross"], equal_nan=True))
    sub = s.take(np.arange(len(s)) % 2 == 0)                 # filtered set keeps its noise
    d = run_broker(sub, m, cfg.with_(max_open=0, one_per_coin=False, rate_limit=0))
    e = run_broker(s, m, cfg.with_(max_open=0, one_per_coin=False, rate_limit=0))
    ok("common random numbers under filtering", np.allclose(d["gross"], e["gross"][::2], equal_nan=True))


def t_events():
    path = "backend/data_sample/BTCUSDT_1m_2025_03_to_05.parquet"
    for p in (path, os.path.join("data_sample", "BTCUSDT_1m_2025_03_to_05.parquet"), "/mnt/user-data/uploads/BTCUSDT_1m_2025_03_to_05.parquet"):
        if os.path.exists(p):
            path = p; break
    else:
        print("SKIP events cross-check (sample file not found)"); return
    import signals
    df = pd.read_parquet(path)
    for fast, slow in signals.GRID:
        ev = signals.ma_crossover(df, fast, slow)["event"].values
        idx, side, _ = replay.ma_events(df["close"].values, fast, slow)
        ok(f"events match signals.py ({fast},{slow})", np.array_equal(np.flatnonzero(ev), idx) and np.array_equal(ev[idx], side), f"{len(idx)} events")


def t_plant():
    m = rw_market(n=20000); s = replay.build_signals(m, 10, 30)
    p = replay.plant_edge(s, 5.0, 3.0, 0.6)
    c = np.corrcoef(np.argsort(np.argsort(p.strength)), p.edge)[0, 1]
    ok("plant_edge: mean and correlation", abs(p.edge.mean() - 5) < 0.2 and 0.5 < c < 0.7, f"mean {p.edge.mean():.2f} corr {c:.2f}")
    try:
        replay.load_market(period="sealed"); ok("sealed guard", False)
    except ValueError:
        ok("sealed guard blocks loading", True)


if __name__ == "__main__":
    for f in (t_null, t_planted, t_truncation, t_rate, t_untradable_and_cap, t_seed, t_events, t_plant):
        f()
    print(f"\nALL {len(PASSED)} CHECKS PASSED")
