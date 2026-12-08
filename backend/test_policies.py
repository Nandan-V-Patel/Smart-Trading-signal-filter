"""Tests for policies.py (Step 5a). Run: python backend\\test_policies.py"""
import numpy as np
from broker import Market, Signals, run_broker, FILLED
from sim_config import SimConfig
from scoreboard import summarise
import replay
import policies

PASSED = []


def ok(name, cond, info=""):
    assert cond, f"FAIL {name} {info}"
    PASSED.append(name)
    print(f"PASS {name} {info}")


def rw_market(ncoin=4, n=40 * 1440, seed=0):
    rng = np.random.default_rng(seed)
    px = [100.0 * np.exp(np.cumsum(rng.normal(0, 3e-4, n))) for _ in range(ncoin)]
    return Market.build([f"C{i}" for i in range(ncoin)], px, px, [np.ones(n, bool)] * ncoin)


def t_blind_to_hidden_edge():
    m = rw_market(n=15 * 1440)
    s1 = replay.plant_edge(replay.build_signals(m, 10, 30), 25.0, 10.0, 0.7, seed=1)
    s2 = Signals(s1.coin, s1.idx, s1.side, s1.strength, np.random.default_rng(9).permutation(s1.edge), s1.sid, s1.n_all)
    cfg = SimConfig(rate_limit=6, max_open=2)
    model = policies.fit_edge_model(s1.take(s1.idx < 7 * 1440), m, cfg)
    g1 = policies.policy_greedy_filter(s1, cfg, model)
    g2 = policies.policy_greedy_filter(s2, cfg, model)
    ok("blindness: shuffling hidden edge leaves filter output identical", np.array_equal(g1.sid, g2.sid))


def t_no_edge_sends_almost_nothing():
    m = rw_market(n=30 * 1440, seed=2)
    s = replay.build_signals(m, 10, 30)  # zero planted edge
    mid = 15 * 1440
    cfg = SimConfig(fee_rt_bps=20.0)
    model = policies.fit_edge_model(s.take(s.idx < mid), m, cfg)
    test_s = s.take(s.idx >= mid)
    g = policies.policy_greedy_filter(test_s, cfg, model)
    ok("no-edge: greedy sends <1% of signals when edge < fee", len(g) < 0.01 * len(test_s), f"sent {len(g)}/{len(test_s)}")


def t_mixture_filter_beats_send_all():
    m = rw_market(ncoin=6, n=40 * 1440, seed=3)
    s = policies.plant_mixture_edge(replay.build_signals(m, 10, 30), active_prob=0.20, edge_bps=35.0, rho=0.75, seed=5)
    mid = 20 * 1440
    cfg = SimConfig(fee_rt_bps=20.0, rate_limit=4, max_open=2, one_per_coin=True)
    model = policies.fit_edge_model(s.take(s.idx < mid), m, cfg)
    test_s = s.take(s.idx >= mid)
    r_all = summarise(run_broker(policies.policy_send_all(test_s, cfg), m, cfg), "all")
    r_top = summarise(run_broker(policies.policy_top_n(test_s, cfg), m, cfg), "top_n")
    r_naive = summarise(run_broker(policies.policy_naive_filter(test_s, cfg, model), m, cfg), "naive")
    r_greedy = summarise(run_broker(policies.policy_greedy_filter(test_s, cfg, model), m, cfg), "greedy")
    ok("mixture: greedy beats send_all", r_greedy["net_total"] > r_all["net_total"] and r_greedy["net_total"] > 0,
       f"greedy={r_greedy['net_total']:.1f} vs all={r_all['net_total']:.1f}")
    ok("mixture: greedy beats top_n and naive under tight cap", r_greedy["net_total"] >= r_top["net_total"] and r_greedy["net_total"] >= r_naive["net_total"],
       f"greedy={r_greedy['net_total']:.1f}, naive={r_naive['net_total']:.1f}, top_n={r_top['net_total']:.1f}")


def t_window_budgets():
    m = rw_market(ncoin=6, n=10 * 1440, seed=4)
    s = replay.build_signals(m, 10, 30)
    cfg = SimConfig(rate_limit=4, orders_per_trade=2)  # cap = 2 trades per 10s window
    for fn in (policies.policy_first_n, policies.policy_top_n):
        sub = fn(s, cfg)
        w = np.floor((sub.idx + 1) * 60.0 / cfg.rate_window_sec).astype(np.int64)
        mx = int(np.bincount(w - w.min()).max())
        ok(f"budget: {fn.__name__} <= 2 trades/window", mx <= 2, f"max={mx}")


if __name__ == "__main__":
    for f in (t_blind_to_hidden_edge, t_no_edge_sends_almost_nothing, t_mixture_filter_beats_send_all, t_window_budgets):
        f()
    print(f"\nALL {len(PASSED)} CHECKS PASSED")