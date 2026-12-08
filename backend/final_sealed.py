"""PRE-COMMITTED ONE-SHOT SEALED EVALUATION (Dec 2025 - Nov 2026).
Parameters are frozen from the learn period. Run ONCE and report as-is."""
import os
import time
import numpy as np
import pandas as pd
import core
from broker import Market, run_broker
from sim_config import SimConfig
from scoreboard import summarise
import replay
import policies

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sim")
SEALED_END = pd.Timestamp("2026-12-01", tz="UTC")
POLICY_ORDER = ["send_all", "first_n", "top_n", "naive_filter", "greedy_filter"]


def _load_sealed_market(coins=None):
    coins = list(coins or core.UNIVERSE)
    O, C, T, ks = [], [], [], []
    for c in coins:
        p = os.path.join(core.DATA_DIR, f"{c}_1m.parquet")
        df = pd.read_parquet(p, columns=["open_time", "open", "close", "tradable"])
        df = df[(df["open_time"] >= core.CUTOFF) & (df["open_time"] < SEALED_END)].reset_index(drop=True)
        assert len(df) > 0, f"{c}: empty sealed slice"
        O.append(df["open"].to_numpy(float))
        C.append(df["close"].to_numpy(float))
        T.append(df["tradable"].to_numpy(bool))
        ks.append(len(df))
    assert len(set(ks)) == 1, f"sealed length mismatch: {dict(zip(coins, ks))}"
    return Market.build(coins, O, C, T)


def _apply_policy(name, sig, cfg, model):
    if name == "send_all":
        return policies.policy_send_all(sig, cfg)
    if name == "first_n":
        return policies.policy_first_n(sig, cfg)
    if name == "top_n":
        return policies.policy_top_n(sig, cfg)
    if name == "naive_filter":
        return policies.policy_naive_filter(sig, cfg, model, hurdle_bps=0.0, lam=0.5)
    if name == "greedy_filter":
        return policies.policy_greedy_filter(sig, cfg, model, hurdle_bps=0.0, lam=0.5)
    raise ValueError(name)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    learn_mkt = replay.load_market(period="learn", drop_crash=False)
    learn_sig = replay.build_signals(learn_mkt, 10, 30)

    sealed_mkt = _load_sealed_market()
    sealed_sig = replay.build_signals(sealed_mkt, 10, 30)
    print(f"SEALED YEAR LOADED: {len(sealed_mkt.coins)} coins, {sealed_mkt.n} mins, {len(sealed_sig)} signals", flush=True)

    frozen_scenarios = [
        ("1_real_ma_no_edge", SimConfig(fee_rt_bps=20, rate_limit=6, max_open=5), "none", {}),
        ("2_mixture_sweet_spot", SimConfig(fee_rt_bps=20, rate_limit=6, max_open=5),
         "mixture", dict(active_prob=0.20, edge_bps=35.0, rho=0.75)),
        ("3_high_edge_loose_caps", SimConfig(fee_rt_bps=10, rate_limit=50, max_open=18),
         "mixture", dict(active_prob=0.80, edge_bps=45.0, rho=0.75)),
        ("4_mixture_stress_k16", SimConfig(fee_rt_bps=20, rate_limit=6, max_open=5, k_bps_sqrt_s=16.0),
         "mixture", dict(active_prob=0.20, edge_bps=35.0, rho=0.75)),
    ]

    seeds = 25
    out_rows = []
    for name, cfg, mode, ep in frozen_scenarios:
        print(f"[{time.time() - t0:5.1f}s] Evaluating frozen scenario: {name} ({seeds} seeds)...", flush=True)
        by_pol = {p: [] for p in POLICY_ORDER}
        for s in range(seeds):
            if mode == "none":
                tr_s, ev_s = learn_sig, sealed_sig
            else:
                tr_s = policies.plant_mixture_edge(learn_sig, ep["active_prob"], ep["edge_bps"], ep["rho"], seed=2000 + s)
                ev_s = policies.plant_mixture_edge(sealed_sig, ep["active_prob"], ep["edge_bps"], ep["rho"], seed=3000 + s)
            model = policies.fit_edge_model(tr_s, learn_mkt, cfg)
            scfg = cfg.with_(seed=s)
            for p in POLICY_ORDER:
                chosen = _apply_policy(p, ev_s, scfg, model)
                by_pol[p].append(summarise(run_broker(chosen, sealed_mkt, scfg), label=p))

        base_nets = np.array([r["net_total"] for r in by_pol["send_all"]])
        for p in POLICY_ORDER:
            rows = by_pol[p]
            nets = np.array([r["net_total"] for r in rows])
            gain = nets - base_nets
            out_rows.append(dict(
                scenario=name,
                policy=p,
                seeds=seeds,
                filled_mean=float(np.mean([r["filled"] for r in rows])),
                dropped_mean=float(np.mean([r["dropped_rate"] for r in rows])),
                gross_pt_mean=float(np.mean([r["gross_per_trade"] for r in rows])),
                net_pt_mean=float(np.mean([r["net_per_trade"] for r in rows])),
                net_total_mean=float(nets.mean()),
                net_total_p10=float(np.percentile(nets, 10)),
                net_total_p90=float(np.percentile(nets, 90)),
                hit_rate_mean=float(np.mean([r["hit_rate"] for r in rows])),
                drawdown_mean=float(np.mean([r["max_drawdown"] for r in rows])),
                loss_avoided_mean=float(gain.mean()),
            ))

    df = pd.DataFrame(out_rows)
    df.to_csv(os.path.join(OUT_DIR, "sealed_final.csv"), index=False)
    print(f"\n=== SEALED TEST YEAR RESULTS (Dec 2025 - Nov 2026, done in {time.time() - t0:.1f}s) ===", flush=True)
    cols = ["scenario", "policy", "filled_mean", "net_pt_mean", "net_total_mean", "hit_rate_mean", "loss_avoided_mean"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.1f}"), flush=True)


if __name__ == "__main__":
    main()