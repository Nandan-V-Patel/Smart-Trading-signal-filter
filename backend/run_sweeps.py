"""Runs regime comparisons and parameter sweeps on learn data, saves CSVs (Step 5b)."""
import argparse
import os
import time
import pandas as pd
from sim_config import SimConfig
import replay
from montecarlo import run_mc

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sim")


def _tag(rows, **meta):
    for r in rows:
        r.update(meta)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20, help="Seeds for headline regime comparison")
    p.add_argument("--sweep-seeds", type=int, default=10, help="Seeds per sweep point")
    p.add_argument("--days", type=int, default=0, help="0 = full 24-month learn period")
    a = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    days = a.days if a.days > 0 else None
    mkt = replay.load_market(days=days, drop_crash=False)
    sig = replay.build_signals(mkt, 10, 30)
    print(f"Loaded {len(mkt.coins)} coins, {mkt.n} mins, {len(sig)} MA(10,30) signals", flush=True)

    # 1. Three-regime comparison
    regimes = [
        ("1_real_ma_no_edge", SimConfig(fee_rt_bps=20, rate_limit=6, max_open=5), "none", {}),
        ("2_mixture_sweet_spot", SimConfig(fee_rt_bps=20, rate_limit=6, max_open=5),
         "mixture", dict(active_prob=0.20, edge_bps=35.0, rho=0.75)),
        ("3_high_edge_loose_caps", SimConfig(fee_rt_bps=10, rate_limit=50, max_open=18),
         "mixture", dict(active_prob=0.80, edge_bps=45.0, rho=0.75)),
    ]
    reg_rows = []
    for name, cfg, mode, ep in regimes:
        print(f"[{time.time() - t0:5.1f}s] Running regime: {name} ({a.seeds} seeds)...", flush=True)
        reg_rows.extend(_tag(run_mc(mkt, sig, cfg, mode, ep, seeds=a.seeds), regime=name))
    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(os.path.join(OUT_DIR, "regime_comparison.csv"), index=False)

    print("\n=== REGIME COMPARISON (OUT-OF-SAMPLE LEARN YEAR) ===", flush=True)
    cols = ["regime", "policy", "filled_mean", "net_pt_mean", "net_total_mean", "loss_avoided_mean"]
    print(reg_df[cols].to_string(index=False, float_format=lambda x: f"{x:.1f}"), flush=True)

    # 2. Parameter sweeps
    sweep_rows = []
    base_mix = dict(active_prob=0.20, edge_bps=35.0, rho=0.75)
    base_cfg = SimConfig(fee_rt_bps=20, rate_limit=6, max_open=5)
    ss = a.sweep_seeds

    print(f"\n[{time.time() - t0:5.1f}s] Sweep 1/5: Gaussian edge...", flush=True)
    for mean_e in (0.0, 10.0, 20.0, 30.0, 40.0):
        ep = dict(mean_bps=mean_e, sd_bps=max(1.0, mean_e / 2.0), rho=0.70)
        sweep_rows.extend(_tag(run_mc(mkt, sig, base_cfg, "gaussian", ep, seeds=ss),
                               sweep="edge_gauss", param=f"{mean_e:.0f}bps"))

    print(f"[{time.time() - t0:5.1f}s] Sweep 2/5: Round-trip fee...", flush=True)
    for fee in (10.0, 20.0):
        sweep_rows.extend(_tag(run_mc(mkt, sig, base_cfg.with_(fee_rt_bps=fee), "mixture", base_mix, seeds=ss),
                               sweep="fee", param=f"{fee:.0f}bps"))

    print(f"[{time.time() - t0:5.1f}s] Sweep 3/5: Base delay...", flush=True)
    for dly in (0.0, 60.0, 120.0, 300.0):
        sweep_rows.extend(_tag(run_mc(mkt, sig, base_cfg.with_(delay_base_sec=dly), "mixture", base_mix, seeds=ss),
                               sweep="delay", param=f"{dly:.0f}s"))

    print(f"[{time.time() - t0:5.1f}s] Sweep 4/5: Tighter rate caps...", flush=True)
    for rl, pol in ((50, "drop"), (10, "drop"), (4, "drop"), (4, "retry"), (2, "drop")):
        c = base_cfg.with_(rate_limit=rl, rate_policy=pol)
        sweep_rows.extend(_tag(run_mc(mkt, sig, c, "mixture", base_mix, seeds=ss),
                               sweep="rate_cap", param=f"{rl}_{pol}"))

    print(f"[{time.time() - t0:5.1f}s] Sweep 5/5: Crash window excluded vs included...", flush=True)
    mkt_nc = replay.load_market(days=days, drop_crash=True)
    sig_nc = replay.build_signals(mkt_nc, 10, 30)
    sweep_rows.extend(_tag(run_mc(mkt_nc, sig_nc, base_cfg, "mixture", base_mix, seeds=ss),
                           sweep="crash", param="excluded"))
    sweep_rows.extend(_tag(run_mc(mkt, sig, base_cfg, "mixture", base_mix, seeds=ss),
                           sweep="crash", param="included"))

    sw_df = pd.DataFrame(sweep_rows)
    sw_df.to_csv(os.path.join(OUT_DIR, "sweeps.csv"), index=False)

    print(f"\n=== SWEEPS: GREEDY_FILTER VS SEND_ALL (done in {time.time() - t0:.1f}s) ===", flush=True)
    sub = sw_df[sw_df["policy"].isin(["send_all", "top_n", "greedy_filter"])]
    scols = ["sweep", "param", "policy", "filled_mean", "net_pt_mean", "net_total_mean", "loss_avoided_mean"]
    print(sub[scols].to_string(index=False, float_format=lambda x: f"{x:.1f}"), flush=True)


if __name__ == "__main__":
    main()