"""FastAPI backend for 18-coin live constraint-aware signal filtering, paper/sealed tables,
and backend verification."""
import os
import sys
import time
import platform
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import core
import replay
import policies
from broker import Market, run_broker, FILLED, DROP_RATE, REJ_CAP
from sim_config import SimConfig
from scoreboard import summarise

RESULTS_DIR = os.path.join(HERE, "results", "sim")
SAMPLE_DIR = os.path.join(HERE, "data_sample")
FRONTEND_INDEX = os.path.join(ROOT, "frontend", "index.html")

app = FastAPI(title="Constraint-Aware Signal Filter API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load full 18-coin learn period into RAM (falls back to 2-coin sample if full data absent)
if os.path.exists(os.path.join(core.DATA_DIR, "BTCUSDT_1m.parquet")):
    FULL_MKT = replay.load_market(coins=core.UNIVERSE, period="learn", drop_crash=False)
    DATA_MODE = "full_18_coins_24m"
else:
    FULL_MKT = replay.load_market(coins=["BTCUSDT", "SOLUSDT"], data_dir=SAMPLE_DIR)
    DATA_MODE = "sample_2_coins_3m"

SIG_CACHE = {pair: replay.build_signals(FULL_MKT, *pair) for pair in core.GRID}
POLICY_ORDER = ["send_all", "first_n", "top_n", "naive_filter", "greedy_filter"]


class SimRequest(BaseModel):
    n_coins: int = 18
    days: int = 365
    fast: int = 10
    slow: int = 30
    hold_min: int = 15
    fee_rt_bps: float = 20.0
    delay_base_sec: float = 0.0
    jitter_median_sec: float = 0.5
    k_bps_sqrt_s: float = 1.4
    rate_limit: int = 6
    rate_policy: str = "drop"
    max_open: int = 5
    lam: float = 0.5
    hurdle_bps: float = 0.0
    edge_mode: str = "mixture"   # "none", "mixture", "gaussian"
    edge_bps: float = 35.0
    active_prob: float = 0.20
    rho: float = 0.75
    seed: int = 7


def _slice_market(n_coins, days):
    nc = max(1, min(int(n_coins), len(FULL_MKT.coins)))
    mins = min(FULL_MKT.n, max(30 * 1440, int(days) * 1440))
    if nc == len(FULL_MKT.coins) and mins == FULL_MKT.n:
        return FULL_MKT
    opens = [o[:mins] for o in FULL_MKT.open[:nc]]
    closes = [c[:mins] for c in FULL_MKT.close[:nc]]
    trads = [t[:mins] for t in FULL_MKT.tradable[:nc]]
    return Market.build(FULL_MKT.coins[:nc], opens, closes, trads)


def _equity_curve(res, n_pts=120, max_days=182.5):
    f = res["status"] == FILLED
    if not np.any(f):
        return {"days": [0.0, round(max_days, 1)], "cum_bps": [0.0, 0.0]}
    net = res["net"][f]
    ex = res["exit_idx"][f]
    order = np.argsort(ex, kind="stable")
    cum = np.r_[0.0, np.cumsum(net[order])]
    days = np.r_[0.0, (ex[order] - ex[order].min()) / 1440.0]
    if len(cum) > n_pts:
        idx = np.linspace(0, len(cum) - 1, n_pts).astype(int)
        cum, days = cum[idx], days[idx]
    return {"days": np.round(days, 2).tolist(), "cum_bps": np.round(cum, 1).tolist()}


def _build_diagnostic(req, table):
    by_p = {r["label"]: r for r in table}
    g, a = by_p["greedy_filter"], by_p["send_all"]
    gain = g["net_total"] - a["net_total"]
    total_eval = g["sent"] + g["skipped_filter"]

    if g["filled"] == 0:
        regime = "Loss-Avoidance Regime (Edge Below Friction Hurdle)"
    elif a["net_total"] > 0 and abs(gain) < 0.15 * abs(a["net_total"]):
        regime = "Upper Boundary Regime (High Edge & Loose Constraints)"
    elif g["net_total"] > 0 and a["net_total"] <= 0:
        regime = "Sweet-Spot Filtering Regime (Turns Loss Into Net Profit)"
    else:
        regime = "Active Constraint Filtering Regime"

    drops = a["dropped_rate"]
    cap_rej = a["rej_capital"]
    if g["filled"] == 0:
        bottleneck = f"Fee + Delay Hurdle ({req.fee_rt_bps:.0f} bps fee + delay risk exceeded expected edge)"
    elif drops > cap_rej and drops > 0:
        bottleneck = f"Broker Order-Rate Cap ({req.rate_limit} orders/10s dropped {drops:,} unfiltered signals)"
    elif cap_rej > 0:
        bottleneck = f"Client Capital Cap ({req.max_open} open slots blocked {cap_rej:,} overlapping signals)"
    else:
        bottleneck = "None (Loose Quotas & Capital)"

    bullets = [
        f"Out of {total_eval:,} out-of-sample candidate signals across {min(req.n_coins, len(FULL_MKT.coins))} coins, "
        f"Greedy Filter skipped {g['skipped_filter']:,} weak signals and executed {g['filled']:,} high-conviction trades.",
        f"Greedy Filter achieved {g['net_total']:+,.1f} bps ({g['net_per_trade']:+.2f} bps/trade, {g['hit_rate']:.1f}% hit rate) "
        f"compared to Send-All at {a['net_total']:+,.1f} bps ({a['net_per_trade']:+.2f} bps/trade).",
        f"Net improvement vs. Send-All: {gain:+,.1f} bps ({'loss avoided by halting churn' if g['filled'] == 0 else 'net value added via selective allocation'})."
    ]
    return {"regime": regime, "bottleneck": bottleneck, "bullets": bullets}


@app.get("/")
def serve_ui():
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/health")
def health_check():
    csv_files = sorted(os.listdir(RESULTS_DIR)) if os.path.exists(RESULTS_DIR) else []
    return {
        "status": "ok",
        "data_mode": DATA_MODE,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sealed_cutoff_guard": str(core.CUTOFF),
        "loaded_coins_count": len(FULL_MKT.coins),
        "loaded_coins": FULL_MKT.coins,
        "minutes_per_coin": FULL_MKT.n,
        "cached_ma_signals": {f"{k[0]}_{k[1]}": len(v) for k, v in SIG_CACHE.items()},
        "saved_result_csvs": csv_files,
    }


@app.get("/api/results")
def get_saved_results():
    out = {}
    for key, fname in [("regimes", "regime_comparison.csv"), ("sweeps", "sweeps.csv"), ("sealed", "sealed_final.csv")]:
        p = os.path.join(RESULTS_DIR, fname)
        out[key] = pd.read_csv(p).replace({np.nan: None}).to_dict(orient="records") if os.path.exists(p) else []
    return out


@app.post("/api/simulate")
def simulate(req: SimRequest):
    t0 = time.perf_counter()
    mkt = _slice_market(req.n_coins, req.days)
    pair = (req.fast, req.slow)
    full_sig = SIG_CACHE.get(pair) or replay.build_signals(FULL_MKT, req.fast, req.slow)
    base_sig = full_sig.take((full_sig.coin < len(mkt.coins)) & (full_sig.idx < mkt.n))

    if req.edge_mode == "none" or req.edge_bps <= 0:
        sig = base_sig
    elif req.edge_mode == "gaussian":
        sig = replay.plant_edge(base_sig, req.edge_bps, max(1.0, req.edge_bps / 2.0), req.rho, seed=100 + req.seed)
    else:
        sig = policies.plant_mixture_edge(base_sig, req.active_prob, req.edge_bps, req.rho, seed=100 + req.seed)

    split_idx = mkt.n // 2
    train_mask = sig.idx + req.hold_min + 10 < split_idx
    eval_mask = sig.idx >= split_idx

    cfg = SimConfig(
        fee_rt_bps=req.fee_rt_bps,
        delay_base_sec=req.delay_base_sec,
        jitter_median_sec=req.jitter_median_sec,
        k_bps_sqrt_s=req.k_bps_sqrt_s,
        hold_min=req.hold_min,
        rate_limit=req.rate_limit,
        rate_policy=req.rate_policy,
        max_open=req.max_open,
        seed=req.seed,
    )
    model = policies.fit_edge_model(sig.take(train_mask), mkt, cfg)
    eval_sig = sig.take(eval_mask)
    total_eval = len(eval_sig)
    eval_days = (mkt.n - split_idx) / 1440.0

    table, curves = [], {}
    base_net = 0.0
    for p in POLICY_ORDER:
        if p == "send_all":
            chosen = policies.policy_send_all(eval_sig, cfg)
        elif p == "first_n":
            chosen = policies.policy_first_n(eval_sig, cfg)
        elif p == "top_n":
            chosen = policies.policy_top_n(eval_sig, cfg)
        elif p == "naive_filter":
            chosen = policies.policy_naive_filter(eval_sig, cfg, model, hurdle_bps=req.hurdle_bps, lam=req.lam)
        else:
            chosen = policies.policy_greedy_filter(eval_sig, cfg, model, hurdle_bps=req.hurdle_bps, lam=req.lam)

        res = run_broker(chosen, mkt, cfg)
        s = summarise(res, label=p)
        if p == "send_all":
            base_net = s["net_total"]
        s["skipped_filter"] = int(total_eval - s["sent"])
        s["rej_other"] = int(s["rej_untradable"] + s["end_of_data"])
        s["loss_avoided"] = round(s["net_total"] - base_net, 1)
        for k in ("gross_per_trade", "net_per_trade", "net_total", "max_drawdown"):
            s[k] = round(s[k], 2)
        s["hit_rate"] = round(s["hit_rate"] * 100.0, 1)
        s["p95_delay_s"] = 0.0 if np.isnan(s["p95_delay_s"]) else round(s["p95_delay_s"], 2)
        table.append(s)
        if p in ("send_all", "top_n", "naive_filter", "greedy_filter"):
            curves[p] = _equity_curve(res, max_days=eval_days)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "elapsed_ms": elapsed_ms,
        "coins_used": mkt.coins,
        "eval_signals": total_eval,
        "table": table,
        "curves": curves,
        "diagnostic": _build_diagnostic(req, table),
    }