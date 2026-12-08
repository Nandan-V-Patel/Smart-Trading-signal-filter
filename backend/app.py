"""FastAPI backend for 18-coin live constraint-aware signal filtering, paper/sealed tables,
and backend verification."""
import gc
import math
import os
import sys
import time
import platform
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import core
import replay
import policies
from broker import Market, run_broker, FILLED
from sim_config import SimConfig
from scoreboard import summarise

RESULTS_DIR = os.path.join(HERE, "results", "sim")
SAMPLE_DIR = os.path.join(HERE, "data_sample")
FRONTEND_DIR = os.path.join(ROOT, "frontend")

app = FastAPI(title="Constraint-Aware Signal Filter API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _clean_json(obj):
    """Recursively replace NaN/Inf floats with 0.0 and cast NumPy scalars for strict JSON."""
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else 0.0
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"},
        headers={"Access-Control-Allow-Origin": "*"},
    )


CLOUD_DIR = os.path.join(HERE, "data_cloud")

# Priority: 1) Full 24m local data -> 2) 18-coin 6m Render cloud slice -> 3) 2-coin sample
if os.path.exists(os.path.join(core.DATA_DIR, "BTCUSDT_1m.parquet")):
    FULL_MKT = replay.load_market(coins=core.UNIVERSE, period="learn", drop_crash=False)
    DATA_MODE = "full_18_coins_24m"
elif os.path.exists(os.path.join(CLOUD_DIR, "BTCUSDT_1m.parquet")):
    FULL_MKT = replay.load_market(coins=core.UNIVERSE, period="learn", drop_crash=False, data_dir=CLOUD_DIR)
    DATA_MODE = "cloud_18_coins_6m"
else:
    FULL_MKT = replay.load_market(coins=["BTCUSDT", "SOLUSDT"], data_dir=SAMPLE_DIR)
    DATA_MODE = "sample_2_coins_3m"

SIG_CACHE = {pair: replay.build_signals(FULL_MKT, *pair) for pair in core.GRID}
gc.collect()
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
        return {"days": [0.0, round(float(max_days), 1)], "cum_bps": [0.0, 0.0]}
    net = res["net"][f]
    ex = res["exit_idx"][f]
    order = np.argsort(ex, kind="stable")
    cum = np.r_[0.0, np.cumsum(net[order])]
    days = np.r_[0.0, (ex[order] - ex[order].min()) / 1440.0]
    if len(cum) > n_pts:
        idx = np.linspace(0, len(cum) - 1, n_pts).astype(int)
        cum, days = cum[idx], days[idx]
    return {
        "days": [round(float(x), 2) if math.isfinite(float(x)) else 0.0 for x in days],
        "cum_bps": [round(float(x), 1) if math.isfinite(float(x)) else 0.0 for x in cum],
    }


def _daily_cum_series(res, start_idx, end_idx):
    """Aligned daily cumulative net return array so Greedy - Naive spread can be plotted cleanly."""
    n_days = max(1, int(math.ceil((end_idx - start_idx) / 1440.0)))
    daily = np.zeros(n_days, dtype=float)
    f = res["status"] == FILLED
    if np.any(f):
        ex = res["exit_idx"][f]
        net = res["net"][f]
        d_idx = np.clip(((ex - start_idx) // 1440).astype(int), 0, n_days - 1)
        np.add.at(daily, d_idx, net)
    cum = np.r_[0.0, np.cumsum(daily)]
    days = np.arange(len(cum), dtype=float)
    return days.tolist(), np.round(cum, 2).tolist()


def _build_diagnostic(req, table):
    by_p = {r["label"]: r for r in table}
    g, n_pol, a = by_p["greedy_filter"], by_p["naive_filter"], by_p["send_all"]
    gain = g["net_total"] - a["net_total"]
    g_vs_n = g["net_total"] - n_pol["net_total"]
    total_eval = g["sent"] + g["skipped_filter"]

    if g["filled"] == 0:
        regime = "Loss-Avoidance Regime (Expected Edge Below Friction Hurdle)"
        equity_explain = (
            f"Why the green Greedy Filter line stays flat at 0 bps: every candidate signal's expected return "
            f"was smaller than the {req.fee_rt_bps:.0f} bps trading fee plus delay risk penalty. "
            f"Instead of bleeding {abs(a['net_total']):,.0f} bps like Send-All (red line), the filter refused to trade and saved 100% of that loss."
        )
    elif a["net_total"] > 0 and abs(gain) < 0.15 * abs(a["net_total"]):
        regime = "Upper Boundary Regime (High Edge & Loose Limits)"
        equity_explain = (
            f"Why the green and red lines rise together: in this high-edge scenario with loose limits ({req.rate_limit} orders/10s, "
            f"{req.max_open} capital slots), almost every signal beats the {req.fee_rt_bps:.0f} bps fee. "
            f"Sending nearly everything is already close to optimal, proving honestly when extra filtering is unnecessary."
        )
    elif g["net_total"] > 0 and a["net_total"] <= 0:
        regime = "Sweet-Spot Filtering Regime (Turns Losses Into Net Profit)"
        equity_explain = (
            f"Why the green line climbs upward while the red Send-All line plunges downward: Send-All blindly trades "
            f"{a['filled']:,} noisy signals and loses {abs(a['net_total']):,.0f} bps to fees. Greedy Filter blocks {g['skipped_filter']:,} "
            f"low-conviction signals and executes only the top {g['filled']:,} trades ({g['hit_rate']:.1f}% win rate), generating {g['net_total']:+,.0f} bps."
        )
    else:
        regime = "Active Constraint Filtering Regime"
        equity_explain = (
            f"Greedy Filter selected {g['filled']:,} high-conviction trades out of {total_eval:,} signals, earning "
            f"{g['net_total']:+,.0f} bps ({g['net_per_trade']:+.2f} bps/trade) versus {a['net_total']:+,.0f} bps for Send-All."
        )

    drops = a["dropped_rate"]
    cap_rej = a["rej_capital"]
    if g["filled"] == 0:
        bottleneck = f"Cost & Delay Hurdle ({req.fee_rt_bps:.0f} bps fee + delay risk exceeded expected edge)"
        funnel_explain = (
            f"All {total_eval:,} incoming signals were rejected at the gatekeeper (blue bar) before ever reaching the broker, "
            f"preventing {a['filled']:,} guaranteed fee-losing fills."
        )
    elif drops > cap_rej and drops > 0:
        bottleneck = f"Broker Order-Rate Cap ({req.rate_limit} orders/10s dropped {drops:,} unfiltered signals)"
        funnel_explain = (
            f"Under a tight {req.rate_limit} orders/10s broker quota ({req.rate_policy} mode), Send-All lost {drops:,} orders randomly at the exchange gate. "
            f"Greedy Filter pre-screened {g['skipped_filter']:,} weak signals locally so its {g['filled']:,} high-value orders passed through cleanly."
        )
    elif cap_rej > 0:
        bottleneck = f"Client Capital Cap ({req.max_open} open slots blocked {cap_rej:,} overlapping signals)"
        funnel_explain = (
            f"With a maximum budget of {req.max_open} simultaneous positions, Send-All had {cap_rej:,} trades rejected for lack of capital after wasting "
            f"order slots on weak signals. Greedy Filter skipped {g['skipped_filter']:,} low-edge signals upfront to reserve capital slots for winners."
        )
    else:
        bottleneck = "None (Loose Quotas & Capital)"
        funnel_explain = (
            f"Quotas ({req.rate_limit} orders/10s) and capital ({req.max_open} slots) were unrestrictive here, so the filter acted purely as a cost-hurdle gate."
        )

    if abs(g_vs_n) < 50:
        spread_explain = (
            f"Greedy Filter and Naive Filter produced nearly identical totals (difference: {g_vs_n:+,.1f} bps). "
            f"Why? After filtering out weak signals, the remaining eligible signals rarely arrived in the exact same 10-second burst, "
            f"so capital-aware slot reservation did not need to override simple strength ranking."
        )
    else:
        spread_explain = (
            f"Greedy Filter outperformed Naive Filter by {g_vs_n:+,.1f} bps because Naive Filter wasted scarce 10-second order slots on "
            f"coins whose capital slots were already occupied, whereas Greedy Filter checked position availability before spending quota."
        )

    bullets = [
        f"Screened {total_eval:,} out-of-sample signals across {min(req.n_coins, len(FULL_MKT.coins))} coins: skipped {g['skipped_filter']:,} weak signals, executed {g['filled']:,} trades.",
        f"Greedy Filter net outcome: {g['net_total']:+,.1f} bps ({g['net_per_trade']:+.2f} bps/trade, {g['hit_rate']:.1f}% hit rate) vs. Send-All at {a['net_total']:+,.1f} bps.",
        f"Total improvement vs. Send-All: {gain:+,.1f} bps ({'loss avoided by halting churn' if g['filled'] == 0 else 'net profit added by selective filtering'})."
    ]
    return {
        "regime": regime,
        "bottleneck": bottleneck,
        "bullets": bullets,
        "equity_explain": equity_explain,
        "funnel_explain": funnel_explain,
        "spread_explain": spread_explain,
    }


@app.get("/")
def serve_ui():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/styles.css")
def serve_css():
    return FileResponse(os.path.join(FRONTEND_DIR, "styles.css"))


@app.get("/app.js")
def serve_js():
    return FileResponse(os.path.join(FRONTEND_DIR, "app.js"))


@app.get("/api/health")
def health_check():
    csv_files = sorted(os.listdir(RESULTS_DIR)) if os.path.exists(RESULTS_DIR) else []
    return _clean_json({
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
    })


@app.get("/api/results")
def get_saved_results():
    out = {}
    for key, fname in [("regimes", "regime_comparison.csv"), ("sweeps", "sweeps.csv"), ("sealed", "sealed_final.csv")]:
        p = os.path.join(RESULTS_DIR, fname)
        out[key] = pd.read_csv(p).replace({np.nan: None}).to_dict(orient="records") if os.path.exists(p) else []
    return _clean_json(out)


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

    table, curves, daily_map = [], {}, {}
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
            base_net = float(s["net_total"])
        s["skipped_filter"] = int(total_eval - s["sent"])
        s["rej_other"] = int(s["rej_untradable"] + s["end_of_data"])
        s["loss_avoided"] = round(float(s["net_total"]) - base_net, 1)
        for k in ("gross_per_trade", "net_per_trade", "net_total", "max_drawdown"):
            val = float(s[k])
            s[k] = round(val, 2) if math.isfinite(val) else 0.0
        hr = float(s["hit_rate"])
        s["hit_rate"] = round(hr * 100.0, 1) if math.isfinite(hr) else 0.0
        for dkey in ("mean_delay_s", "p95_delay_s"):
            val = float(s.get(dkey, 0.0))
            s[dkey] = round(val, 2) if math.isfinite(val) else 0.0
        table.append(s)
        if p in ("send_all", "top_n", "naive_filter", "greedy_filter"):
            curves[p] = _equity_curve(res, max_days=eval_days)
        if p in ("naive_filter", "greedy_filter"):
            daily_map[p] = _daily_cum_series(res, split_idx, mkt.n)

    sp_days, g_cum = daily_map["greedy_filter"]
    _, n_cum = daily_map["naive_filter"]
    spread_curve = {
        "days": sp_days,
        "diff_bps": [round(g - n, 2) for g, n in zip(g_cum, n_cum)],
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return _clean_json({
        "elapsed_ms": elapsed_ms,
        "coins_used": mkt.coins,
        "eval_signals": total_eval,
        "table": table,
        "curves": curves,
        "spread_curve": spread_curve,
        "diagnostic": _build_diagnostic(req, table),
    })