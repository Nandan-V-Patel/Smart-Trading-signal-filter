"""Walk-forward Monte Carlo evaluator across baselines and filters (Step 5b)."""
import numpy as np
from broker import run_broker
from scoreboard import summarise
import replay
import policies

POLICY_ORDER = ["send_all", "first_n", "top_n", "naive_filter", "greedy_filter"]


def _apply_policy(name, sig, cfg, model, hurdle_bps=0.0, lam=0.5):
    if name == "send_all":
        return policies.policy_send_all(sig, cfg)
    if name == "first_n":
        return policies.policy_first_n(sig, cfg)
    if name == "top_n":
        return policies.policy_top_n(sig, cfg)
    if name == "naive_filter":
        return policies.policy_naive_filter(sig, cfg, model, hurdle_bps=hurdle_bps, lam=lam)
    if name == "greedy_filter":
        return policies.policy_greedy_filter(sig, cfg, model, hurdle_bps=hurdle_bps, lam=lam)
    raise ValueError(f"Unknown policy: {name}")


def run_mc(mkt, base_sig, cfg, edge_mode="none", edge_params=None, seeds=25, hurdle_bps=0.0, lam=0.5):
    """Fits skill on first half of `mkt`, evaluates out-of-sample on second half over `seeds`."""
    ep = edge_params or {}
    split_idx = mkt.n // 2
    train_mask = base_sig.idx + cfg.hold_min + 10 < split_idx
    eval_mask = base_sig.idx >= split_idx

    raw_by_pol = {p: [] for p in POLICY_ORDER}
    for s in range(seeds):
        if edge_mode == "none":
            sig = base_sig
        elif edge_mode == "gaussian":
            sig = replay.plant_edge(base_sig, ep["mean_bps"], ep["sd_bps"], ep["rho"], seed=1000 + s)
        elif edge_mode == "mixture":
            sig = policies.plant_mixture_edge(
                base_sig, ep["active_prob"], ep["edge_bps"], ep["rho"], seed=1000 + s
            )
        else:
            raise ValueError(f"Unknown edge_mode: {edge_mode}")

        model = policies.fit_edge_model(sig.take(train_mask), mkt, cfg)
        eval_sig = sig.take(eval_mask)
        scfg = cfg.with_(seed=s)
        for p in POLICY_ORDER:
            chosen = _apply_policy(p, eval_sig, scfg, model, hurdle_bps=hurdle_bps, lam=lam)
            raw_by_pol[p].append(summarise(run_broker(chosen, mkt, scfg), label=p))

    summary = []
    base_nets = np.array([r["net_total"] for r in raw_by_pol["send_all"]])
    for p in POLICY_ORDER:
        rows = raw_by_pol[p]
        nets = np.array([r["net_total"] for r in rows])
        gain = nets - base_nets
        summary.append(dict(
            policy=p,
            seeds=seeds,
            sent_mean=float(np.mean([r["sent"] for r in rows])),
            filled_mean=float(np.mean([r["filled"] for r in rows])),
            dropped_mean=float(np.mean([r["dropped_rate"] for r in rows])),
            rej_cap_mean=float(np.mean([r["rej_capital"] for r in rows])),
            gross_pt_mean=float(np.mean([r["gross_per_trade"] for r in rows])),
            net_pt_mean=float(np.mean([r["net_per_trade"] for r in rows])),
            net_total_mean=float(nets.mean()),
            net_total_p10=float(np.percentile(nets, 10)),
            net_total_p90=float(np.percentile(nets, 90)),
            hit_rate_mean=float(np.mean([r["hit_rate"] for r in rows])),
            drawdown_mean=float(np.mean([r["max_drawdown"] for r in rows])),
            loss_avoided_mean=float(gain.mean()),
            loss_avoided_p10=float(np.percentile(gain, 10)),
            loss_avoided_p90=float(np.percentile(gain, 90)),
        ))
    return summary