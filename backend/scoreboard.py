"""Scoreboard: turns broker output into the numbers we report. Money unit: bps of ONE unit-size trade,
summed over trades (0.01% of a position per bps)."""
import numpy as np
from broker import FILLED, DROP_RATE, REJ_CAP, REJ_NOFILL, END_DATA


def summarise(res, label=""):
    st = res["status"]
    f = st == FILLED
    net, gross = res["net"][f], res["gross"][f]
    nt = int(f.sum())
    if nt:
        cum = np.r_[0.0, np.cumsum(net[np.argsort(res["exit_idx"][f], kind="stable")])]
        dd = float(np.max(np.maximum.accumulate(cum) - cum))
        dly = res["delay_s"][f]
        mean_dly, p95_dly = float(np.nanmean(dly)), float(np.nanpercentile(dly, 95))
    else:
        dd, mean_dly, p95_dly = 0.0, float("nan"), float("nan")
    return dict(label=label, sent=len(st), filled=nt, dropped_rate=int((st == DROP_RATE).sum()),
                rej_capital=int((st == REJ_CAP).sum()), rej_untradable=int((st == REJ_NOFILL).sum()),
                end_of_data=int((st == END_DATA).sum()),
                gross_per_trade=float(gross.mean()) if nt else 0.0,
                net_per_trade=float(net.mean()) if nt else 0.0,
                net_total=float(net.sum()) if nt else 0.0,
                hit_rate=float((net > 0).mean()) if nt else 0.0,
                max_drawdown=dd, mean_delay_s=mean_dly, p95_delay_s=p95_dly)


def loss_avoided(send_all, other):
    """Net result of `other` minus net result of send-all (bps units). Positive = other is better."""
    return other["net_total"] - send_all["net_total"]


def print_table(rows):
    cols = ["label", "sent", "filled", "dropped_rate", "rej_capital", "gross_per_trade",
            "net_per_trade", "net_total", "hit_rate", "max_drawdown", "p95_delay_s"]
    print(" | ".join(f"{c:>14}" for c in cols))
    for r in rows:
        print(" | ".join(f"{r[c]:>14.2f}" if isinstance(r[c], float) else f"{r[c]!s:>14}" for c in cols))
