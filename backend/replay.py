"""Replay: loads learn-period candles, turns MA crossovers into a signal table, plants optional hidden
edges, runs a policy through the broker. Run:  python backend\\replay.py --days 90"""
import argparse
import numpy as np
import pandas as pd
import core
from broker import Market, Signals, run_broker
from sim_config import SimConfig
from scoreboard import summarise, print_table


def _cutoff():
    c = pd.Timestamp(core.CUTOFF)
    return c.tz_convert(None) if c.tzinfo is not None else c


def load_market(coins=None, period="learn", days=None, drop_crash=False, data_dir=None):
    if period != "learn":
        raise ValueError("The sealed year may only be loaded by the one-shot final script.")
    coins = list(coins or core.UNIVERSE)
    cut = _cutoff()
    O, C, T, ks = [], [], [], []
    for c in coins:
        a = core.load_arrays(c, data_dir=data_dir, drop_crash=drop_crash)
        t = pd.DatetimeIndex(a["t"])
        if t.tz is not None:
            t = t.tz_convert(None)
        k = int(t.searchsorted(cut))                    # only candles strictly before the cutoff
        if days:
            k = min(k, int(days) * 1440)
        O.append(np.asarray(a["open"])[:k]); C.append(np.asarray(a["close"])[:k])
        T.append(np.asarray(a["tradable"])[:k]); ks.append(k)
    assert len(set(ks)) == 1, f"coins have different lengths: {dict(zip(coins, ks))}"
    return Market.build(coins, O, C, T)


def ma_events(close, fast, slow):
    """Same rule as signals.ma_crossover: sign change of the gap. Returns idx, side, strength.
    strength = |change of the gap at the crossing| in bps (the gap itself is ~0 at a crossing)."""
    score = core.ma_score(close, fast, slow)
    side = np.sign(score)
    prev = np.r_[np.nan, side[:-1]]
    buy, sell = (side > 0) & (prev <= 0), (side < 0) & (prev >= 0)
    idx = np.flatnonzero(buy | sell)
    return idx, np.where(buy[idx], 1, -1), np.abs(score[idx] - score[idx - 1])


def build_signals(mkt, fast, slow):
    cs, ix, sd, st = [], [], [], []
    for c in range(len(mkt.coins)):
        i, s, g = ma_events(mkt.close[c], fast, slow)
        cs.append(np.full(len(i), c)); ix.append(i); sd.append(s); st.append(g)
    coin, idx, side, strength = map(np.concatenate, (cs, ix, sd, st))
    o = np.lexsort((coin, idx))                         # time order, ties by coin
    n = len(o)
    return Signals(coin[o], idx[o], side[o].astype(float), strength[o], np.zeros(n), np.arange(n), n)


def plant_edge(sig, mean_bps, sd_bps, rho, seed=1):
    """Synthetic-edge overlay: hidden edge (favourable direction, bps) correlated with the VISIBLE
    strength (rank-normal scores) at correlation rho. Filters see only `strength`."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    n = len(sig)
    z = norm.ppf((np.argsort(np.argsort(sig.strength)) + 0.5) / n)
    e = mean_bps + sd_bps * (rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal(n))
    return Signals(sig.coin, sig.idx, sig.side, sig.strength, e, sig.sid, sig.n_all)


def max_signals_per_window(sig, window_sec=10):
    w = np.floor((sig.idx + 1) * 60.0 / window_sec).astype(np.int64)
    return int(np.bincount(w - w.min()).max()) if len(sig) else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coins", type=int, default=0, help="first N coins (0 = all 18)")
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--fast", type=int, default=10); p.add_argument("--slow", type=int, default=30)
    p.add_argument("--hold", type=int, default=15)
    p.add_argument("--delay", type=float, default=0.0, help="base delay in seconds")
    p.add_argument("--plant", type=float, default=None, help="planted mean edge in bps (optional)")
    p.add_argument("--no-crash", action="store_true")
    a = p.parse_args()
    coins = core.UNIVERSE[:a.coins] if a.coins else None
    mkt = load_market(coins, days=a.days, drop_crash=a.no_crash)
    sig = build_signals(mkt, a.fast, a.slow)
    print(f"{len(mkt.coins)} coins, {mkt.n} minutes, {len(sig)} signals "
          f"({len(sig) / (mkt.n / 1440) / len(mkt.coins):.1f} per day per coin)")
    print(f"max signals in any 10-s window: {max_signals_per_window(sig)} "
          f"(Binance budget = {SimConfig().rate_limit // SimConfig().orders_per_trade} trades per window)")
    rows = []
    for fee in (20.0, 10.0):
        cfg = SimConfig(fee_rt_bps=fee, hold_min=a.hold, delay_base_sec=a.delay)
        rows.append(summarise(run_broker(sig, mkt, cfg), f"all, fee {fee:.0f}"))
    if a.plant is not None:
        s2 = plant_edge(sig, a.plant, a.plant / 2, 0.5)
        cfg = SimConfig(fee_rt_bps=20.0, hold_min=a.hold, delay_base_sec=a.delay)
        rows.append(summarise(run_broker(s2, mkt, cfg), f"planted {a.plant:g}, fee 20"))
    print_table(rows)


if __name__ == "__main__":
    main()
