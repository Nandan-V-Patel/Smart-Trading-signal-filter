"""Pretend broker. Input: a set of signals (already chosen by a filter) + market prices.
Per signal: rate limit -> delay (base + lognormal jitter) -> fill at open of the fill minute
(never in an untradable minute) -> capital cap -> exit hold_min minutes later -> fees.
Random numbers are indexed by signal id, so different filters see the SAME noise per signal
(common random numbers: fair comparisons)."""
import heapq
from dataclasses import dataclass
import numpy as np

FILLED, DROP_RATE, REJ_CAP, REJ_NOFILL, END_DATA = range(5)
STATUS_NAMES = ["filled", "dropped_rate", "rejected_capital", "rejected_untradable", "end_of_data"]


@dataclass
class Market:
    coins: list
    open: list
    tradable: list
    close: list
    nxt: list      # nxt[c][i] = first tradable minute index >= i (n if none)
    n: int

    @classmethod
    def build(cls, coins, opens, closes, tradables):
        n = len(opens[0])
        nxt = []
        for tr in tradables:
            tr = np.asarray(tr, bool)
            idx = np.where(tr, np.arange(n), n)
            nxt.append(np.minimum.accumulate(idx[::-1])[::-1])
        f = lambda L: [np.asarray(a, float) for a in L]
        return cls(list(coins), f(opens), [np.asarray(t, bool) for t in tradables], f(closes), nxt, n)


@dataclass
class Signals:
    coin: np.ndarray       # coin index into Market.coins
    idx: np.ndarray        # candle index whose CLOSE produced the signal
    side: np.ndarray       # +1 buy / -1 sell (sell = short in the simulation)
    strength: np.ndarray   # visible feature the filter may use
    edge: np.ndarray       # HIDDEN planted edge in bps (0 = none). Filters must never read this.
    sid: np.ndarray        # unique id (keeps random numbers fixed under filtering)
    n_all: int             # size of the full table (for random numbers)

    def __len__(self):
        return len(self.coin)

    def take(self, mask):
        return Signals(self.coin[mask], self.idx[mask], self.side[mask], self.strength[mask],
                       self.edge[mask], self.sid[mask], self.n_all)


def _rate_limit(t_sig, cfg):
    """Fixed-window counter. Returns (send_time_sec, dropped_mask)."""
    n = len(t_sig)
    send = t_sig.astype(float).copy()
    dropped = np.zeros(n, bool)
    if cfg.rate_limit <= 0 or n == 0:
        return send, dropped
    cap = max(1, cfg.rate_limit // cfg.orders_per_trade)   # trades per window
    win = float(cfg.rate_window_sec)
    retries = np.zeros(n, np.int64)
    while True:
        act = np.flatnonzero(~dropped)
        if act.size == 0:
            break
        order = act[np.lexsort((act, -retries[act], send[act]))]  # by send time, retried first
        w = np.floor(send[order] / win).astype(np.int64)
        starts = np.flatnonzero(np.r_[True, w[1:] != w[:-1]])
        first = np.repeat(starts, np.diff(np.r_[starts, len(w)]))
        over = (np.arange(len(w)) - first) >= cap
        if not over.any():
            break
        o = order[over]
        if cfg.rate_policy == "drop":
            dropped[o] = True
            break
        retries[o] += 1
        giveup = retries[o] > cfg.max_retry_windows
        dropped[o[giveup]] = True
        keep = o[~giveup]
        send[keep] = (np.floor(send[keep] / win) + 1) * win
    return send, dropped


def run_broker(sig, mkt, cfg):
    n = len(sig)
    status = np.zeros(n, np.int8)
    gross = np.full(n, np.nan)
    delay = np.full(n, np.nan)
    ent = np.full(n, -1, np.int64)
    ext = np.full(n, -1, np.int64)
    if n:
        z = np.random.default_rng(cfg.seed).standard_normal((2, sig.n_all))
        jit = cfg.jitter_median_sec * np.exp(cfg.jitter_sigma * z[0][sig.sid])
        t_sig = (sig.idx + 1) * 60.0                    # candle idx closes at (idx+1) minutes
        send, dropped = _rate_limit(t_sig, cfg)
        status[dropped] = DROP_RATE
        fill = send + cfg.delay_base_sec + jit
        fmin = np.floor(fill / 60.0).astype(np.int64)   # fill at the OPEN of this minute
        rem = fill - 60.0 * fmin
        lag_min = (fill - t_sig) / 60.0
        delay[~dropped] = (fill - t_sig)[~dropped]
        h = cfg.hold_min
        for c in np.unique(sig.coin):
            m = np.flatnonzero((sig.coin == c) & ~dropped)
            e = fmin[m]
            end = e + h >= mkt.n
            status[m[end]] = END_DATA
            m, e = m[~end], e[~end]
            bad = ~mkt.tradable[c][e]
            status[m[bad]] = REJ_NOFILL
            m, e = m[~bad], e[~bad]
            x = mkt.nxt[c][e + h]                       # exit: next tradable minute
            end2 = x >= mkt.n
            status[m[end2]] = END_DATA
            m, e, x = m[~end2], e[~end2], x[~end2]
            g = sig.side[m] * (mkt.open[c][x] / mkt.open[c][e] - 1.0) * 1e4
            g = g + cfg.k_bps_sqrt_s * np.sqrt(rem[m]) * z[1][sig.sid[m]]
            if np.any(sig.edge[m] != 0):
                dec = np.exp(-lag_min[m] / cfg.tau_min) if cfg.tau_min > 0 else 1.0
                g = g + sig.edge[m] * dec
            gross[m], ent[m], ext[m] = g, e, x
        if cfg.max_open > 0 or cfg.one_per_coin:        # capital cap, in order of fill time
            cand = np.flatnonzero(status == FILLED)
            cand = cand[np.argsort(fill[cand], kind="stable")]
            heap, open_n, busy = [], 0, {}
            E, X, C = ent.tolist(), ext.tolist(), sig.coin.tolist()
            for i in cand.tolist():
                while heap and heap[0][0] <= E[i]:
                    _, cc = heapq.heappop(heap)
                    open_n -= 1
                    busy[cc] = False
                if (cfg.one_per_coin and busy.get(C[i], False)) or (cfg.max_open and open_n >= cfg.max_open):
                    status[i] = REJ_CAP
                    continue
                heapq.heappush(heap, (X[i], C[i]))
                open_n += 1
                busy[C[i]] = True
    f = status == FILLED
    gross[~f] = np.nan
    ent[~f] = -1
    ext[~f] = -1
    net = np.where(f, gross - cfg.fee_rt_bps, np.nan)
    return dict(status=status, gross=gross, net=net, delay_s=delay, entry_idx=ent, exit_idx=ext,
                sid=sig.sid, coin=sig.coin, side=sig.side)
