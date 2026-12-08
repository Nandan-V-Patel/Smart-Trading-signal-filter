"""All scenario parameters of the pretend broker in ONE place (frozen dataclass).

Units: money in bps (1 bps = 0.01%), time in seconds unless the name says _min.
Use cfg.with_(fee_rt_bps=10, delay_base_sec=60) to make a changed copy.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SimConfig:
    fee_rt_bps: float = 20.0        # round-trip fee. 20 = Binance.com base, 10 = optimistic scenario
    delay_base_sec: float = 0.0     # fixed delay between signal and order reaching the exchange
    jitter_median_sec: float = 0.5  # lognormal jitter: median size (seconds)
    jitter_sigma: float = 0.8       # lognormal shape: bigger = more rare, large delays
    k_bps_sqrt_s: float = 1.4       # slippage noise std = k*sqrt(seconds of sub-minute delay); calm SOL 1.4, crash 16
    tau_min: float = 30.0           # decay time of a PLANTED edge: edge*exp(-lag_min/tau). <=0 or inf = no decay
    hold_min: int = 15              # holding time h (minutes)
    rate_window_sec: int = 10       # fixed-window rate limit (Binance: 10 s)
    rate_limit: int = 50            # orders per window (Binance documented: 50). 0 = no limit
    orders_per_trade: int = 2       # a trade uses an entry and an exit order of the budget
    rate_policy: str = "drop"       # "drop" or "retry" (wait for the next window)
    max_retry_windows: int = 6      # retry policy: give up (drop) after this many windows
    max_open: int = 0               # capital cap = max simultaneous positions (unit size each). 0 = no cap
    one_per_coin: bool = True       # at most one open position per coin
    seed: int = 0                   # Monte Carlo seed (jitter + slippage noise)

    def with_(self, **kw):
        return replace(self, **kw)
