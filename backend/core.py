"""core.py - shared building blocks for the IC extras (Step 3c). Learn period only."""
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data", "clean")
OUT_DIR = os.path.join(HERE, "results", "ic_extras")
CUTOFF = pd.Timestamp("2025-12-01", tz="UTC")
LEARN_START = pd.Timestamp("2023-12-01", tz="UTC")
CRASH_START = pd.Timestamp("2025-10-10 20:50", tz="UTC")
CRASH_END = pd.Timestamp("2025-10-10 22:10", tz="UTC")
UNIVERSE = [
    "AAVEUSDT", "ADAUSDT", "AVAXUSDT", "BCHUSDT", "BNBUSDT",
    "BTCUSDT", "DOGEUSDT", "DOTUSDT", "ETHUSDT", "FILUSDT",
    "LINKUSDT", "LTCUSDT", "NEARUSDT", "SOLUSDT", "TRXUSDT",
    "UNIUSDT", "XLMUSDT", "XRPUSDT",
]
GRID = [(10, 30), (20, 60), (50, 200)]
HORIZONS = [5, 15, 60, 240]
DELAYS = [0, 1, 2, 5]
VOL_WINDOW = 240
WEEK = 10080  # minutes in a week


def assert_cutoff(df, label=""):
    assert df["open_time"].max() < CUTOFF, f"{label}: data at/after sealed cutoff {CUTOFF}"


def load_arrays(coin, data_dir=None, drop_crash=False):
    """Learn-period arrays for one coin. t = minutes since 2023-12-01 (week = t // 10080)."""
    d = data_dir or os.environ.get("IC_DATA_DIR") or DATA_DIR
    for name in (f"{coin}_1m.parquet", f"{coin}_1m_2025_03_to_05.parquet"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            break
    else:
        raise FileNotFoundError(f"no parquet for {coin} in {d}")
    df = pd.read_parquet(p, columns=["open_time", "open", "close", "tradable"])
    df = df[df["open_time"] < CUTOFF].reset_index(drop=True)
    assert_cutoff(df, coin)
    ot = df["open_time"]
    t = ((ot - LEARN_START).dt.total_seconds().to_numpy() // 60).astype(np.int64)
    assert np.all(np.diff(t) == 1), f"{coin}: minutes are not consecutive"
    trad = df["tradable"].to_numpy(dtype=bool).copy()
    if drop_crash:
        trad[((ot >= CRASH_START) & (ot < CRASH_END)).to_numpy()] = False
    fold = (((ot.dt.year - 2023) * 12 + ot.dt.month - 12) // 4).to_numpy()
    return dict(t=t, week=t // WEEK, fold=fold, open=df["open"].to_numpy(float),
                close=df["close"].to_numpy(float), tradable=trad)


def forward_bps(open_p, tradable, delay, h):
    """(open[t+1+delay+h] / open[t+1+delay] - 1) * 1e4; NaN if entry/exit minute not tradable."""
    n = len(open_p)
    out = np.full(n, np.nan)
    e0, e1 = 1 + delay, 1 + delay + h
    m = n - e1
    if m <= 0:
        return out
    ok = tradable[e0:e0 + m] & tradable[e1:e1 + m]
    out[:m] = np.where(ok, (open_p[e1:e1 + m] / open_p[e0:e0 + m] - 1) * 1e4, np.nan)
    return out


def ma_score(close, fast, slow):
    """(SMA_fast - SMA_slow) / SMA_slow * 1e4. Uses closes up to and including t."""
    s = pd.Series(close)
    f = s.rolling(fast).mean().to_numpy()
    sl = s.rolling(slow).mean().to_numpy()
    return (f - sl) / sl * 1e4


def vol_bps(close, window=VOL_WINDOW):
    """Trailing std of 1-minute returns (bps) over `window` minutes, ending at t."""
    r = np.full(len(close), np.nan)
    r[1:] = (close[1:] / close[:-1] - 1) * 1e4
    return pd.Series(r).rolling(window).std().to_numpy()


def spearman(x, y):
    if len(x) < 3:
        return np.nan
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def make_null(close, kind, seed):
    """Fake prices with NO pattern. random_walk: iid Gaussian returns, same std as the coin.
    vol_walk: keeps the coin's real volatility clustering + fat tails, shuffles the
    direction (standardised returns permuted). Returns (open, close)."""
    rng = np.random.default_rng(seed)
    r = np.diff(np.log(close))
    if kind == "random_walk":
        r2 = rng.standard_normal(len(r)) * np.std(r)
    elif kind == "vol_walk":
        sig = pd.Series(r).rolling(1440, min_periods=240).std().shift(1).to_numpy()
        sig = np.where(np.isfinite(sig) & (sig > 0), sig, np.std(r))
        r2 = rng.permutation(r / sig) * sig
    else:
        raise ValueError(kind)
    c = close[0] * np.exp(np.r_[0.0, np.cumsum(r2)])
    o = np.r_[c[0], c[:-1]]
    return o, c
