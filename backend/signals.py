# signals.py
import numpy as np, pandas as pd

GRID = [(10, 30), (20, 60), (50, 200)]   # (fast, slow) in minutes, fixed in advance

def ma_crossover(df, fast, slow):
    """df = clean 1m candles for ONE coin. Uses only data up to each row's own close."""
    close = df["close"]
    sma_f = close.rolling(fast).mean()
    sma_s = close.rolling(slow).mean()
    score = (sma_f - sma_s) / sma_s * 1e4           # bps; >0 means fast is above slow
    side, prev = np.sign(score), np.sign(score).shift(1)
    event = pd.Series(0, index=df.index)
    event[(side > 0) & (prev <= 0)] = 1             # crossed up   -> buy
    event[(side < 0) & (prev >= 0)] = -1            # crossed down -> sell
    out = pd.DataFrame({"open_time": df["open_time"], "score": score, "event": event})
    out["signal_time"] = out["open_time"] + pd.Timedelta(minutes=1)   # known at candle close
    return out