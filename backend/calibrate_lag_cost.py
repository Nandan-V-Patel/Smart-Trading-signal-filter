# calibrate_lag_cost.py  (v2, learn-period months ONLY)
from pathlib import Path
import pandas as pd, numpy as np

LAGS = [0, 1, 2, 5, 10, 20, 30, 60]
MONTHS = {   # label: (folder with 1s parquet files, start, end)
    "2025-05": ("data-fetching/1s May 2025/clean", "2025-05-01", "2025-06-01"),  # calm
    "2025-10": ("data-fetching/1s Oct 2025/clean", "2025-10-01", "2025-11-01"),  # crash month
    "2025-10-10-crash": ("data-fetching/1s Oct 2025/clean", "2025-10-10 20:50", "2025-10-10 22:10"),
}   # Oct 2026 is deliberately absent (sealed test period)

def to_utc(df):
    if df.open_time.dt.tz is None:
        df["open_time"] = df.open_time.dt.tz_localize("UTC")
    return df

def lag_moves(path, start, end):
    df = to_utc(pd.read_parquet(path, columns=["open_time", "open", "close"]))
    df = df[(df.open_time >= start) & (df.open_time < end)].set_index("open_time")
    mins = df.index[df.index.second == 0]                                   # each candle close/open boundary
    base = df["close"].reindex(mins - pd.Timedelta(seconds=1)).values       # price at candle close
    out = {}
    for L in LAGS:
        fill = df["open"].reindex(mins + pd.Timedelta(seconds=L)).values    # price after waiting L seconds
        out[L] = (fill / base - 1) * 1e4                                    # move in bps
    return out

rows, vol1m = [], []
for month, (folder, s, e) in MONTHS.items():
    start, end = pd.Timestamp(s, tz="UTC"), pd.Timestamp(e, tz="UTC")
    assert end <= pd.Timestamp("2025-12-01", tz="UTC"), "Refusing: test-period data"
    files = sorted(Path(folder).glob("*_1s.parquet"))
    assert files, f"No 1s files found in {folder}"
    for f in files:
        sym = f.name.split("_")[0]
        for L, r in lag_moves(f, start, end).items():
            r = r[~np.isnan(r)]
            rows.append(dict(symbol=sym, month=month, lag_s=L, n=len(r),
                             mean_abs_bps=np.abs(r).mean(), std_bps=r.std(),
                             p95_abs_bps=np.percentile(np.abs(r), 95)))
        m1 = to_utc(pd.read_parquet(f"data/clean/{sym}_1m.parquet", columns=["open_time", "close"]))
        m1 = m1[(m1.open_time >= start) & (m1.open_time < end)]
        k_1m = (m1.close.pct_change().dropna() * 1e4).std() / np.sqrt(60)   # bps per sqrt(second) from 1m data
        vol1m.append(dict(month=month, symbol=sym, k_from_1m=k_1m))

res = pd.DataFrame(rows)
res.to_csv("data/lag_cost_learn.csv", index=False)
print("files used:", res.groupby("month").symbol.unique().to_dict())

print("\nSTD of price move (bps), per coin and lag")
print(res.pivot_table(index=["month", "symbol"], columns="lag_s", values="std_bps").round(2))
print("\nP95 of |move| (bps)")
print(res.pivot_table(index=["month", "symbol"], columns="lag_s", values="p95_abs_bps").round(2))

# k = std / sqrt(lag), per coin (median over lags 5..60), and the 1m-volatility check
g = res[res.lag_s >= 5].assign(k=lambda d: d.std_bps / np.sqrt(d.lag_s))
k = g.groupby(["month", "symbol"]).k.median().rename("k_from_1s").reset_index()
chk = k.merge(pd.DataFrame(vol1m), on=["month", "symbol"])
chk["ratio_1s_over_1m"] = chk.k_from_1s / chk.k_from_1m
print("\nk (bps per sqrt-second) and whether 1m volatility predicts it")
print(chk.round(3).to_string(index=False))