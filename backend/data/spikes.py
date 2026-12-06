import pandas as pd
from pathlib import Path

THRESHOLD = 0.10   # flag one-minute moves bigger than 10%
out = []
for f in sorted(Path("data/clean").glob("*_1m.parquet")):
    sym = f.stem.split("_")[0]
    df = pd.read_parquet(f).reset_index(drop=True)
    ret = df["close"].pct_change().where(df["open_time"].diff() == pd.Timedelta("1min"))
    for i in ret.index[ret.abs() > THRESHOLD]:
        prev, now = df["close"][i - 1], df["close"][i]
        later = df["close"][min(i + 10, len(df) - 1)]
        out.append(dict(symbol=sym, time=df["open_time"][i], move_pct=round(ret[i] * 100, 1),
                        volume=df["volume"][i], n_trades=df["n_trades"][i],
                        recovered_in_10min=abs(later - prev) < 0.5 * abs(now - prev)))
if not out:
    print("No spikes found."); raise SystemExit
s = pd.DataFrame(out)
s["coins_spiking_same_minute"] = s.groupby("time")["symbol"].transform("count")
s = s.sort_values("move_pct", key=abs, ascending=False)
s.to_csv("data/spikes.csv", index=False)
print(s.head(15).to_string(index=False))
