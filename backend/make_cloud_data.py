"""Builds a lightweight 18-coin, 6-month learn-period slice (Jun-Nov 2025) for Render deployment."""
import os
import pandas as pd
import core

CLOUD_DIR = os.path.join(core.HERE, "data_cloud")
SLICE_START = pd.Timestamp("2025-06-01", tz="UTC")


def main():
    os.makedirs(CLOUD_DIR, exist_ok=True)
    total_mb = 0.0
    for coin in core.UNIVERSE:
        src = os.path.join(core.DATA_DIR, f"{coin}_1m.parquet")
        df = pd.read_parquet(src, columns=["open_time", "open", "close", "tradable"])
        df = df[(df["open_time"] >= SLICE_START) & (df["open_time"] < core.CUTOFF)].reset_index(drop=True)
        core.assert_cutoff(df, coin)
        dst = os.path.join(CLOUD_DIR, f"{coin}_1m.parquet")
        df.to_parquet(dst, index=False)
        mb = os.path.getsize(dst) / (1024 * 1024)
        total_mb += mb
        print(f"Wrote {coin}_1m.parquet: {len(df):,} rows ({mb:.2f} MB)")
    print(f"\nDone! All {len(core.UNIVERSE)} coins saved to backend/data_cloud/ ({total_mb:.2f} MB total)")


if __name__ == "__main__":
    main()