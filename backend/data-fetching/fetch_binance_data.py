#!/usr/bin/env python3
"""
fetch_binance_data.py
=====================
Downloads Binance public spot candle ("kline") data, verifies it, cleans it,
runs quality checks, and writes one clean file per coin plus a quality report.

WHAT IT DOES, IN ORDER
  1. DOWNLOAD  monthly zip files from data.binance.vision (free, no account).
               If the latest month is not published as a monthly file yet,
               it falls back to the daily files for that month.
  2. VERIFY    each zip against Binance's own .CHECKSUM file (detects corruption).
  3. READ      the zips, fix the timestamp unit (ms vs microseconds), sort by time.
  4. CLEAN     remove duplicates and impossible candles. Gaps are NOT filled
               (we never invent prices); they are only counted and reported.
  5. SAVE      data/clean/<SYMBOL>_<INTERVAL>.parquet  (compact, fast to load)
  6. REPORT    data/quality_report.csv and a printed summary table.

EXAMPLES
  # Main dataset: 20 coins, 1-minute candles, last 36 full months (defaults)
  python fetch_binance_data.py

  # Quick trial first (recommended): 2 coins, 2 months
  python fetch_binance_data.py --symbols BTCUSDT ETHUSDT --start 2026-09 --end 2026-10

  # Fine-grained data: 1-second candles for a few coins and one month
  python fetch_binance_data.py --interval 1s --symbols BTCUSDT ETHUSDT SOLUSDT --start 2026-10 --end 2026-10

Safe to re-run: files already downloaded and verified are not downloaded again.
"""

import argparse
import datetime as dt
import hashlib
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

# --------------------------------------------------------------------------
# SETTINGS (you can change these, or override with command-line options)
# --------------------------------------------------------------------------
BASE_URL = "https://data.binance.vision/data/spot"

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT",
    "LTCUSDT", "TRXUSDT", "ATOMUSDT", "UNIUSDT", "NEARUSDT",
    "ETCUSDT", "BCHUSDT", "XLMUSDT", "FILUSDT", "AAVEUSDT",
]

# The 12 columns Binance puts in every candle file, in order.
RAW_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
# The columns we keep (close_time and "ignore" add nothing for us).
KEEP_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote",
]

# Length of one candle, used to detect missing candles.
STEP = {"1s": "1s", "1m": "1min", "3m": "3min", "5m": "5min",
        "15m": "15min", "30m": "30min", "1h": "1h"}

# A single-candle price jump bigger than this is flagged as "extreme" (for review).
JUMP_THRESHOLD = {"1s": 0.03, "1m": 0.10}
DEFAULT_JUMP = 0.15


# --------------------------------------------------------------------------
# SMALL HELPERS
# --------------------------------------------------------------------------
def parse_month(text):
    """'2026-09' -> (2026, 9)"""
    y, m = text.split("-")
    return int(y), int(m)


def shift_month(ym, k):
    """Move a (year, month) forward/backward by k months."""
    y, m = ym
    idx = y * 12 + (m - 1) + k
    return idx // 12, idx % 12 + 1


def month_list(start, end):
    out, cur = [], start
    while cur <= end:
        out.append(cur)
        cur = shift_month(cur, 1)
    return out


def make_session():
    """HTTP session that automatically retries on temporary server problems."""
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=16))
    return s


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# STEP 1 + 2: DOWNLOAD AND VERIFY
# --------------------------------------------------------------------------
def fetch(session, url, dest):
    """Download url to dest. Returns 'ok', 'missing' (404) or 'error'.
    If dest already exists it is reused (this is what makes re-runs fast)."""
    if dest.exists() and dest.stat().st_size > 0:
        return "ok"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        with session.get(url, stream=True, timeout=60) as r:
            if r.status_code == 404:
                return "missing"
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.replace(dest)
        return "ok"
    except requests.RequestException:
        tmp.unlink(missing_ok=True)
        return "error"


def get_verified(session, url, dest):
    """Download a zip and check it against its .CHECKSUM file.
    Returns 'ok', 'ok_no_checksum', 'missing', 'error' or 'bad_checksum'."""
    status = fetch(session, url, dest)
    if status != "ok":
        return status
    checksum_file = dest.with_name(dest.name + ".CHECKSUM")
    if fetch(session, url + ".CHECKSUM", checksum_file) == "ok":
        expected = checksum_file.read_text().split()[0].lower()
        if sha256_of(dest) != expected:
            dest.unlink(missing_ok=True)          # delete the damaged file so a
            checksum_file.unlink(missing_ok=True)  # re-run downloads it again
            return "bad_checksum"
        return "ok"
    return "ok_no_checksum"


def download_month(session, raw_dir, symbol, interval, ym, today):
    """Get all files for one coin-month. Returns (list_of_zip_paths, info_dict)."""
    y, m = ym
    info = {"missing": False, "bad_checksum": 0, "errors": 0, "partial": False}
    files = []
    folder = raw_dir / symbol / interval
    try:
        name = f"{symbol}-{interval}-{y}-{m:02d}.zip"
        url = f"{BASE_URL}/monthly/klines/{symbol}/{interval}/{name}"
        status = get_verified(session, url, folder / name)
        if status in ("ok", "ok_no_checksum"):
            return [folder / name], info
        if status == "bad_checksum":
            info["bad_checksum"] += 1
        if status == "error":
            info["errors"] += 1

        # Monthly file not available. For recent months, try the daily files.
        first_day = dt.date(y, m, 1)
        last_day = (first_day + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
        recent = (today - last_day).days <= 45
        if status == "missing" and recent:
            day, got = first_day, 0
            stop = min(last_day, today - dt.timedelta(days=1))
            while day <= stop:
                dname = f"{symbol}-{interval}-{day.isoformat()}.zip"
                durl = f"{BASE_URL}/daily/klines/{symbol}/{interval}/{dname}"
                ds = get_verified(session, durl, folder / dname)
                if ds in ("ok", "ok_no_checksum"):
                    files.append(folder / dname)
                    got += 1
                elif ds == "bad_checksum":
                    info["bad_checksum"] += 1
                elif ds == "error":
                    info["errors"] += 1
                day += dt.timedelta(days=1)
            if got == 0:
                info["missing"] = True
            elif got < (stop - first_day).days + 1:
                info["partial"] = True
        elif status == "missing":
            info["missing"] = True
    except Exception:  # never let one bad file crash the whole run
        info["errors"] += 1
    return files, info


# --------------------------------------------------------------------------
# STEP 3: READ A ZIP FILE
# --------------------------------------------------------------------------
def read_zip(path):
    """Read one zip into a DataFrame with proper types and UTC timestamps."""
    with zipfile.ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, header=None, names=RAW_COLUMNS)
    # Some files may start with a text header row: turn everything into numbers
    # and drop any row that is not numeric.
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["open_time"])
    if df.empty:
        return df
    # Timestamp unit: milliseconds (about 1.7e12) vs microseconds (about 1.7e15).
    # Binance switched spot data to microseconds from January 2025.
    unit = "us" if df["open_time"].median() > 1e14 else "ms"
    df["open_time"] = pd.to_datetime(df["open_time"].astype("int64"), unit=unit, utc=True)
    return df[KEEP_COLUMNS]


# --------------------------------------------------------------------------
# STEP 4: CLEAN AND CHECK
# --------------------------------------------------------------------------
def clean_and_check(df, interval):
    """Returns (clean_df, stats). Does NOT fill gaps."""
    stats = {}
    step = pd.Timedelta(STEP[interval])

    df = df.sort_values("open_time")
    stats["duplicates_removed"] = int(df.duplicated("open_time").sum())
    df = df.drop_duplicates("open_time", keep="last")

    # Impossible candles: missing values, non-positive prices, negative volume,
    # or High/Low that contradict Open/Close.
    price_cols = ["open", "high", "low", "close"]
    bad = df[price_cols + ["volume"]].isna().any(axis=1)
    bad |= (df[price_cols] <= 0).any(axis=1)
    bad |= df["volume"] < 0
    bad |= df["high"] < df["low"]
    bad |= df["high"] < df[["open", "close"]].max(axis=1)
    bad |= df["low"] > df[["open", "close"]].min(axis=1)
    stats["bad_rows_removed"] = int(bad.sum())
    df = df[~bad].copy()

    # Zero-volume candles: nothing traded, so the price is not a real trade price.
    df["tradable"] = df["volume"] > 0
    stats["zero_volume_rows"] = int((~df["tradable"]).sum())

    stats["rows"] = len(df)
    if len(df) < 2:
        stats.update(first=None, last=None, expected_rows=0, missing_rows=0,
                     missing_pct=0.0, n_gaps=0, largest_gap_candles=0,
                     extreme_moves=0, max_move_pct=0.0)
        return df, stats

    first, last = df["open_time"].iloc[0], df["open_time"].iloc[-1]
    expected = int((last - first) / step) + 1
    diffs = df["open_time"].diff()
    gap_mask = diffs > step
    stats["first"] = first.strftime("%Y-%m-%d %H:%M")
    stats["last"] = last.strftime("%Y-%m-%d %H:%M")
    stats["expected_rows"] = expected
    stats["missing_rows"] = expected - len(df)
    stats["missing_pct"] = round(100 * (expected - len(df)) / expected, 3)
    stats["n_gaps"] = int(gap_mask.sum())
    stats["largest_gap_candles"] = int(((diffs / step) - 1).max())

    # Extreme one-candle moves (only between consecutive candles, never across a gap).
    ret = df["close"].pct_change().where(diffs == step)
    thr = JUMP_THRESHOLD.get(interval, DEFAULT_JUMP)
    stats["extreme_moves"] = int((ret.abs() > thr).sum())
    stats["max_move_pct"] = round(float(ret.abs().max() * 100), 2) if ret.notna().any() else 0.0
    return df.reset_index(drop=True), stats


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    today = dt.date.today()
    last_full = today.replace(day=1) - dt.timedelta(days=1)
    default_end = (last_full.year, last_full.month)
    default_start = shift_month(default_end, -35)  # 36 months in total

    ap = argparse.ArgumentParser(description="Download and quality-check Binance spot candles.")
    ap.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS, help="e.g. BTCUSDT ETHUSDT")
    ap.add_argument("--interval", default="1m", choices=list(STEP), help="candle size (default 1m)")
    ap.add_argument("--start", default="%d-%02d" % default_start, help="first month, YYYY-MM")
    ap.add_argument("--end", default="%d-%02d" % default_end, help="last month, YYYY-MM")
    ap.add_argument("--out", default="data", help="output folder (default: data)")
    ap.add_argument("--workers", type=int, default=6, help="parallel downloads (default 6)")
    args = ap.parse_args()

    start, end = parse_month(args.start), parse_month(args.end)
    months = month_list(start, end)
    out = Path(args.out)
    raw_dir, clean_dir = out / "raw", out / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    session = make_session()

    print(f"Coins: {len(args.symbols)} | interval: {args.interval} | "
          f"months: {args.start} to {args.end} ({len(months)}) | output: {out.resolve()}")

    # ---- download everything in parallel -------------------------------
    collected = {s: {"files": [], "missing_months": [], "bad_checksum": 0, "errors": 0}
                 for s in args.symbols}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_month, session, raw_dir, s, args.interval, ym, today): (s, ym)
                   for s in args.symbols for ym in months}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            sym, ym = futures[fut]
            files, info = fut.result()
            c = collected[sym]
            c["files"].extend(files)
            c["bad_checksum"] += info["bad_checksum"]
            c["errors"] += info["errors"]
            if info["missing"] or info["partial"]:
                c["missing_months"].append("%d-%02d%s" % (ym[0], ym[1], "(partial)" if info["partial"] else ""))

    # ---- read, clean, check, save ---------------------------------------
    rows = []
    for sym in tqdm(args.symbols, desc="Cleaning"):
        c = collected[sym]
        row = {"symbol": sym}
        if not c["files"]:
            row.update(rows=0, verdict="NO DATA", months_unavailable=len(c["missing_months"]),
                       checksum_failures=c["bad_checksum"], download_errors=c["errors"])
            rows.append(row)
            continue
        frames = [read_zip(p) for p in sorted(c["files"])]
        df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
        df, stats = clean_and_check(df, args.interval)
        df.to_parquet(clean_dir / f"{sym}_{args.interval}.parquet", index=False)

        row.update(stats)
        row["months_unavailable"] = len(c["missing_months"])
        row["unavailable_list"] = " ".join(sorted(c["missing_months"]))
        row["checksum_failures"] = c["bad_checksum"]
        row["download_errors"] = c["errors"]
        issues = []
        if stats["missing_pct"] > 0.5:
            issues.append("gaps")
        if stats["bad_rows_removed"] > 0.0001 * max(stats["rows"], 1):
            issues.append("bad rows")
        if c["missing_months"]:
            issues.append("months missing")
        if c["bad_checksum"] or c["errors"]:
            issues.append("re-run script")
        row["verdict"] = "OK" if not issues else "REVIEW: " + ", ".join(issues)
        rows.append(row)

    report = pd.DataFrame(rows)
    report_path = out / f"quality_report_{args.interval}.csv"
    report.to_csv(report_path, index=False)

    show = ["symbol", "first", "last", "rows", "missing_pct", "n_gaps", "largest_gap_candles",
            "duplicates_removed", "bad_rows_removed", "zero_volume_rows", "extreme_moves",
            "max_move_pct", "months_unavailable", "verdict"]
    show = [c for c in show if c in report.columns]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== QUALITY REPORT ===")
    print(report[show].to_string(index=False))
    print(f"\nClean files : {clean_dir.resolve()}")
    print(f"Full report : {report_path.resolve()}")
    if any(r.get("verdict", "").startswith("REVIEW") or r.get("verdict") == "NO DATA" for r in rows):
        print("Some coins need a look: see the 'verdict' column. Network problems are fixed by simply re-running.")


if __name__ == "__main__":
    main()
