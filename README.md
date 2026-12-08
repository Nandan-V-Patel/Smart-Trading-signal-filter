# Smart Trading Signal Generator with Constraint-Aware Optimisation

**Causal Multi-Asset Execution Simulator, Pre-Trade Signal Gatekeeper, and Interactive Analytics Platform**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![NumPy / Pandas / SciPy](https://img.shields.io/badge/NumPy%20%7C%20Pandas%20%7C%20SciPy-Vectorized%20Engine-013243)](https://numpy.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/javascript/)
[![18-Coin Binance Dataset](https://img.shields.io/badge/Binance%20Spot-18%20USDT%20Pairs%20%E2%80%A2%2036%20Months-F0B90B?logo=binance&logoColor=black)](https://data.binance.vision/)

---

## Project Overview & Problem Statement

Standard moving-average and technical backtests assume instant, frictionless fills on infinite capital—an assumption that breaks down immediately in live multi-asset execution:

- **Round-trip fees ($c_{\text{fee}}$):** Fixed exchange taker/maker costs (e.g., 20 bps round-trip) wipe out thin-edge signals.
- **Execution latency & right-skewed jitter ($\delta_i$):** Network and matching-engine delays shift fills past the candle close.
- **$\sqrt{\delta}$-scaled slippage volatility:** Empirical 1-second Binance spot calibration confirms price drift noise grows with $\sqrt{\delta}$ ($k \approx 1.4\text{ bps}/\sqrt{\text{s}}$ in calm regimes, surging to $k \approx 11.8\text{–}16.7\text{ bps}/\sqrt{\text{s}}$ during the Oct 10, 2025 crash window).
- **10s broker order-rate limits:** Sending unfiltered bursts across 18 coins hits exchange rate caps (dropping excess signals or compounding retry delays).
- **Portfolio concurrency caps:** Limited open position slots force naive strategies to drop high-conviction signals arriving while capital is tied up in low-conviction trades.

### Our Solution: Pre-Trade Constraint-Aware Gatekeeper

Instead of broadcasting every raw crossover (`Send-All`), our **Greedy Constraint-Aware Filter** scores each candidate signal out-of-fold using strictly causal features up to candle close $t$, estimating expected net utility after fees and delay-risk penalties:

$$v_i = \hat{\mu}_i - c_{\text{fee}} - \lambda k \sqrt{\mathbb{E}[\delta_i]}$$

Signals with $v_i \le \text{hurdle}$ are suppressed before reaching the broker, and remaining positive-EV candidates are allocated greedily across open capital slots and 10-second rate-limit budgets.

---

## Key Empirical Results (18 USDT Pairs, 36 Months)

All calibration and out-of-fold edge modeling use the **Learn Period (Dec 2023 – Nov 2025)** strictly before `2025-12-01 UTC`, evaluated once on the **Frozen Sealed Test Year (Dec 2025 – Nov 2026)**. *(Values in basis points of one unit-size trade; 1 bps = 0.01%.)*

### Learn Period (Dec 2023 – Nov 2025, 20 Monte Carlo Seeds)

| Regime | Policy | Filled Trades | Net / Trade (bps) | Net Total (bps) | Hit Rate | Loss Avoided vs. Send-All |
|---|---|---:|---:|---:|---:|---:|
| **1. Real MA (No Edge)** | `send_all` | 124,916 | -20.04 | -2,502,704 | 24.7% | — |
| | `greedy_filter` | **0** | **0.00** | **0** | — | **+2,502,704 bps** |
| **2. Mixture Sweet Spot** | `send_all` | 124,916 | -12.98 | -1,621,330 | 31.2% | — |
| | `naive_filter` | 26,176 | +5.81 | +152,029 | 53.0% | +1,773,359 bps |
| | `greedy_filter` | **26,191** | **+5.67** | **+148,391** | **53.0%** | **+1,769,721 bps** |
| **3. Upper Boundary (Loose Caps)** | `send_all` | 268,419 | +28.10 | +7,541,875 | 75.4% | — |
| | `greedy_filter` | **268,367** | **+28.10** | **+7,541,596** | **75.4%** | -279 bps |

### Frozen Sealed Test Year (Dec 2025 – Nov 2026, 25 Monte Carlo Seeds)

| Regime | Policy | Filled Trades | Net / Trade (bps) | Net Total (bps) | Hit Rate | Loss Avoided vs. Send-All |
|---|---|---:|---:|---:|---:|---:|
| **1. Real MA (No Edge)** | `send_all` | 130,936 | -20.15 | -2,637,794 | 19.4% | — |
| | `greedy_filter` | **0** | **0.00** | **0** | — | **+2,637,794 bps** |
| **2. Mixture Sweet Spot** | `send_all` | 130,936 | -13.21 | -1,729,994 | 27.3% | — |
| | `naive_filter` | 15,920 | +8.62 | +137,266 | 55.4% | +1,867,260 bps |
| | `greedy_filter` | **15,925** | **+8.56** | **+136,287** | **55.4%** | **+1,866,281 bps** |
| **3. Upper Boundary (Loose Caps)** | `send_all` | 271,596 | +27.32 | +7,420,917 | 77.5% | — |
| | `greedy_filter` | **270,825** | **+27.33** | **+7,402,096** | **77.5%** | -18,822 bps |
| **4. Crash-Noise Stress ($k = 16.0\text{ bps}/\sqrt{\text{s}}$)** | `send_all` | 130,936 | -13.21 | -1,729,295 | 29.8% | — |
| | `greedy_filter` | **15,925** | **+8.57** | **+136,539** | **55.1%** | **+1,865,835 bps** |

---

## System Architecture & 5-Tab Web Platform

```text
+----------------------+     +------------------------------+     +------------------------+     +---------------------------+
| Signal Replay Stream | --> | Constraint-Aware Gatekeeper  | --> |     Pretend Broker     | --> | Monte Carlo Scoreboard    |
|  18-coin 1m candles  |     |  Out-of-fold utility v_i     |     |  10s rate cap (drop /  |     |  + FastAPI + 5-Tab UI     |
|  Causal MA crossings |     |  Greedy slot & rate budget   |     |  retry), jitter, caps  |     |  Plotly equity & funnels  |
+----------------------+     +------------------------------+     +------------------------+     +---------------------------+
```

### Interactive 5-Tab Dashboard (`frontend/`)

1. **Live Equity Simulator:** Interactive sliders for universe size, time window, fees, delay/jitter, slippage volatility $k$, rate limits, capital slots, and risk penalty $\lambda$, plus 7 one-click scenario presets (`Real MA`, `Mixture Sweet Spot`, `Break-Even`, `Tight Rate Cap`, `High Delay`, `Oct 10 Crash`, `Upper Boundary`).
2. **Filter & Bottleneck Breakdown:** Live signal attrition stacked bar chart (Filled vs. Skipped vs. Rate-Dropped vs. Capital-Rejected), Greedy-minus-Naive spread curve, and automated bottleneck diagnostics.
3. **Data & Null Calibration:** 1-second empirical $\sqrt{\delta}$ slippage scaling plots, null-calibrated IC comparisons (`random_walk` and `block_shuffle` benchmarks), and the 18-coin universe registry.
4. **18-Coin Paper & Sealed Results:** Reads saved multi-seed outputs (`regime_comparison.csv`, `sweeps.csv`, `sealed_final.csv`) with comparative Plotly bar charts and policy scoreboards.
5. **Architecture & Health:** Pipeline overview and live `/api/health` payload verifying `data_mode`, loaded coin count, cached signal tables, and the `2025-12-01` sealed-cutoff guard.

---

## Repository Structure

```text
Smart-Trading-signal-filter/
├── README.md
├── .gitignore
├── backend/
│   ├── app.py                   # FastAPI server + 3-tier dataset loader & /api/simulate
│   ├── core.py                  # Shared universe, cutoff guard, causal MA & forward returns
│   ├── broker.py                # Pretend broker (rate caps, lognormal jitter, capital slots)
│   ├── replay.py                # Market loader, signal builder & synthetic edge overlays
│   ├── policies.py              # Send-All, First-N, Top-N, Naive Filter, Greedy Filter
│   ├── montecarlo.py            # Multi-seed common-random-numbers Monte Carlo runner
│   ├── run_sweeps.py            # Learn-period regime & parameter sweep generator
│   ├── final_sealed.py          # One-shot evaluation on frozen sealed test year
│   ├── scoreboard.py            # Trade metrics, drawdown & loss-avoided summaries
│   ├── sim_config.py            # Simulation configuration dataclass
│   ├── make_cloud_data.py       # Builds lightweight 18-coin 6m slice for cloud deploy
│   ├── requirements_web.txt     # Minimal runtime dependencies for FastAPI/Render
│   ├── test_broker.py           # 23 broker, CRN, look-ahead & cutoff unit tests
│   ├── test_policies.py         # Policy & filter unit tests
│   ├── data_cloud/              # 18-coin 6-month (Jun-Nov 2025) learn-period parquets
│   └── results/
│       └── sim/                 # regime_comparison.csv, sweeps.csv, sealed_final.csv
└── frontend/
    ├── index.html               # 5-tab dashboard layout (Tailwind + Plotly CDN)
    ├── styles.css               # Custom theme & slider styling
    └── app.js                   # Dynamic API origin detection, AbortController & charts
```

---

## Quickstart (Local Setup, Tests & Cloud Deployment)

### 1. Local Virtual Environment & Install

**Windows (PowerShell):**
```powershell
python -m venv backend\venv
.\backend\venv\Scripts\python.exe -m pip install -r backend\requirements_web.txt
```

**macOS / Linux (bash):**
```bash
python3 -m venv backend/venv
./backend/venv/bin/python -m pip install -r backend/requirements_web.txt
```

### 2. Run Unit Tests

**Windows (PowerShell):**
```powershell
.\backend\venv\Scripts\python.exe backend\test_broker.py
.\backend\venv\Scripts\python.exe backend\test_policies.py
```

**macOS / Linux (bash):**
```bash
./backend/venv/bin/python backend/test_broker.py
./backend/venv/bin/python backend/test_policies.py
```

### 3. Launch Local Web App

```powershell
.\backend\venv\Scripts\uvicorn.exe backend.app:app --port 8000
```
Open `http://127.0.0.1:8000` in your browser. (`backend/app.py` automatically selects full 24m local data if `backend/data/clean/` exists, otherwise falls back to the 18-coin 6m slice in `backend/data_cloud/`.)

### 4. Deploy to Render

- **Build Command:**
  ```bash
  pip install -r backend/requirements_web.txt
  ```
- **Start Command:**
  ```bash
  uvicorn backend.app:app --host 0.0.0.0 --port $PORT
  ```
