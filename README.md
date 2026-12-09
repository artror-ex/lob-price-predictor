# BTCUSDT High-Frequency Limit Order Book (LOB) Price Predictor

An end-to-end quantitative machine learning pipeline that ingests live Level-2 order book snapshots from Binance, engineers static liquidity and dynamic order-flow signals, and predicts 5-second forward mid-price direction (`target_up`).

---

## Project Architecture

    lob-price-predictor/
    ├── data/
    │   ├── lob_batch_180.csv            # Initial 180-snapshot prototype batch
    │   ├── lob_features_ready.csv       # Engineered features (175 rows)
    │   ├── lob_batch_800.csv            # Expanded 800-snapshot dataset (~13.5 mins @ 1Hz)
    │   └── lob_features_ready_800.csv   # Static + dynamic feature set (792 rows)
    └── notebook/
        ├── 01_collect_orderbook.ipynb   # Live Binance REST API (/api/v3/depth) ingestion
        ├── 02_features.ipynb            # Order-book feature engineering & 5s target labeling
        └── 03_train_baseline.ipynb      # Chronological validation: Logistic Regression vs. LightGBM

---

## Engineered Features

* **Static Liquidity & Imbalance:**
  * `spread`: Best ask minus best bid ($P_{\text{ask}} - P_{\text{bid}}$).
  * `top_imbalance`: Level-1 volume imbalance $\frac{Q_{\text{bid}} - Q_{\text{ask}}}{Q_{\text{bid}} + Q_{\text{ask}}}$.
  * `depth5_bid_qty`, `depth5_ask_qty`, `depth5_imbalance`: Cumulative volume and imbalance across the top 5 price levels.
* **Dynamic Order-Flow & Momentum Signals:**
  * `micro_price` & `micro_price_drift`: Volume-weighted fair value tilt away from `mid_price`.
  * `top_imb_diff_1`, `top_imb_diff_3`, `depth5_imb_diff_3`: 1-second and 3-second order-book imbalance momentum.
  * `ofi_top` & `ofi_roll_3`: Cont–Kukanov–Stoikov Order Flow Imbalance measuring net order arrivals vs. cancellations at the top of book.

---

## Experimental Results & Key Takeaways

All models were evaluated using a strict **chronological 80/20 train-test split** (no random shuffling) to prevent look-ahead leakage across overlapping 5-second horizons.

### 1. Model Comparison (800-Row Dataset, 159 Test Snapshots)

| Model | Test Accuracy | Test ROC-AUC | Upward Precision | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression (`StandardScaler`)** | **52.8%** | **0.563** | **55.0%** | Smooth linear boundary generalizes cleanly across noisy 1Hz snapshots |
| **LightGBM (`max_depth=3`)** | 49.1% | 0.510 | 51.0% | Tree splits overfit regime-specific BTC depth levels despite ranking `top_imb_diff_1` #1 |

### 2. High-Confidence Probability Threshold Tuning

Rather than trading every second at a coin-flip cutoff (`prob >= 0.50`), filtering signals by model confidence steadily increases directional win rate against a `51.9%` baseline up-rate:

| Probability Threshold | Trades Taken (out of 158) | Win Precision | Edge vs. Base Rate (`51.9%`) |
| :---: | :---: | :---: | :---: |
| `>= 0.50` | 81 | 54.3% | +2.4% |
| `>= 0.54` | 59 | 59.3% | +7.4% |
| **`>= 0.57`** | **27** | **63.0%** | **+11.1%** |
| `>= 0.60` | 3 | 66.7% | +14.8% |

---

## Key Research Lessons

1. **Sample Size & Regime Normalization:** On a 35-snapshot test window (`lob_batch_180.csv`), Logistic Regression scored `71.4%` accuracy (`0.671` ROC-AUC) due to a short-term directional drift. Expanding to `800` snapshots revealed the true out-of-sample signal-to-noise ratio (`0.563` ROC-AUC).
2. **Linear Regularization Beats Trees on High-Noise Microstructure:** In 1-second LOB snapshots, raw volume thresholds shift rapidly across market regimes. Regularized linear models paired with dynamic imbalance momentum (`top_imb_diff_1`) and probability threshold filtering outperform shallow gradient-boosted trees.

---

## How to Run

1. Install dependencies:

       pip install pandas numpy requests scikit-learn lightgbm

2. Run `notebook/01_collect_orderbook.ipynb` to capture live BTCUSDT snapshots into `data/`.
3. Run `notebook/02_features.ipynb` to generate static and dynamic order-book features.
4. Run `notebook/03_train_baseline.ipynb` to reproduce the chronological benchmark and confidence threshold sweep.