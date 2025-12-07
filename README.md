STOCK VOLATILITY PREDICTION
A machine learning project comparing baseline and advanced ensemble models to forecast next-day volatility in tech stocks.

PROJECT OVERVIEW:
This project employs three distinct models:

    Baseline: Random Forest on AAPL (86.52% accuracy)
    Advanced: Ensemble (RF + XGBoost + LightGBM) on AAPL (86.89% accuracy)
    Multi-stock: Ensemble trained on 7 stocks (96%+ per-stock accuracy)

KEY FINDINGS: Single-stock models don't generalize well (69% on MSFT), but multi-stock training achieves 96%+ accuracy across all stocks.

TO BEGIN INSTALLATION:

In bash:
Create virtual environment & activate

- python -m venv venv
- source venv/bin/activate # macOS/Linux

Install dependencies:
pip install -r requirements.txt

RUNNING PIPELINE:

In bash:
Step 1: Download data
python 1_download_data.py

    Step 2: Train models
    python 2_train_baseline.py      # Baseline RF on AAPL
    python 3_train_advanced.py      # Advanced ensemble on AAPL

    Step 3: Test generalization (optional but recommended)
    python 4_test_new_stock.py      # Test AAPL model on MSFT

    Step 4: Multi-stock training
    python 5_train_on_multiple_stocks.py

    Step 5: Comprehensive analysis
    python 6_test_multistock_model.py       # Per-stock multi-stock model performance
    python 7_comprehensive_evaluation.py    # Error analysis and metrics
    python 8_bias_and_fairness_analysis.py  # Fairness evaluation

    Step 6: Optional - Model comparison plots
    python 9_model_comparison.py            # Generate comparison visualizations

    Step 7: Optional - Data diagnostics
    python diagnose_data.py # Inspect data splits and balance

LAUNCH DASHBOARD
In bash:
streamlit run ui/app.py

Open your browser and navigate to `http://localhost:8501`

PROJECT STRUCTURE:

stock_volatility/
├── data/raw/ # Stock CSVs (AAPL, MSFT, etc.)
├── src/ # Core modules (data processing, models)
├── models/ # Saved models and results
├── evaluation/ # Evaluation metrics and reports
├── ui/app.py # Streamlit dashboard
├── 1_download_data.py # Download stock data
├── 2_train_baseline.py # Train baseline RF
├── 3_train_advanced.py # Train advanced ensemble
├── 4_test_new_stock.py # Test on unseen stock (MSFT)
├── 6_train_on_multiple_stocks.py # Multi-stock training
├── 7_test_multistock_model.py # Evaluate multi-stock per stock
├── 8_comprehensive_evaluation.py # Error analysis
├── 9_bias_and_fairness_analysis.py # Fairness metrics
├── 10_model_comparison.py # Comparison visualizations
└── diagnose_data.py # Data diagnostics

RESULTS SUMMARY:

AAPL Test Set

| Model    | Accuracy | Precision | Recall | F1    |
| -------- | -------- | --------- | ------ | ----- |
| Baseline | 86.52%   | 0.844     | 0.905  | 0.873 |
| Advanced | 86.89%   | 0.859     | 0.891  | 0.875 |

Multi-Stock Performance

- Combined test accuracy: 84.63%
- Per-stock range: 95.16% – 96.74%
- Mean per-stock: 96.21% ± 0.48%
- Fairness: Low variance across stocks, classes, and sectors

FEATURES:

16 technical indicators including: Daily Return, Moving Averages (5/20/50), RSI, MACD, Bollinger Bands, ATR, ADX, CCI, Volume ratios

DASHBOARD

Three interactive tabs:

- Overview: Live predictions with risk assessment
- Model Performance: Baseline vs advanced comparison + per-stock metrics
- Bias & Fairness: Error analysis and fairness evaluation

LEARNINGS:

1. Single-stock models don't generalize (AAPL→MSFT drops from 87% to 69%)
2. Multi-stock training solves generalization (96%+ on all stocks)
3. Ensemble methods provide marginal but consistent improvements
4. Model is fair across stocks, classes, and volatility regimes

TROUBLESHOOTING:
Models not found?
Run training scripts 2, 3 and 5 first.

Feature dimension error?
Restart Streamlit after any code changes.

Data download fails?
Check internet connection or manually download CSVs.

NOTE: Large CSV and model files were removed to keep the submission under 100 MB.

AUTHOR:
Lisa Esther Saldanha
Deep Learning Project - 2025
