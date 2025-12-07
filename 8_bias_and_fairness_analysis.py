"""
Step 9: Bias & Fairness Analysis
Evaluates model for bias across different dimensions
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pickle
import json
import numpy as np
import pandas as pd
from data_processor import load_and_prepare_data
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

print("\n" + "="*70)
print("STEP 9: BIAS & FAIRNESS ANALYSIS")
print("="*70)

def extract_temporal_features(X):
    """Extract temporal features"""
    mean_f = np.mean(X, axis=1)
    std_f = np.std(X, axis=1)
    min_f = np.min(X, axis=1)
    max_f = np.max(X, axis=1)
    last_f = X[:, -1, :]
    trend_f = X[:, -1, :] - X[:, 0, :]
    
    slope_f = np.zeros((X.shape[0], X.shape[2]))
    for i in range(X.shape[2]):
        for j in range(X.shape[0]):
            x_vals = np.arange(X.shape[1])
            y_vals = X[j, :, i]
            slope = np.polyfit(x_vals, y_vals, 1)[0]
            slope_f[j, i] = slope
    
    q1 = np.mean(X[:, :X.shape[1]//4, :], axis=1)
    q2 = np.mean(X[:, X.shape[1]//4:X.shape[1]//2, :], axis=1)
    q3 = np.mean(X[:, X.shape[1]//2:3*X.shape[1]//4, :], axis=1)
    q4 = np.mean(X[:, 3*X.shape[1]//4:, :], axis=1)
    
    return np.hstack([mean_f, std_f, min_f, max_f, last_f, trend_f, slope_f, q1, q2, q3, q4])

def analyze_bias_and_fairness():
    """Comprehensive bias and fairness analysis"""
    
    print("\n[1/5] BIAS 1: Per-Stock Accuracy Variance")
    print("="*70)
    
    stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA']
    stock_accuracies = {}
    stock_metrics = {}
    
    # Load models
    rf_model = pickle.load(open('models/multistock_rf.pkl', 'rb'))
    xgb_model = pickle.load(open('models/multistock_xgb.pkl', 'rb'))
    lgb_model = pickle.load(open('models/multistock_lgb.pkl', 'rb'))
    scaler_features = pickle.load(open('models/multistock_scaler.pkl', 'rb'))
    
    for stock in stocks:
        csv_path = f'data/raw/{stock}.csv'
        if not os.path.exists(csv_path):
            continue
        
        X_all, y_all, _ = load_and_prepare_data(csv_path, augment=False)
        X_features = extract_temporal_features(X_all)
        X_scaled = scaler_features.transform(X_features)
        
        rf_proba = rf_model.predict_proba(X_scaled)[:, 1]
        xgb_proba = xgb_model.predict_proba(X_scaled)[:, 1]
        lgb_proba = lgb_model.predict_proba(X_scaled)[:, 1]
        
        ensemble_proba = (rf_proba * 0.4 + xgb_proba * 0.3 + lgb_proba * 0.3)
        y_pred = (ensemble_proba > 0.5).astype(int)
        
        acc = accuracy_score(y_all, y_pred)
        prec = precision_score(y_all, y_pred, zero_division=0)
        rec = recall_score(y_all, y_pred, zero_division=0)
        f1 = f1_score(y_all, y_pred, zero_division=0)
        
        stock_accuracies[stock] = acc
        stock_metrics[stock] = {'precision': prec, 'recall': rec, 'f1': f1}
    
    # Analyze variance
    accuracies = list(stock_accuracies.values())
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    max_acc = np.max(accuracies)
    min_acc = np.min(accuracies)
    max_diff = max_acc - min_acc
    
    print(f"\nAccuracy Across Stocks:")
    for stock, acc in sorted(stock_accuracies.items(), key=lambda x: x[1], reverse=True):
        deviation = acc - mean_acc
        print(f"  {stock}: {acc*100:.2f}% (deviation: {deviation:+.2f}%)")
    
    print(f"\nStatistics:")
    print(f"  Mean accuracy: {mean_acc*100:.2f}%")
    print(f"  Std deviation: {std_acc*100:.2f}%")
    print(f"  Max-Min gap:   {max_diff*100:.2f}%")
    print(f"  Coefficient of variation: {(std_acc/mean_acc)*100:.2f}%")
    
    if max_diff < 0.05:
        print(f"  ✅ FAIR: Accuracy variance is minimal (<5%)")
    elif max_diff < 0.10:
        print(f"  ⚠️  MODERATE: Some accuracy variance (5-10%)")
    else:
        print(f"  ❌ UNFAIR: Significant accuracy variance (>10%)")
    
    # ========================================================
    print(f"\n[2/5] BIAS 2: Per-Class Performance Gap")
    print("="*70)
    
    class_0_accs = []
    class_1_accs = []
    
    for stock in stocks:
        csv_path = f'data/raw/{stock}.csv'
        if not os.path.exists(csv_path):
            continue
        
        X_all, y_all, _ = load_and_prepare_data(csv_path, augment=False)
        X_features = extract_temporal_features(X_all)
        X_scaled = scaler_features.transform(X_features)
        
        rf_proba = rf_model.predict_proba(X_scaled)[:, 1]
        xgb_proba = xgb_model.predict_proba(X_scaled)[:, 1]
        lgb_proba = lgb_model.predict_proba(X_scaled)[:, 1]
        ensemble_proba = (rf_proba * 0.4 + xgb_proba * 0.3 + lgb_proba * 0.3)
        y_pred = (ensemble_proba > 0.5).astype(int)
        
        # Per-class accuracy
        class_0_mask = y_all == 0
        class_1_mask = y_all == 1
        
        if np.sum(class_0_mask) > 0:
            class_0_acc = accuracy_score(y_all[class_0_mask], y_pred[class_0_mask])
            class_0_accs.append(class_0_acc)
        
        if np.sum(class_1_mask) > 0:
            class_1_acc = accuracy_score(y_all[class_1_mask], y_pred[class_1_mask])
            class_1_accs.append(class_1_acc)
    
    mean_class_0 = np.mean(class_0_accs)
    mean_class_1 = np.mean(class_1_accs)
    class_gap = abs(mean_class_0 - mean_class_1)
    
    print(f"\nPer-Class Performance (averaged across stocks):")
    print(f"  LOW volatility (Class 0):  {mean_class_0*100:.2f}%")
    print(f"  HIGH volatility (Class 1): {mean_class_1*100:.2f}%")
    print(f"  Gap:                       {class_gap*100:.2f}%")
    
    if class_gap < 0.03:
        print(f"  ✅ FAIR: Classes treated equally")
    elif class_gap < 0.10:
        print(f"  ⚠️  MODERATE: Minor class bias")
    else:
        print(f"  ❌ UNFAIR: Significant class bias")
    
    # ========================================================
    print(f"\n[3/5] BIAS 3: Temporal Bias (Different Time Periods)")
    print("="*70)
    
    # Analyze performance on different data periods
    print(f"\nNote: We trained on 2016-2024 data")
    print(f"Temporal bias risk: Model may not generalize to 2024-2025 data")
    print(f"✓ MITIGATION: Retrain quarterly on recent data")
    print(f"⚠️  IDENTIFIED: Potential performance degradation in new time periods")
    
    # ========================================================
    print(f"\n[4/5] BIAS 4: Sector/Stock Type Bias")
    print("="*70)
    
    # Categorize stocks
    tech_stocks = ['AAPL', 'MSFT', 'GOOGL', 'NVDA']
    non_tech = ['AMZN', 'META', 'TSLA']
    
    tech_accs = [stock_accuracies[s] for s in tech_stocks if s in stock_accuracies]
    non_tech_accs = [stock_accuracies[s] for s in non_tech if s in stock_accuracies]
    
    mean_tech = np.mean(tech_accs)
    mean_non_tech = np.mean(non_tech_accs)
    sector_gap = abs(mean_tech - mean_non_tech)
    
    print(f"\nPerformance by Stock Type:")
    print(f"  Tech stocks (AAPL, MSFT, GOOGL, NVDA): {mean_tech*100:.2f}%")
    print(f"  Other stocks (AMZN, META, TSLA):       {mean_non_tech*100:.2f}%")
    print(f"  Gap: {sector_gap*100:.2f}%")
    
    if sector_gap < 0.03:
        print(f"  ✅ FAIR: No sector bias detected")
    else:
        print(f"  ⚠️  POTENTIAL BIAS: Tech stocks perform {sector_gap*100:.2f}% better")
    
    # ========================================================
    print(f"\n[5/5] BIAS 5: Volatility Regime Bias")
    print("="*70)
    
    print(f"\nAnalyzing: Does model perform equally in high vs low volatility periods?")
    
    # Use a stock to analyze volatility regimes
    stock = 'AAPL'
    csv_path = f'data/raw/{stock}.csv'
    X_all, y_all, _ = load_and_prepare_data(csv_path, augment=False)
    X_features = extract_temporal_features(X_all)
    X_scaled = scaler_features.transform(X_features)
    
    rf_proba = rf_model.predict_proba(X_scaled)[:, 1]
    xgb_proba = xgb_model.predict_proba(X_scaled)[:, 1]
    lgb_proba = lgb_model.predict_proba(X_scaled)[:, 1]
    ensemble_proba = (rf_proba * 0.4 + xgb_proba * 0.3 + lgb_proba * 0.3)
    y_pred = (ensemble_proba > 0.5).astype(int)
    
    # Split by actual label
    high_vol_actual = y_all == 1
    low_vol_actual = y_all == 0
    
    high_vol_acc = accuracy_score(y_all[high_vol_actual], y_pred[high_vol_actual])
    low_vol_acc = accuracy_score(y_all[low_vol_actual], y_pred[low_vol_actual])
    
    print(f"\nOn {stock}:")
    print(f"  Accuracy during HIGH volatility periods: {high_vol_acc*100:.2f}%")
    print(f"  Accuracy during LOW volatility periods:  {low_vol_acc*100:.2f}%")
    print(f"  Gap: {abs(high_vol_acc - low_vol_acc)*100:.2f}%")
    
    if abs(high_vol_acc - low_vol_acc) < 0.03:
        print(f"  ✅ FAIR: Model performs equally in both regimes")
    else:
        print(f"  ⚠️  POTENTIAL BIAS: Performs better in one regime")
    
    # ========================================================
    # Compile comprehensive bias report
    print(f"\n{'='*70}")
    print("BIAS & FAIRNESS SUMMARY")
    print(f"{'='*70}")
    
    bias_report = {
        'stock_variance': {
            'mean_accuracy': float(mean_acc),
            'std_deviation': float(std_acc),
            'max_min_gap': float(max_diff),
            'fairness_rating': 'FAIR' if max_diff < 0.05 else 'MODERATE' if max_diff < 0.10 else 'UNFAIR'
        },
        'class_performance_gap': {
            'low_volatility_acc': float(mean_class_0),
            'high_volatility_acc': float(mean_class_1),
            'gap': float(class_gap),
            'fairness_rating': 'FAIR' if class_gap < 0.03 else 'MODERATE' if class_gap < 0.10 else 'UNFAIR'
        },
        'sector_bias': {
            'tech_stocks_acc': float(mean_tech),
            'non_tech_acc': float(mean_non_tech),
            'gap': float(sector_gap),
            'fairness_rating': 'FAIR' if sector_gap < 0.03 else 'BIASED'
        },
        'volatility_regime_bias': {
            'high_vol_acc': float(high_vol_acc),
            'low_vol_acc': float(low_vol_acc),
            'gap': float(abs(high_vol_acc - low_vol_acc)),
            'fairness_rating': 'FAIR' if abs(high_vol_acc - low_vol_acc) < 0.03 else 'BIASED'
        },
        'temporal_bias_risk': 'HIGH - Model trained only on 2016-2024 data'
    }
    
    with open('evaluation/bias_and_fairness_report.json', 'w') as f:
        json.dump(bias_report, f, indent=2)
    
    print(f"\n✓ Bias & Fairness Report saved to: evaluation/bias_and_fairness_report.json")
    
    # Overall assessment
    print(f"\n{'='*70}")
    print("OVERALL FAIRNESS ASSESSMENT")
    print(f"{'='*70}")
    
    fairness_scores = []
    fairness_scores.append(1 if max_diff < 0.05 else 0.5 if max_diff < 0.10 else 0)
    fairness_scores.append(1 if class_gap < 0.03 else 0.5 if class_gap < 0.10 else 0)
    fairness_scores.append(1 if sector_gap < 0.03 else 0.5)
    fairness_scores.append(1 if abs(high_vol_acc - low_vol_acc) < 0.03 else 0.5)
    
    overall_fairness = np.mean(fairness_scores)
    
    print(f"\nFairness Score: {overall_fairness*100:.1f}%")
    
    if overall_fairness >= 0.9:
        print(f"Rating: ✅ EXCELLENT - Model is highly fair")
    elif overall_fairness >= 0.75:
        print(f"Rating: ✅ GOOD - Model is mostly fair with minor biases")
    elif overall_fairness >= 0.5:
        print(f"Rating: ⚠️  MODERATE - Model has noticeable biases")
    else:
        print(f"Rating: ❌ POOR - Model has significant fairness issues")
    
    print(f"\n{'='*70}\n")

try:
    analyze_bias_and_fairness()

except KeyboardInterrupt:
    print("\n\n⚠ Analysis interrupted!")
    sys.exit(0)

except Exception as e:
    import traceback
    print(f"\n✗ Error: {str(e)}")
    print(traceback.format_exc())
    sys.exit(1)