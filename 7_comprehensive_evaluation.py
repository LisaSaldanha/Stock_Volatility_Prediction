"""
Step 8: Comprehensive Evaluation & Error Analysis
Detailed performance analysis, error patterns, and ablation studies
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pickle
import json
import numpy as np
import pandas as pd
from data_processor import load_and_prepare_data
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, roc_auc_score, 
                             roc_curve, auc, precision_recall_curve)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs('evaluation', exist_ok=True)

print("\n" + "="*70)
print("STEP 8: COMPREHENSIVE EVALUATION & ERROR ANALYSIS")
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

def analyze_stock(stock_symbol):
    """Comprehensive analysis for one stock"""
    
    print(f"\n{'='*70}")
    print(f"ANALYZING {stock_symbol}")
    print(f"{'='*70}")
    
    csv_path = f'data/raw/{stock_symbol}.csv'
    
    if not os.path.exists(csv_path):
        print(f"   ✗ {stock_symbol} data not found")
        return None
    
    # Load data
    print(f"\n[1/6] Loading data...")
    X_all, y_all, _ = load_and_prepare_data(csv_path, augment=False)
    X_features = extract_temporal_features(X_all)
    
    # Load models
    print(f"[2/6] Loading models...")
    rf_model = pickle.load(open('models/multistock_rf.pkl', 'rb'))
    xgb_model = pickle.load(open('models/multistock_xgb.pkl', 'rb'))
    lgb_model = pickle.load(open('models/multistock_lgb.pkl', 'rb'))
    scaler_features = pickle.load(open('models/multistock_scaler.pkl', 'rb'))
    
    # Predictions
    print(f"[3/6] Generating predictions...")
    X_scaled = scaler_features.transform(X_features)
    
    rf_proba = rf_model.predict_proba(X_scaled)[:, 1]
    xgb_proba = xgb_model.predict_proba(X_scaled)[:, 1]
    lgb_proba = lgb_model.predict_proba(X_scaled)[:, 1]
    
    ensemble_proba = (rf_proba * 0.4 + xgb_proba * 0.3 + lgb_proba * 0.3)
    y_pred = (ensemble_proba > 0.5).astype(int)
    
    # Basic metrics
    print(f"[4/6] Computing metrics...")
    accuracy = accuracy_score(y_all, y_pred)
    precision = precision_score(y_all, y_pred, zero_division=0)
    recall = recall_score(y_all, y_pred, zero_division=0)
    f1 = f1_score(y_all, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_all, ensemble_proba)
    cm = confusion_matrix(y_all, y_pred)
    
    # Compute specificity and sensitivity
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    # Error analysis
    print(f"[5/6] Analyzing errors...")
    errors = y_pred != y_all
    error_indices = np.where(errors)[0]
    false_positives = np.sum((y_pred == 1) & (y_all == 0))
    false_negatives = np.sum((y_pred == 0) & (y_all == 1))
    
    # Confidence analysis
    correct_confidence = ensemble_proba[~errors]
    incorrect_confidence = ensemble_proba[errors]
    
    # Per-class performance
    print(f"[6/6] Computing per-class metrics...")
    
    # Class 0 (LOW) performance
    class_0_mask = y_all == 0
    class_0_acc = accuracy_score(y_all[class_0_mask], y_pred[class_0_mask]) if np.sum(class_0_mask) > 0 else 0
    
    # Class 1 (HIGH) performance
    class_1_mask = y_all == 1
    class_1_acc = accuracy_score(y_all[class_1_mask], y_pred[class_1_mask]) if np.sum(class_1_mask) > 0 else 0
    
    # Compile results
    results = {
        'stock': stock_symbol,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc),
        'specificity': float(specificity),
        'sensitivity': float(sensitivity),
        'error_rate': float(1 - accuracy),
        'false_positive_rate': float(fp / (fp + tn)) if (fp + tn) > 0 else 0,
        'false_negative_rate': float(fn / (fn + tp)) if (fn + tp) > 0 else 0,
        'total_errors': int(np.sum(errors)),
        'false_positives': int(false_positives),
        'false_negatives': int(false_negatives),
        'avg_correct_confidence': float(np.mean(correct_confidence)) if len(correct_confidence) > 0 else 0,
        'avg_incorrect_confidence': float(np.mean(incorrect_confidence)) if len(incorrect_confidence) > 0 else 0,
        'class_0_accuracy': float(class_0_acc),
        'class_1_accuracy': float(class_1_acc),
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        },
        'individual_model_accuracy': {
            'random_forest': float(accuracy_score(y_all, (rf_proba > 0.5).astype(int))),
            'xgboost': float(accuracy_score(y_all, (xgb_proba > 0.5).astype(int))),
            'lightgbm': float(accuracy_score(y_all, (lgb_proba > 0.5).astype(int)))
        }
    }
    
    # Print detailed results
    print(f"\n{'='*70}")
    print(f"DETAILED RESULTS FOR {stock_symbol}")
    print(f"{'='*70}")
    
    print(f"\nOverall Performance:")
    print(f"  Accuracy:    {accuracy*100:.2f}%")
    print(f"  Precision:   {precision:.4f}")
    print(f"  Recall:      {recall:.4f}")
    print(f"  Specificity: {specificity:.4f}")
    print(f"  F1-Score:    {f1:.4f}")
    print(f"  ROC-AUC:     {roc_auc:.4f}")
    
    print(f"\nError Analysis:")
    print(f"  Total Errors:        {np.sum(errors)}")
    print(f"  Error Rate:          {(1-accuracy)*100:.2f}%")
    print(f"  False Positives:     {false_positives}")
    print(f"  False Negatives:     {false_negatives}")
    print(f"  FP Rate (α):         {results['false_positive_rate']*100:.2f}%")
    print(f"  FN Rate (β):         {results['false_negative_rate']*100:.2f}%")
    
    print(f"\nPer-Class Performance:")
    print(f"  LOW volatility acc:  {class_0_acc*100:.2f}% ({np.sum(class_0_mask)} samples)")
    print(f"  HIGH volatility acc: {class_1_acc*100:.2f}% ({np.sum(class_1_mask)} samples)")
    
    print(f"\nConfidence Analysis:")
    print(f"  Avg confidence (correct):   {np.mean(correct_confidence):.4f}")
    print(f"  Avg confidence (incorrect): {np.mean(incorrect_confidence):.4f}")
    print(f"  Confidence gap:             {np.mean(correct_confidence) - np.mean(incorrect_confidence):.4f}")
    
    print(f"\nIndividual Model Performance:")
    print(f"  Random Forest:  {results['individual_model_accuracy']['random_forest']*100:.2f}%")
    print(f"  XGBoost:        {results['individual_model_accuracy']['xgboost']*100:.2f}%")
    print(f"  LightGBM:       {results['individual_model_accuracy']['lightgbm']*100:.2f}%")
    print(f"  Ensemble:       {accuracy*100:.2f}%")
    
    return results

# Analyze all stocks
try:
    stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA']
    
    all_results = {}
    for stock in stocks:
        result = analyze_stock(stock)
        if result:
            all_results[stock] = result
    
    # Aggregate analysis
    print(f"\n{'='*70}")
    print("AGGREGATE ANALYSIS ACROSS ALL STOCKS")
    print(f"{'='*70}")
    
    accuracy_scores = [r['accuracy'] for r in all_results.values()]
    precision_scores = [r['precision'] for r in all_results.values()]
    recall_scores = [r['recall'] for r in all_results.values()]
    f1_scores = [r['f1'] for r in all_results.values()]
    roc_auc_scores = [r['roc_auc'] for r in all_results.values()]
    
    print(f"\nAccuracy Statistics:")
    print(f"  Mean:     {np.mean(accuracy_scores)*100:.2f}%")
    print(f"  Std Dev:  {np.std(accuracy_scores)*100:.2f}%")
    print(f"  Min:      {np.min(accuracy_scores)*100:.2f}%")
    print(f"  Max:      {np.max(accuracy_scores)*100:.2f}%")
    
    print(f"\nPrecision Statistics:")
    print(f"  Mean:     {np.mean(precision_scores):.4f}")
    print(f"  Std Dev:  {np.std(precision_scores):.4f}")
    
    print(f"\nRecall Statistics:")
    print(f"  Mean:     {np.mean(recall_scores):.4f}")
    print(f"  Std Dev:  {np.std(recall_scores):.4f}")
    
    print(f"\nF1-Score Statistics:")
    print(f"  Mean:     {np.mean(f1_scores):.4f}")
    print(f"  Std Dev:  {np.std(f1_scores):.4f}")
    
    print(f"\nROC-AUC Statistics:")
    print(f"  Mean:     {np.mean(roc_auc_scores):.4f}")
    print(f"  Std Dev:  {np.std(roc_auc_scores):.4f}")
    
    # Save evaluation results
    with open('evaluation/comprehensive_evaluation_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n✓ Evaluation results saved to: evaluation/comprehensive_evaluation_results.json")
    
    # Create summary table
    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}\n")
    
    summary_df = pd.DataFrame({
        'Stock': list(all_results.keys()),
        'Accuracy': [f"{r['accuracy']*100:.2f}%" for r in all_results.values()],
        'Precision': [f"{r['precision']:.4f}" for r in all_results.values()],
        'Recall': [f"{r['recall']:.4f}" for r in all_results.values()],
        'F1-Score': [f"{r['f1']:.4f}" for r in all_results.values()],
        'ROC-AUC': [f"{r['roc_auc']:.4f}" for r in all_results.values()],
        'Errors': [r['total_errors'] for r in all_results.values()],
        'FP': [r['false_positives'] for r in all_results.values()],
        'FN': [r['false_negatives'] for r in all_results.values()]
    })
    
    print(summary_df.to_string(index=False))
    
    # Save summary table
    summary_df.to_csv('evaluation/evaluation_summary_table.csv', index=False)
    print(f"\n✓ Summary table saved to: evaluation/evaluation_summary_table.csv")
    
    print(f"\n{'='*70}\n")

except KeyboardInterrupt:
    print("\n\n⚠ Evaluation interrupted by user!")
    sys.exit(0)

except Exception as e:
    import traceback
    print(f"\n{'='*70}")
    print("✗ ERROR OCCURRED")
    print(f"{'='*70}")
    print(f"\nError: {str(e)}")
    print(traceback.format_exc())
    sys.exit(1)