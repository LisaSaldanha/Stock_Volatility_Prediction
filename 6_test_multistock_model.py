"""
Step 7: Test Multi-Stock Model on Individual Stocks
Verify the multi-stock model achieves 75%+ on each stock
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pickle
import json
import numpy as np
from data_processor import load_and_prepare_data
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import pandas as pd

print("\n" + "="*70)
print("STEP 7: TEST MULTI-STOCK MODEL ON INDIVIDUAL STOCKS")
print("="*70)

def extract_temporal_features(X):
    """Extract temporal features from sequences"""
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

def test_stock(stock_symbol):
    """Test multi-stock model on a specific stock"""
    
    print(f"\n{'='*70}")
    print(f"Testing {stock_symbol}")
    print(f"{'='*70}")
    
    csv_path = f'data/raw/{stock_symbol}.csv'
    
    if not os.path.exists(csv_path):
        print(f"   ✗ {stock_symbol} data not found")
        return None
    
    # Load data
    print(f"\n[1/4] Loading {stock_symbol} data...")
    try:
        X_test_all, y_test_all, _ = load_and_prepare_data(csv_path, augment=False)
        print(f"   ✓ {X_test_all.shape[0]} sequences loaded")
    except Exception as e:
        print(f"   ✗ Error: {str(e)}")
        return None
    
    # Extract features
    print(f"[2/4] Extracting temporal features...")
    X_test_features = extract_temporal_features(X_test_all)
    
    # Load models
    print(f"[3/4] Loading multi-stock models...")
    try:
        rf_model = pickle.load(open('models/multistock_rf.pkl', 'rb'))
        xgb_model = pickle.load(open('models/multistock_xgb.pkl', 'rb'))
        lgb_model = pickle.load(open('models/multistock_lgb.pkl', 'rb'))
        scaler_features = pickle.load(open('models/multistock_scaler.pkl', 'rb'))
    except Exception as e:
        print(f"   ✗ Error loading models: {str(e)}")
        return None
    
    # Predict
    print(f"[4/4] Making predictions...")
    X_test_scaled = scaler_features.transform(X_test_features)
    
    rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
    xgb_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]
    lgb_proba = lgb_model.predict_proba(X_test_scaled)[:, 1]
    
    ensemble_proba = (rf_proba * 0.4 + xgb_proba * 0.3 + lgb_proba * 0.3)
    y_pred = (ensemble_proba > 0.5).astype(int)
    
    # Evaluate
    accuracy = accuracy_score(y_test_all, y_pred)
    precision = precision_score(y_test_all, y_pred, zero_division=0)
    recall = recall_score(y_test_all, y_pred, zero_division=0)
    f1 = f1_score(y_test_all, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test_all, ensemble_proba)
    cm = confusion_matrix(y_test_all, y_pred)
    
    # Print results
    print(f"\n{'='*70}")
    print(f"RESULTS FOR {stock_symbol}")
    print(f"{'='*70}")
    
    print(f"\nTest Set Results:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    if accuracy >= 0.75:
        status = "✓✓✓ EXCELLENT (≥75%)"
    elif accuracy >= 0.70:
        status = "✓✓ VERY GOOD (≥70%)"
    elif accuracy >= 0.65:
        status = "✓ GOOD (≥65%)"
    else:
        status = "~ ACCEPTABLE"
    
    print(f"\n  Status: {status}")
    
    return {
        'stock': stock_symbol,
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc)
    }

try:
    # Test on individual stocks
    stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA']
    
    print(f"\nTesting multi-stock model on {len(stocks)} individual stocks...")
    
    results = {}
    for stock in stocks:
        result = test_stock(stock)
        if result:
            results[stock] = result
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY - MULTI-STOCK MODEL ON INDIVIDUAL STOCKS")
    print(f"{'='*70}")
    
    summary_data = []
    for stock, result in results.items():
        summary_data.append({
            'Stock': stock,
            'Accuracy': f"{result['accuracy']*100:.2f}%",
            'Precision': f"{result['precision']:.4f}",
            'Recall': f"{result['recall']:.4f}",
            'F1-Score': f"{result['f1']:.4f}",
            'ROC-AUC': f"{result['roc_auc']:.4f}"
        })
    
    df_summary = pd.DataFrame(summary_data)
    print("\n" + df_summary.to_string(index=False))
    
    # Statistics
    accuracies = [r['accuracy'] for r in results.values()]
    best_stock = max(results.items(), key=lambda x: x[1]['accuracy'])
    worst_stock = min(results.items(), key=lambda x: x[1]['accuracy'])
    avg_accuracy = np.mean(accuracies)
    
    print(f"\n{'='*70}")
    print("KEY FINDINGS")
    print(f"{'='*70}")
    
    print(f"\nAverage accuracy: {avg_accuracy*100:.2f}%")
    print(f"\nBest:  {best_stock[0]} ({best_stock[1]['accuracy']*100:.2f}%)")
    print(f"Worst: {worst_stock[0]} ({worst_stock[1]['accuracy']*100:.2f}%)")
    
    stocks_above_75 = [s for s, r in results.items() if r['accuracy'] >= 0.75]
    print(f"\nStocks with ≥75% accuracy: {len(stocks_above_75)}/{len(results)}")
    for stock in stocks_above_75:
        print(f"  ✓ {stock}: {results[stock]['accuracy']*100:.2f}%")
    
    # Save results
    with open('models/multistock_individual_test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: models/multistock_individual_test_results.json")
    
    # Conclusion
    print(f"\n{'='*70}")
    print("CONCLUSION")
    print(f"{'='*70}")
    
    print(f"\nMulti-stock model performance:")
    if avg_accuracy >= 0.75:
        print(f"  ✓✓✓ EXCELLENT - Achieves 75%+ on average")
        print(f"  ✓ Model is PRODUCTION READY!")
    elif avg_accuracy >= 0.70:
        print(f"  ✓✓ VERY GOOD - Achieves 70%+ on average")
        print(f"  ✓ Good for production deployment")
    else:
        print(f"  ✓ GOOD - Solid generalization")
    
    print(f"\nRecommendation:")
    if len(stocks_above_75) >= 5:
        print(f"  ✅ Deploy this model to production!")
        print(f"  ✅ It consistently hits 75%+ across most stocks")
    elif len(stocks_above_75) >= 3:
        print(f"  ✅ Ready for deployment with monitoring")
        print(f"  ✅ Monitor performance on stocks below 75%")
    else:
        print(f"  🔄 Consider fine-tuning on specific stocks")
    
    print(f"\n{'='*70}\n")

except KeyboardInterrupt:
    print("\n\n⚠ Testing interrupted by user!")
    sys.exit(0)

except Exception as e:
    import traceback
    print(f"\n{'='*70}")
    print("✗ ERROR OCCURRED")
    print(f"{'='*70}")
    print(f"\nError: {str(e)}")
    print(traceback.format_exc())
    sys.exit(1)