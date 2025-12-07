"""
Step 4: Test Advanced Models on New Stock (Generalization Test)
Tests on MSFT to verify model generalizes beyond AAPL
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pickle
import json
import numpy as np
from data_processor import load_and_prepare_data, split_data
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

os.makedirs('models', exist_ok=True)

print("\n" + "="*70)
print("STEP 4: GENERALIZATION TEST (NEW STOCK DATA)")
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

try:
    # ============================================================
    # LOAD NEW STOCK DATA (MSFT)
    # ============================================================
    print("\n[1/5] Loading MSFT test data...")

    msft_path = 'data/raw/MSFT.csv'
    if not os.path.exists(msft_path):
        print(f"   ✗ ERROR: {msft_path} not found!")
        print("   Did you run 1_download_data.py?")
        sys.exit(1)

    X_test_all, y_test_all, _ = load_and_prepare_data(msft_path, augment=False)

    
    print(f"   ✓ MSFT data loaded: {X_test_all.shape[0]} samples")
    print(f"   Target distribution:")
    unique, counts = np.unique(y_test_all, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"      Class {label}: {count} ({count/len(y_test_all)*100:.1f}%)")
    
    # ============================================================
    # EXTRACT FEATURES
    # ============================================================
    print("\n[2/5] Extracting temporal features...")
    X_test_features = extract_temporal_features(X_test_all)
    print(f"   Features shape: {X_test_features.shape}")
    
    # ============================================================
    # LOAD MODELS AND SCALER
    # ============================================================
    print("\n[3/5] Loading trained models...")
    
    rf_model = pickle.load(open('models/advanced_rf.pkl', 'rb'))
    xgb_model = pickle.load(open('models/advanced_xgb.pkl', 'rb'))
    lgb_model = pickle.load(open('models/advanced_lgb.pkl', 'rb'))
    scaler_features = pickle.load(open('models/feature_scaler.pkl', 'rb'))
    
    print("   ✓ Random Forest loaded")
    print("   ✓ XGBoost loaded")
    print("   ✓ LightGBM loaded")
    print("   ✓ Feature scaler loaded")
    
    # ============================================================
    # SCALE AND PREDICT
    # ============================================================
    print("\n[4/5] Making predictions on MSFT data...")
    
    X_test_scaled = scaler_features.transform(X_test_features)
    
    rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
    xgb_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]
    lgb_proba = lgb_model.predict_proba(X_test_scaled)[:, 1]
    
    ensemble_proba = (rf_proba * 0.4 + xgb_proba * 0.3 + lgb_proba * 0.3)
    y_pred = (ensemble_proba > 0.5).astype(int)
    
    # ============================================================
    # EVALUATE
    # ============================================================
    print("\n[5/5] Evaluating on MSFT test set...")
    print("\n" + "="*70)
    print("GENERALIZATION TEST RESULTS (MSFT - Unseen Stock)")
    print("="*70)
    
    accuracy = accuracy_score(y_test_all, y_pred)
    precision = precision_score(y_test_all, y_pred, zero_division=0)
    recall = recall_score(y_test_all, y_pred, zero_division=0)
    f1 = f1_score(y_test_all, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test_all, ensemble_proba)
    cm = confusion_matrix(y_test_all, y_pred)
    
    print(f"\nTest Set Results on MSFT:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {cm[0][0]}")
    print(f"  False Positives: {cm[0][1]}")
    print(f"  False Negatives: {cm[1][0]}")
    print(f"  True Positives:  {cm[1][1]}")
    
    print(f"\nPrediction Distribution:")
    print(f"  Predicted LOW (0):  {np.sum(y_pred == 0)} ({np.sum(y_pred == 0)/len(y_pred)*100:.1f}%)")
    print(f"  Predicted HIGH (1): {np.sum(y_pred == 1)} ({np.sum(y_pred == 1)/len(y_pred)*100:.1f}%)")
    print(f"  Actual LOW (0):     {np.sum(y_test_all == 0)} ({np.sum(y_test_all == 0)/len(y_test_all)*100:.1f}%)")
    print(f"  Actual HIGH (1):    {np.sum(y_test_all == 1)} ({np.sum(y_test_all == 1)/len(y_test_all)*100:.1f}%)")
    
    # Individual model performance
    print(f"\nIndividual Model Performance on MSFT:")
    rf_acc = accuracy_score(y_test_all, (rf_proba > 0.5).astype(int))
    xgb_acc = accuracy_score(y_test_all, (xgb_proba > 0.5).astype(int))
    lgb_acc = accuracy_score(y_test_all, (lgb_proba > 0.5).astype(int))
    
    print(f"  Random Forest: {rf_acc*100:.2f}%")
    print(f"  XGBoost:       {xgb_acc*100:.2f}%")
    print(f"  LightGBM:      {lgb_acc*100:.2f}%")
    print(f"  Ensemble:      {accuracy*100:.2f}% ⭐")
    
    # ============================================================
    # SAVE GENERALIZATION RESULTS
    # ============================================================
    print("\n" + "="*70)
    print("SAVING GENERALIZATION TEST RESULTS")
    print("="*70)
    
    gen_results = {
        'stock': 'MSFT',
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc),
        'individual_models': {
            'random_forest': float(rf_acc),
            'xgboost': float(xgb_acc),
            'lightgbm': float(lgb_acc)
        },
        'confusion_matrix': {
            'tn': int(cm[0][0]),
            'fp': int(cm[0][1]),
            'fn': int(cm[1][0]),
            'tp': int(cm[1][1])
        }
    }
    
    with open('models/generalization_results.json', 'w') as f:
        json.dump(gen_results, f, indent=2)
    
    print("\n✓ Results saved to: models/generalization_results.json")
    
    # ============================================================
    # SUMMARY AND COMPARISON
    # ============================================================
    print("\n" + "="*70)
    print("✓ GENERALIZATION TEST COMPLETE!")
    print("="*70)
    
    print("\nModel Performance Summary:")
    print(f"  Training (AAPL): 88.01%")
    print(f"  Testing (MSFT):  {accuracy*100:.2f}%")
    
    if accuracy >= 0.75:
        print(f"  Status: ✓ EXCELLENT GENERALIZATION")
    elif accuracy >= 0.70:
        print(f"  Status: ✓ GOOD GENERALIZATION")
    elif accuracy >= 0.65:
        print(f"  Status: ~ ACCEPTABLE GENERALIZATION")
    else:
        print(f"  Status: ⚠ NEEDS IMPROVEMENT")
    
    print(f"\nInterpretation:")
    print(f"  The model trained on AAPL data can predict")
    print(f"  volatility for MSFT with {accuracy*100:.2f}% accuracy.")
    print(f"  This shows the model learned general patterns,")
    print(f"  not just AAPL-specific quirks.")
    
    print(f"\nProject Status:")
    print(f"  ✓ Step 1: Data download - COMPLETE")
    print(f"  ✓ Step 2: Baseline model (86.14%) - COMPLETE")
    print(f"  ✓ Step 3: Advanced model (88.01%) - COMPLETE")
    print(f"  ✓ Step 4: Generalization test - COMPLETE")
    print(f"\n🎉 All steps completed successfully!")
    print("="*70 + "\n")

except FileNotFoundError as e:
    print(f"\n✗ ERROR: {str(e)}")
    print("\nMissing files. Make sure you:")
    print("  1. Ran 1_download_data.py (creates data/raw/MSFT.csv)")
    print("  2. Ran 3_train_advanced.py (creates models)")
    sys.exit(1)

except KeyboardInterrupt:
    print("\n\n⚠ Test interrupted by user!")
    sys.exit(0)

except Exception as e:
    import traceback
    print("\n" + "="*70)
    print("✗ ERROR OCCURRED")
    print("="*70)
    print(f"\nError: {str(e)}")
    print(traceback.format_exc())
    sys.exit(1)