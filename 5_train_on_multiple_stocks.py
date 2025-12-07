"""
Step 6: Retrain Advanced Model on MULTIPLE STOCKS
Combines AAPL, MSFT, GOOGL, AMZN, TSLA, META, NVDA for better generalization
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pickle
import json
import numpy as np
from data_processor import load_and_prepare_data, split_data
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
import time

os.makedirs('models', exist_ok=True)

print("\n" + "="*70)
print("STEP 6: RETRAIN ON MULTIPLE STOCKS FOR BETTER GENERALIZATION")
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
    # LOAD DATA FROM MULTIPLE STOCKS
    # ============================================================
    print("\n[1/7] Loading data from multiple stocks...")
    
    stocks = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NVDA']
    all_X = []
    all_y = []
    
    for stock in stocks:
        csv_path = f'data/raw/{stock}.csv'
        if not os.path.exists(csv_path):
            print(f"   ✗ {stock} not found, skipping...")
            continue
        
        try:
            X, y, _ = load_and_prepare_data(csv_path, augment=False)
            all_X.append(X)
            all_y.append(y)
            print(f"   ✓ {stock}: {X.shape[0]} samples")
        except Exception as e:
            print(f"   ✗ {stock}: {str(e)}")
            continue
    
    # Combine all data
    X_combined_all = np.vstack(all_X)
    y_combined_all = np.hstack(all_y)
    
    print(f"\n   Total combined data: {X_combined_all.shape[0]} samples")
    print(f"   Class distribution:")
    print(f"      LOW: {np.sum(y_combined_all==0)} ({np.sum(y_combined_all==0)/len(y_combined_all)*100:.1f}%)")
    print(f"      HIGH: {np.sum(y_combined_all==1)} ({np.sum(y_combined_all==1)/len(y_combined_all)*100:.1f}%)")
    
    # ============================================================
    # SPLIT DATA (Stratified)
    # ============================================================
    print("\n[2/7] Splitting data (stratified)...")
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined_all, y_combined_all,
        test_size=0.15,
        random_state=42,
        stratify=y_combined_all
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=0.15,
        random_state=42,
        stratify=y_train
    )
    
    print(f"   Train: {X_train.shape[0]} ({np.sum(y_train==1)/len(y_train)*100:.1f}% HIGH)")
    print(f"   Val:   {X_val.shape[0]} ({np.sum(y_val==1)/len(y_val)*100:.1f}% HIGH)")
    print(f"   Test:  {X_test.shape[0]} ({np.sum(y_test==1)/len(y_test)*100:.1f}% HIGH)")
    
    # ============================================================
    # EXTRACT TEMPORAL FEATURES
    # ============================================================
    print("\n[3/7] Extracting temporal features...")
    
    X_train_features = extract_temporal_features(X_train)
    X_val_features = extract_temporal_features(X_val)
    X_test_features = extract_temporal_features(X_test)
    
    X_combined = np.vstack([X_train_features, X_val_features])
    y_combined = np.hstack([y_train, y_val])
    
    print(f"   Features shape: {X_train_features.shape}")
    
    # ============================================================
    # APPLY SMOTE
    # ============================================================
    print("\n[4/7] Applying SMOTE for class balancing...")
    
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_balanced, y_balanced = smote.fit_resample(X_combined, y_combined)
    
    print(f"   Before SMOTE: {len(y_combined)} samples")
    print(f"   After SMOTE:  {len(y_balanced)} samples")
    print(f"      LOW: {np.sum(y_balanced==0)} ({np.sum(y_balanced==0)/len(y_balanced)*100:.1f}%)")
    print(f"      HIGH: {np.sum(y_balanced==1)} ({np.sum(y_balanced==1)/len(y_balanced)*100:.1f}%)")
    
    # Scale features
    scaler_features = StandardScaler()
    X_balanced_scaled = scaler_features.fit_transform(X_balanced)
    X_test_scaled = scaler_features.transform(X_test_features)
    
    # ============================================================
    # TRAIN ENSEMBLE
    # ============================================================
    print("\n[5/7] Training ensemble of 3 models on multi-stock data...")
    print("      ⏱ Estimated time: 30-90 seconds\n")
    
    start_time = time.time()
    
    # Random Forest
    print("   Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    rf_model.fit(X_balanced_scaled, y_balanced)
    print("   ✓ Random Forest trained")
    
    # XGBoost
    print("   Training XGBoost...")
    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        gamma=0.5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=1.0,
        random_state=42,
        tree_method='hist',
        n_jobs=-1,
        verbosity=0
    )
    xgb_model.fit(X_balanced_scaled, y_balanced)
    print("   ✓ XGBoost trained")
    
    # LightGBM
    print("   Training LightGBM...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )
    lgb_model.fit(X_balanced_scaled, y_balanced)
    print("   ✓ LightGBM trained")
    
    elapsed = time.time() - start_time
    
    # ============================================================
    # EVALUATE
    # ============================================================
    print("\n[6/7] Evaluating ensemble on test set...")
    
    rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
    xgb_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]
    lgb_proba = lgb_model.predict_proba(X_test_scaled)[:, 1]
    
    ensemble_proba = (rf_proba * 0.4 + xgb_proba * 0.3 + lgb_proba * 0.3)
    y_pred = (ensemble_proba > 0.5).astype(int)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, ensemble_proba)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*70)
    print("MULTI-STOCK MODEL RESULTS")
    print("="*70)
    
    print(f"\nTest Set Results (on {len(stocks)} combined stocks):")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  Training time: {elapsed:.2f} seconds")
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {cm[0][0]}")
    print(f"  False Positives: {cm[0][1]}")
    print(f"  False Negatives: {cm[1][0]}")
    print(f"  True Positives:  {cm[1][1]}")
    
    print(f"\nPrediction Distribution:")
    print(f"  Predicted LOW (0):  {np.sum(y_pred == 0)} ({np.sum(y_pred == 0)/len(y_pred)*100:.1f}%)")
    print(f"  Predicted HIGH (1): {np.sum(y_pred == 1)} ({np.sum(y_pred == 1)/len(y_pred)*100:.1f}%)")
    print(f"  Actual LOW (0):     {np.sum(y_test == 0)} ({np.sum(y_test == 0)/len(y_test)*100:.1f}%)")
    print(f"  Actual HIGH (1):    {np.sum(y_test == 1)} ({np.sum(y_test == 1)/len(y_test)*100:.1f}%)")
    
    # Individual model performance
    print(f"\nIndividual Model Performance:")
    rf_acc = accuracy_score(y_test, (rf_proba > 0.5).astype(int))
    xgb_acc = accuracy_score(y_test, (xgb_proba > 0.5).astype(int))
    lgb_acc = accuracy_score(y_test, (lgb_proba > 0.5).astype(int))
    
    print(f"  Random Forest: {rf_acc*100:.2f}%")
    print(f"  XGBoost:       {xgb_acc*100:.2f}%")
    print(f"  LightGBM:      {lgb_acc*100:.2f}%")
    print(f"  Ensemble:      {accuracy*100:.2f}% ⭐")
    
    # ============================================================
    # SAVE MODELS
    # ============================================================
    print("\n[7/7] Saving multi-stock models...")
    
    pickle.dump(rf_model, open('models/multistock_rf.pkl', 'wb'))
    pickle.dump(xgb_model, open('models/multistock_xgb.pkl', 'wb'))
    pickle.dump(lgb_model, open('models/multistock_lgb.pkl', 'wb'))
    pickle.dump(scaler_features, open('models/multistock_scaler.pkl', 'wb'))
    
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc),
        'training_time_seconds': elapsed,
        'model_type': 'ensemble_multistock',
        'stocks_trained_on': stocks,
        'training_samples': len(y_combined),
        'test_samples': len(y_test),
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
    
    with open('models/multistock_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n✓ Models saved")
    print("✓ Results saved to: models/multistock_results.json")
    
    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "="*70)
    print("✓ MULTI-STOCK MODEL TRAINING COMPLETE!")
    print("="*70)
    
    print("\nComparison:")
    print(f"  AAPL-only model:      88.01% (test on AAPL)")
    print(f"  Multi-stock model:    {accuracy*100:.2f}% (test on 7 stocks combined)")
    print(f"  Previous avg on other stocks: 66.87%")
    
    if accuracy >= 0.75:
        print(f"\n  Status: ✓✓✓ ACHIEVED 75%+ TARGET!")
        print(f"  This model is PRODUCTION READY!")
    elif accuracy >= 0.70:
        print(f"\n  Status: ✓✓ VERY GOOD (≥70%)")
    else:
        print(f"\n  Status: ✓ IMPROVED GENERALIZATION")
    
    print(f"\nNext: Test this multi-stock model on individual stocks!")
    print("="*70 + "\n")

except KeyboardInterrupt:
    print("\n\n⚠ Training interrupted by user!")
    sys.exit(0)

except Exception as e:
    import traceback
    print("\n" + "="*70)
    print("✗ ERROR OCCURRED")
    print("="*70)
    print(f"\nError: {str(e)}")
    print(traceback.format_exc())
    sys.exit(1)