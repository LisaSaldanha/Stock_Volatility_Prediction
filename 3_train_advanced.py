"""
Step 3: Train Advanced Model (80%+ Accuracy)
Ensemble of Random Forest + XGBoost + LightGBM with SMOTE balancing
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
print("STEP 3: ADVANCED MODEL TRAINING (80%+ ACCURACY)")
print("="*70)

def extract_temporal_features(X):
    """Extract temporal features from sequences"""
    mean_f = np.mean(X, axis=1)
    std_f = np.std(X, axis=1)
    min_f = np.min(X, axis=1)
    max_f = np.max(X, axis=1)
    last_f = X[:, -1, :]
    trend_f = X[:, -1, :] - X[:, 0, :]
    
    # Slope
    slope_f = np.zeros((X.shape[0], X.shape[2]))
    for i in range(X.shape[2]):
        for j in range(X.shape[0]):
            x_vals = np.arange(X.shape[1])
            y_vals = X[j, :, i]
            slope = np.polyfit(x_vals, y_vals, 1)[0]
            slope_f[j, i] = slope
    
    # Quarterly
    q1 = np.mean(X[:, :X.shape[1]//4, :], axis=1)
    q2 = np.mean(X[:, X.shape[1]//4:X.shape[1]//2, :], axis=1)
    q3 = np.mean(X[:, X.shape[1]//2:3*X.shape[1]//4, :], axis=1)
    q4 = np.mean(X[:, 3*X.shape[1]//4:, :], axis=1)
    
    return np.hstack([mean_f, std_f, min_f, max_f, last_f, trend_f, slope_f, q1, q2, q3, q4])

try:
    # ============================================================
    # LOAD DATA
    # ============================================================
    print("\n[1/6] Loading and preparing AAPL data...")
    X, y, scaler = load_and_prepare_data('data/raw/AAPL.csv', augment=False)
    
    # ============================================================
    # SPLIT DATA
    # ============================================================
    print("\n[2/6] Splitting data (stratified)...")
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)
    
    # ============================================================
    # EXTRACT TEMPORAL FEATURES
    # ============================================================
    print("\n[3/6] Extracting temporal features...")
    X_train_features = extract_temporal_features(X_train)
    X_val_features = extract_temporal_features(X_val)
    X_test_features = extract_temporal_features(X_test)
    
    print(f"   Features shape: {X_train_features.shape}")
    
    # Combine train + val
    X_combined = np.vstack([X_train_features, X_val_features])
    y_combined = np.hstack([y_train, y_val])
    
    # ============================================================
    # APPLY SMOTE FOR CLASS BALANCING
    # ============================================================
    print("\n[4/6] Applying SMOTE for class balancing...")
    
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_balanced, y_balanced = smote.fit_resample(X_combined, y_combined)
    
    print(f"   Before SMOTE: {X_combined.shape[0]} samples")
    print(f"      LOW: {np.sum(y_combined==0)} ({np.sum(y_combined==0)/len(y_combined)*100:.1f}%)")
    print(f"      HIGH: {np.sum(y_combined==1)} ({np.sum(y_combined==1)/len(y_combined)*100:.1f}%)")
    
    print(f"   After SMOTE: {X_balanced.shape[0]} samples")
    print(f"      LOW: {np.sum(y_balanced==0)} ({np.sum(y_balanced==0)/len(y_balanced)*100:.1f}%)")
    print(f"      HIGH: {np.sum(y_balanced==1)} ({np.sum(y_balanced==1)/len(y_balanced)*100:.1f}%)")
    
    # Scale features
    scaler_features = StandardScaler()
    X_balanced_scaled = scaler_features.fit_transform(X_balanced)
    X_test_scaled = scaler_features.transform(X_test_features)
    
    # ============================================================
    # TRAIN ENSEMBLE OF 3 MODELS
    # ============================================================
    print("\n[5/6] Training ensemble of 3 models...")
    print("      ⏱ Estimated time: 30-90 seconds\n")
    
    start_time = time.time()
    
    # Model 1: Random Forest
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
    
    # Model 2: XGBoost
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
    
    # Model 3: LightGBM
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
    # ENSEMBLE VOTING
    # ============================================================
    print("\n[6/6] Creating ensemble predictions...")
    
    rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]
    xgb_proba = xgb_model.predict_proba(X_test_scaled)[:, 1]
    lgb_proba = lgb_model.predict_proba(X_test_scaled)[:, 1]
    
    # Weighted soft voting (give more weight to better performers)
    ensemble_proba = (rf_proba * 0.4 + xgb_proba * 0.3 + lgb_proba * 0.3)
    y_pred = (ensemble_proba > 0.5).astype(int)
    
    # ============================================================
    # EVALUATE
    # ============================================================
    print("\n" + "="*70)
    print("ADVANCED MODEL RESULTS (ENSEMBLE)")
    print("="*70)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, ensemble_proba)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"\nTest Set Results:")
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
    
    print(f"  Random Forest accuracy:  {rf_acc*100:.2f}%")
    print(f"  XGBoost accuracy:        {xgb_acc*100:.2f}%")
    print(f"  LightGBM accuracy:       {lgb_acc*100:.2f}%")
    print(f"  Ensemble accuracy:       {accuracy*100:.2f}% ⭐")
    
    # ============================================================
    # SAVE MODELS
    # ============================================================
    print("\n" + "="*70)
    print("SAVING ADVANCED MODELS")
    print("="*70)
    
    pickle.dump(rf_model, open('models/advanced_rf.pkl', 'wb'))
    print("\n✓ Random Forest saved")
    
    pickle.dump(xgb_model, open('models/advanced_xgb.pkl', 'wb'))
    print("✓ XGBoost saved")
    
    pickle.dump(lgb_model, open('models/advanced_lgb.pkl', 'wb'))
    print("✓ LightGBM saved")
    
    pickle.dump(scaler_features, open('models/feature_scaler.pkl', 'wb'))
    print("✓ Feature scaler saved")
    
    # Save results
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc),
        'training_time_seconds': elapsed,
        'model_type': 'ensemble_advanced',
        'models': ['random_forest', 'xgboost', 'lightgbm'],
        'weights': [0.4, 0.3, 0.3],
        'smote_applied': True,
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
    
    with open('models/advanced_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("✓ Results saved to: models/advanced_results.json")
    
    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "="*70)
    print("✓ ADVANCED MODEL TRAINING COMPLETE!")
    print("="*70)
    print("\nSummary:")
    print(f"  Ensemble accuracy: {accuracy*100:.2f}%")
    print(f"  Training time: {elapsed:.2f} seconds ⚡")
    print(f"  Models: Random Forest + XGBoost + LightGBM")
    print(f"  Balancing: SMOTE applied")
    
    if accuracy >= 0.80:
        print(f"  Status: ✓✓✓ EXCELLENT (≥80%)")
    elif accuracy >= 0.75:
        print(f"  Status: ✓✓ VERY GOOD (≥75%)")
    elif accuracy >= 0.70:
        print(f"  Status: ✓ GOOD (≥70%)")
    else:
        print(f"  Status: ~ Acceptable")
    
    print(f"\nComparison to Baseline:")
    print(f"  Baseline accuracy: 86.14%")
    print(f"  Advanced accuracy: {accuracy*100:.2f}%")
    
    if accuracy > 0.8614:
        improvement = (accuracy - 0.8614) / 0.8614 * 100
        print(f"  Change: +{improvement:.2f}%")
    else:
        improvement = (0.8614 - accuracy) / 0.8614 * 100
        print(f"  Change: -{improvement:.2f}%")
    
    print(f"\nNext step: Run 4_test_new_stock.py to test on new data!")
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