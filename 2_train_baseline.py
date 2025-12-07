"""
Step 2: Train Baseline Model - RANDOM FOREST APPROACH
Uses Random Forest with proper hyperparameters for better accuracy
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pickle
import json
import numpy as np
from data_processor import load_and_prepare_data, split_data
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
import time

os.makedirs('models', exist_ok=True)

print("\n" + "="*70)
print("STEP 2: BASELINE MODEL TRAINING (RANDOM FOREST)")
print("="*70)

def extract_temporal_features(X):
    """Extract time-series features from sequences"""
    n_samples = X.shape[0]
    
    # Temporal statistics
    mean_features = np.mean(X, axis=1)
    std_features = np.std(X, axis=1)
    min_features = np.min(X, axis=1)
    max_features = np.max(X, axis=1)
    trend_features = X[:, -1, :] - X[:, 0, :]
    range_features = max_features - min_features
    last_features = X[:, -1, :]
    
    # Additional time-series features
    # Slope (trend strength)
    slope_features = np.zeros((n_samples, X.shape[2]))
    for i in range(X.shape[2]):
        for j in range(n_samples):
            x_vals = np.arange(X.shape[1])
            y_vals = X[j, :, i]
            slope = np.polyfit(x_vals, y_vals, 1)[0]
            slope_features[j, i] = slope
    
    # Volatility of features (std of each feature over time)
    volatility_features = std_features.copy()
    
    # Quarter-based features
    q1 = np.mean(X[:, :X.shape[1]//4, :], axis=1)
    q2 = np.mean(X[:, X.shape[1]//4:X.shape[1]//2, :], axis=1)
    q3 = np.mean(X[:, X.shape[1]//2:3*X.shape[1]//4, :], axis=1)
    q4 = np.mean(X[:, 3*X.shape[1]//4:, :], axis=1)
    
    # Stack all features
    extracted = np.hstack([
        mean_features,       # 16
        std_features,        # 16
        min_features,        # 16
        max_features,        # 16
        trend_features,      # 16
        range_features,      # 16
        last_features,       # 16
        slope_features,      # 16
        q1, q2, q3, q4       # 64
    ])
    
    return extracted  # (samples, 224 features)

try:
    # ============================================================
    # LOAD AND PREPARE DATA
    # ============================================================
    print("\n[1/5] Loading and preparing AAPL data...")
    X, y, scaler = load_and_prepare_data('data/raw/AAPL.csv', augment=False)
    
    print("\n[2/5] Splitting data into train/val/test...")
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)
    
    # ============================================================
    # EXTRACT ENHANCED TEMPORAL FEATURES
    # ============================================================
    print("\n[3/5] Extracting enhanced temporal features...")
    
    X_train_features = extract_temporal_features(X_train)
    X_val_features = extract_temporal_features(X_val)
    X_test_features = extract_temporal_features(X_test)
    
    # Combine train + val
    X_combined = np.vstack([X_train_features, X_val_features])
    y_combined = np.hstack([y_train, y_val])
    
    print(f"   Original shape: {X_train.shape}")
    print(f"   Extracted features shape: {X_train_features.shape}")
    print(f"   Combined shape: {X_combined.shape}")
    print(f"   Features: Mean, Std, Min, Max, Trend, Range, Last,")
    print(f"             Slope, Volatility, Quarterly")
    
    # ============================================================
    # CALCULATE CLASS WEIGHTS
    # ============================================================
    print("\n[4/5] Training Random Forest with class balancing...")
    
    class_weights = compute_class_weight('balanced', 
                                        classes=np.unique(y_combined), 
                                        y=y_combined)
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
    
    print(f"   Class weights: LOW={class_weights[0]:.4f}, HIGH={class_weights[1]:.4f}")
    print(f"   ⏱ Estimated time: 30-60 seconds\n")
    
    start_time = time.time()
    
    # ============================================================
    # TRAIN RANDOM FOREST
    # ============================================================
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',  # Built-in class balancing
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    model.fit(X_combined, y_combined)
    
    elapsed = time.time() - start_time
    
    # ============================================================
    # EVALUATE MODEL
    # ============================================================
    print("\n[5/5] Evaluating on test set...")
    print("\n" + "="*70)
    print("BASELINE MODEL RESULTS")
    print("="*70)
    
    # Make predictions
    y_pred_prob = model.predict_proba(X_test_features)[:, 1]
    y_pred = model.predict(X_test_features)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    
    # Print results
    print(f"\nTest Set Results:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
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
    
    # Feature importance
    print(f"\nTop 20 Most Important Features:")
    feature_importance = sorted(
        enumerate(model.feature_importances_),
        key=lambda x: x[1],
        reverse=True
    )
    
    feature_names = ['Mean', 'Std', 'Min', 'Max', 'Trend', 'Range', 'Last', 'Slope', 'Vol', 'Q1', 'Q2', 'Q3', 'Q4']
    for rank, (feat_idx, importance) in enumerate(feature_importance[:20], 1):
        if feat_idx < 16:
            group = 'Mean'
            within = feat_idx
        elif feat_idx < 32:
            group = 'Std'
            within = feat_idx - 16
        elif feat_idx < 48:
            group = 'Min'
            within = feat_idx - 32
        elif feat_idx < 64:
            group = 'Max'
            within = feat_idx - 48
        elif feat_idx < 80:
            group = 'Trend'
            within = feat_idx - 64
        elif feat_idx < 96:
            group = 'Range'
            within = feat_idx - 80
        elif feat_idx < 112:
            group = 'Last'
            within = feat_idx - 96
        elif feat_idx < 128:
            group = 'Slope'
            within = feat_idx - 112
        else:
            group = 'Quarterly'
            within = feat_idx - 128
        
        print(f"  {rank:2d}. {group:8s} Feature {within:2d}: {importance:.4f}")
    
    # ============================================================
    # SAVE MODELS AND RESULTS
    # ============================================================
    print("\n" + "="*70)
    print("SAVING MODEL AND RESULTS")
    print("="*70)
    
    # Save model
    pickle.dump(model, open('models/baseline_model.pkl', 'wb'))
    print("\n✓ Model saved to: models/baseline_model.pkl")
    
    # Save scaler
    pickle.dump(scaler, open('models/scaler.pkl', 'wb'))
    print("✓ Scaler saved to: models/scaler.pkl")
    
    # Save results
    results = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'training_time_seconds': elapsed,
        'model_type': 'random_forest_baseline',
        'approach': 'enhanced_temporal_features',
        'extracted_features_count': 224,
        'confusion_matrix': {
            'tn': int(cm[0][0]),
            'fp': int(cm[0][1]),
            'fn': int(cm[1][0]),
            'tp': int(cm[1][1])
        }
    }
    
    with open('models/baseline_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("✓ Results saved to: models/baseline_results.json")
    
    print("\n" + "="*70)
    print("✓ BASELINE MODEL TRAINING COMPLETE!")
    print("="*70)
    print("\nSummary:")
    print(f"  Model accuracy: {accuracy*100:.2f}%")
    print(f"  Training time: {elapsed:.2f} seconds ⚡")
    print(f"  Model type: Random Forest")
    print(f"  Extracted features: 224 (Enhanced temporal features)")
    if accuracy >= 0.70:
        print(f"  Status: ✓ EXCELLENT (≥70%)")
    elif accuracy >= 0.65:
        print(f"  Status: ✓ GOOD (≥65%)")
    elif accuracy >= 0.60:
        print(f"  Status: ✓ ACCEPTABLE (≥60%)")
    else:
        print(f"  Status: ~ Needs improvement")
    print(f"\nNext step: Run 3_train_advanced.py for 80% accuracy!")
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
    print(f"\nTraceback:")
    print(traceback.format_exc())
    sys.exit(1)