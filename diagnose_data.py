"""
Diagnostic script to understand the data
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from data_processor import load_and_prepare_data, split_data

print("\n" + "="*70)
print("DATA DIAGNOSTIC")
print("="*70)

X, y, scaler = load_and_prepare_data('data/raw/AAPL.csv', augment=False)

print(f"\nSequence data:")
print(f"  Shape: {X.shape}")
print(f"  Samples: {X.shape[0]}")
print(f"  Timesteps: {X.shape[1]}")
print(f"  Features: {X.shape[2]}")

print(f"\nTarget distribution:")
unique, counts = np.unique(y, return_counts=True)
for label, count in zip(unique, counts):
    pct = count/len(y)*100
    print(f"  Class {label}: {count:4d} samples ({pct:5.1f}%)")

X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)

print(f"\nCurrent train/val/test split (from split_data):")
print(f"  Train - Total: {len(y_train)}")
print(f"         LOW: {np.sum(y_train==0)} ({np.sum(y_train==0)/len(y_train)*100:.1f}%)")
print(f"         HIGH: {np.sum(y_train==1)} ({np.sum(y_train==1)/len(y_train)*100:.1f}%)")

print(f"  Val   - Total: {len(y_val)}")
print(f"         LOW: {np.sum(y_val==0)} ({np.sum(y_val==0)/len(y_val)*100:.1f}%)")
print(f"         HIGH: {np.sum(y_val==1)} ({np.sum(y_val==1)/len(y_val)*100:.1f}%)")

print(f"  Test  - Total: {len(y_test)}")
print(f"         LOW: {np.sum(y_test==0)} ({np.sum(y_test==0)/len(y_test)*100:.1f}%)")
print(f"         HIGH: {np.sum(y_test==1)} ({np.sum(y_test==1)/len(y_test)*100:.1f}%)")

print(f"\n⚠️  ISSUE:")
if np.sum(y_test==1)/len(y_test) > 0.55 or np.sum(y_test==1)/len(y_test) < 0.45:
    print(f"  Test set is imbalanced! {np.sum(y_test==1)/len(y_test)*100:.1f}% HIGH vs 50% expected")
    print(f"  This causes models to predict HIGH too much")
else:
    print(f"  Test set looks balanced ✓")

print("\n" + "="*70)