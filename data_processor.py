"""
Advanced data processor for 80% accuracy
- Complete technical indicators
- Proper feature scaling
- Data augmentation
- Class balancing
- FIXED: Handles string data types
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle
from ta import momentum, trend, volatility

# Handle both relative and absolute imports
try:
    from .config import *
except ImportError:
    from config import *


def extract_temporal_features_for_ui(X):
    """Extract temporal features for UI prediction (176 features)."""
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


def load_and_prepare_data(csv_path, augment=False):
    """Load and prepare stock data with advanced features"""
    print(f"\n{'='*60}")
    print(f"LOADING DATA: {csv_path}")
    print(f"{'='*60}")
    
    # Load CSV
    df = pd.read_csv(csv_path, index_col=0)
    
    # FIX: Convert all numeric columns to float
    numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close']
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna()
    print(f"Loaded {len(df)} rows")
    print(f"Data types after conversion:")
    print(f"  Close: {df['Close'].dtype}")
    print(f"  Volume: {df['Volume'].dtype}")
    
   
    # STEP 1: CALCULATE TARGET (VOLATILITY)
    
    print("\n[1/4] Calculating volatility target...")
    
    df['Daily_Return'] = df['Close'].pct_change()
    df['Future_Volatility'] = df['Daily_Return'].rolling(5).std().shift(-5)
    
    vol_threshold = df['Future_Volatility'].median()
    df['Volatility_High'] = (df['Future_Volatility'] > vol_threshold).astype(int)
    
    print(f" ✓ Volatility threshold: {vol_threshold:.6f}")
    print(f" ✓ HIGH volatility: {df['Volatility_High'].sum()} ({df['Volatility_High'].sum()/len(df)*100:.1f}%)")
    print(f" ✓ LOW volatility: {(1-df['Volatility_High']).sum()} ({(1-df['Volatility_High']).sum()/len(df)*100:.1f}%)")
    
   
    # STEP 2: ADVANCED TECHNICAL INDICATORS
   
    print("\n[2/4] Engineering features (advanced)...")
    
    # Trend indicators
    df['MA_5'] = df['Close'].rolling(5).mean()
    df['MA_20'] = df['Close'].rolling(20).mean()
    df['MA_50'] = df['Close'].rolling(50).mean()
    df['MA_200'] = df['Close'].rolling(200).mean()
    
    # Momentum indicators
    df['RSI'] = momentum.rsi(df['Close'], window=14)
    df['RSI_14'] = momentum.rsi(df['Close'], window=14)
    df['RSI_7'] = momentum.rsi(df['Close'], window=7)
    
    # MACD
    df['MACD'] = trend.macd_diff(df['Close'])
    try:
        df['MACD_Signal'] = trend.macd_signal(df['Close'])
    except:
        
        df['MACD_Signal'] = df['MACD'].rolling(9).mean()
    
    # Volatility
    df['Volatility_20d'] = df['Daily_Return'].rolling(20).std()
    df['Volatility_5d'] = df['Daily_Return'].rolling(5).std()
    df['ATR'] = volatility.average_true_range(df['High'], df['Low'], df['Close'])
    
    # Bollinger Bands
    df['Bollinger_High'] = volatility.bollinger_hband(df['Close'], window=20)
    df['Bollinger_Low'] = volatility.bollinger_lband(df['Close'], window=20)
    df['Bollinger_Pct'] = volatility.bollinger_pband(df['Close'], window=20)
    
    # ADX (Average Directional Index)
    df['ADX'] = trend.adx(df['High'], df['Low'], df['Close'])
    
    # CCI (Commodity Channel Index) - manual calculation
    def calculate_cci(high, low, close, period=20):
        tp = (high + low + close) / 3.0
        sma = tp.rolling(period).mean()
        mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean())
        cci = (tp - sma) / (0.015 * mad)
        return cci
    
    df['CCI'] = calculate_cci(df['High'], df['Low'], df['Close'])
    
    # Volume indicators
    df['Volume_MA'] = df['Volume'].rolling(20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
    
    # Price indicators
    df['HL_Range'] = (df['High'] - df['Low']) / df['Close']
    df['CO_Range'] = abs(df['Close'] - df['Open']) / df['Open']
    
    # Clean NaN
    df = df.dropna()
    print(f" ✓ Features created. Shape: {df.shape}")
    
    
    # STEP 3: PREPARE FEATURES AND TARGET
   
    print("\n[3/4] Preparing features...")
    
    feature_cols = [col for col in FEATURES if col in df.columns]
    print(f" ✓ Using {len(feature_cols)} features")
    print(f"   Features: {feature_cols}")
    
    X = df[feature_cols].values
    y = df['Volatility_High'].values
    
    # Remove any NaN or Inf
    mask = ~(np.isnan(X).any(axis=1) | np.isinf(X).any(axis=1))
    X = X[mask]
    y = y[mask]
    
    print(f" ✓ After cleaning: X shape {X.shape}, y shape {y.shape}")
    
    
    # STEP 4: NORMALIZE AND CREATE SEQUENCES
 
    print("\n[4/4] Creating sequences...")
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X)
    
    # Create sequences
    X_seq = []
    y_seq = []
    for i in range(len(X_scaled) - SEQUENCE_LENGTH):
        X_seq.append(X_scaled[i:i+SEQUENCE_LENGTH])
        y_seq.append(y[i+SEQUENCE_LENGTH])
    
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    
    print(f" ✓ Sequences shape: {X_seq.shape}")
    print(f" ✓ Ready for training!")
    
    return X_seq, y_seq, scaler


def split_data(X, y):
    """Train/Val/Test split with stratification"""
    from sklearn.model_selection import train_test_split
    
    # First split: 70% train, 30% temp (for val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, 
        test_size=0.30, 
        random_state=RANDOM_STATE,
        stratify=y  # Preserve class distribution
    )
    
    # Second split: Split temp into 50% val, 50% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp  # Preserve class distribution
    )
    
    print(f"\nData split (stratified):")
    print(f" Train: {X_train.shape} | {np.sum(y_train==1)} HIGH ({np.sum(y_train==1)/len(y_train)*100:.1f}%), {np.sum(y_train==0)} LOW ({np.sum(y_train==0)/len(y_train)*100:.1f}%)")
    print(f" Val:   {X_val.shape} | {np.sum(y_val==1)} HIGH ({np.sum(y_val==1)/len(y_val)*100:.1f}%), {np.sum(y_val==0)} LOW ({np.sum(y_val==0)/len(y_val)*100:.1f}%)")
    print(f" Test:  {X_test.shape} | {np.sum(y_test==1)} HIGH ({np.sum(y_test==1)/len(y_test)*100:.1f}%), {np.sum(y_test==0)} LOW ({np.sum(y_test==0)/len(y_test)*100:.1f}%)")
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def balance_classes(X, y):
    """Balance classes using SMOTE"""
    from imblearn.over_sampling import SMOTE
    
    print(f"\nBalancing classes using SMOTE...")
    
    # Reshape for SMOTE if needed
    n_samples, n_timesteps, n_features = X.shape
    X_reshaped = X.reshape(n_samples, -1)
    
    smote = SMOTE(random_state=RANDOM_STATE)
    X_balanced, y_balanced = smote.fit_resample(X_reshaped, y)
    
    # Reshape back
    X_balanced = X_balanced.reshape(-1, n_timesteps, n_features)
    
    print(f" ✓ After balancing:")
    print(f" HIGH: {np.sum(y_balanced==1)} ({np.sum(y_balanced==1)/len(y_balanced)*100:.1f}%)")
    print(f" LOW:  {np.sum(y_balanced==0)} ({np.sum(y_balanced==0)/len(y_balanced)*100:.1f}%)")
    
    return X_balanced, y_balanced