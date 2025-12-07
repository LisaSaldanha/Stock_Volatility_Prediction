"""
Configuration for 80% accuracy volatility prediction
"""

# DATA SETTINGS - How to prepare and train the model

SEQUENCE_LENGTH = 30

BATCH_SIZE = 16

EPOCHS = 150

PATIENCE = 20

LEARNING_RATE = 0.0005

TRAIN_SPLIT = 0.70


VAL_SPLIT = 0.85

RANDOM_STATE = 42

# BASELINE MODEL CONFIG - A simple model to start with


BASELINE_LSTM = {
    
    
    'lstm_units_1': 32,
  
    'lstm_units_2': 16,
    
    'dense_units': 8,
   
    'dropout': 0.1,
    
}


# ADVANCED MODEL CONFIG - A more powerful model to reach 80%


ADVANCED_LSTM = {
   
    'lstm_units_1': 128,
    
    'lstm_units_2': 64,
    
    'lstm_units_3': 32,
   
    'dense_units': 32,
    
    'dropout': 0.3,
    
    'l2_regularization': 0.001,
   
    'use_batch_norm': True,
    
    'use_class_weights': True,
    
    'use_focal_loss': False,
    
}


# ENSEMBLE CONFIG - Combine multiple models for better accuracy


ENSEMBLE = {
    'xgboost_enabled': True,
    
    
    'lightgbm_enabled': True,
    
    
    'voting_strategy': 'soft',
    
}


# HYPERPARAMETER TUNING - Automatically find best settings


TUNE_HYPERPARAMS = True

N_TRIALS = 50

# FEATURES TO USE - Which data signals to feed into the model


FEATURES = [
    # List of technical indicators and price metrics to use
    
    'Daily_Return',
    # How much the stock price changed each day (in percentage)
    
    'MA_5',
    # 5-day moving average (average price over last 5 days)
    
    'MA_20',
    # 20-day moving average (smooths out short-term noise)
    
    'MA_50',
    # 50-day moving average (smooths out medium-term trends)
    
    'RSI',
    # Relative Strength Index (shows if stock is overbought/oversold)
    
    'MACD',
    # Moving Average Convergence Divergence (trend indicator)
    
    'MACD_Signal',
    # Signal line for MACD (used to spot trend changes)
    
    'Volatility_20d',
    # How much the price swings over 20 days (our target!)
    
    'ATR',
    # Average True Range (measures price volatility)
    
    'Volume_MA',
    # Moving average of trading volume (activity level)
    
    'Volume_Ratio',
    # Today's volume divided by average volume (unusual activity?)
    
    'HL_Range',
    # High price minus low price for the day (daily range)
    
    'Bollinger_High',
    # Upper Bollinger Band (upper price boundary)
    
    'Bollinger_Low',
    # Lower Bollinger Band (lower price boundary)
    
    'ADX',
    # Average Directional Index (trend strength indicator)
    
    'CCI'
    # Commodity Channel Index (price direction indicator)
]