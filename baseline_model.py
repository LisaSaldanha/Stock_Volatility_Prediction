"""
Baseline LSTM Model (70-72% accuracy)
Simple architecture for comparison
"""

import tensorflow as tf

from config import *

# FUNCTION 1: BUILD BASELINE LSTM MODEL


def build_baseline_lstm(input_shape):
    """
    Build baseline LSTM model
    input_shape = (30, 16) meaning 30 days of data with 16 features
    """
    
    print("\n" + "="*60)
    
    print("BASELINE MODEL ARCHITECTURE")
    
    print("="*60)
   
    config = BASELINE_LSTM
    
    model = tf.keras.Sequential([
        
        # LAYER 1: LSTM LAYER
       
        tf.keras.layers.LSTM(config['lstm_units_1'], activation='relu', 
                            input_shape=input_shape, return_sequences=False),
       
        # LAYER 2: DENSE LAYER (Regular neural network layer)
       
        tf.keras.layers.Dense(config['dense_units'], activation='relu'),
        
        # LAYER 3: OUTPUT LAYER
       
        tf.keras.layers.Dense(1, activation='sigmoid')
        
    ])
    
   
    # COMPILE THE MODEL
    
    model.compile(
        
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        
        loss='binary_crossentropy',
        
        
        metrics=['accuracy']
       
    )
    
    print("\nModel Summary:")
   
    
    model.summary()
   
    
    return model
   
# FUNCTION 2: TRAIN THE BASELINE MODEL


def train_baseline(X_train, y_train, X_val, y_val):
    """
    Train baseline model
    X_train = training data (sequences of 30 days)
    y_train = training targets (HIGH or LOW volatility)
    X_val = validation data (used to check performance during training)
    y_val = validation targets
    """
    
    print("\n" + "="*60)
    
    
    print("TRAINING BASELINE MODEL")
    
    
    print("="*60)
    
    # BUILD THE MODEL
   
    
    model = build_baseline_lstm((X_train.shape[1], X_train.shape[2]))
   
    # EARLY STOPPING CALLBACK
   
    early_stop = tf.keras.callbacks.EarlyStopping(
        
        monitor='val_loss',
        
        patience=10,
        
        restore_best_weights=True,
        
        verbose=0
        
    )
    
    
    # TRAIN THE MODEL
   
    history = model.fit(
        
        X_train, y_train,
        
        epochs=100,
        
        batch_size=BATCH_SIZE,
        
        validation_data=(X_val, y_val),
        
        callbacks=[early_stop],
        
        verbose=1
        
    )
    
    return model, history
    