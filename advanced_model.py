"""
Advanced LSTM Model (78-80% accuracy)
With regularization, batch norm, and optimization
"""


import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
from config import *

# FUNCTION 1: BUILD ADVANCED LSTM MODEL

def build_advanced_lstm(input_shape):
    """
    Build advanced LSTM model for 80% accuracy
    input_shape = (30, 16) meaning 30 days of data with 16 features
    """
    
    print("\n" + "="*60)
    print("ADVANCED MODEL ARCHITECTURE (FOR 80%)")
    print("="*60)
    
    config = ADVANCED_LSTM
 
    model = tf.keras.Sequential([
       
        # LAYER 1: FIRST LSTM LAYER
        
        tf.keras.layers.LSTM(config['lstm_units_1'], activation='relu', 
                            input_shape=input_shape, return_sequences=True,
                            kernel_regularizer=tf.keras.regularizers.l2(config['l2_regularization'])),
     
        
        tf.keras.layers.Dropout(config['dropout']),
        
        tf.keras.layers.BatchNormalization(),
      
        # LAYER 2: SECOND LSTM LAYER
       
        tf.keras.layers.LSTM(config['lstm_units_2'], activation='relu', 
                            return_sequences=True,
                            kernel_regularizer=tf.keras.regularizers.l2(config['l2_regularization'])),
        
        tf.keras.layers.Dropout(config['dropout']),
        
        tf.keras.layers.BatchNormalization(),
    
        # LAYER 3: THIRD LSTM LAYER (Additional depth)
        
        tf.keras.layers.LSTM(config['lstm_units_3'], activation='relu', 
                            return_sequences=False,
                            kernel_regularizer=tf.keras.regularizers.l2(config['l2_regularization'])),
        
        tf.keras.layers.Dropout(config['dropout']),
       
        
        tf.keras.layers.BatchNormalization(),
       
        
        
        # DENSE LAYERS (Process learned patterns)
        
        
        tf.keras.layers.Dense(config['dense_units'], activation='relu',
                             kernel_regularizer=tf.keras.regularizers.l2(config['l2_regularization'])),
       
        
        tf.keras.layers.Dropout(0.2),
        
        
        tf.keras.layers.BatchNormalization(),
       
        
        tf.keras.layers.Dense(16, activation='relu'),
        
        
        tf.keras.layers.Dropout(0.1),
       
        
       
        # OUTPUT LAYER
        
        
        tf.keras.layers.Dense(1, activation='sigmoid')
        
    ])
    
   
    # COMPILE  MODEL
 
    
    model.compile(
        
        
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        
        loss='binary_crossentropy',
        
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
       
    )
    
    print("\nModel Summary:")
   
    
    model.summary()
    
    
    return model


# FUNCTION 2: TRAIN THE ADVANCED MODEL


def train_advanced(X_train, y_train, X_val, y_val):
    # """
    # Train advanced model with class weights
    # X_train = training data (sequences of 30 days)
    # y_train = training targets (HIGH or LOW volatility)
    # X_val = validation data
    # y_val = validation targets
    # """
    
    print("\n" + "="*60)
    
    
    print("TRAINING ADVANCED MODEL")
  
    
    print("="*60)
   
    
    
    # BUILD THE MODEL
   
    
    model = build_advanced_lstm((X_train.shape[1], X_train.shape[2]))
   
    # COMPUTE CLASS WEIGHTS

    
    class_weights = compute_class_weight('balanced', 
                                         classes=np.unique(y_train),
                                         y=y_train)
   
    
    class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
   
    
    print(f"\nClass weights:")
 
    
    print(f"  Class 0 (LOW):  {class_weights[0]:.4f}")
    
    
    print(f"  Class 1 (HIGH): {class_weights[1]:.4f}")
   
    
   
    # EARLY STOPPING CALLBACK
    
    early_stop = tf.keras.callbacks.EarlyStopping(
       
        
        monitor='val_loss',
        
        patience=PATIENCE,
        
        restore_best_weights=True,
        
        
        verbose=0
        
    )
    
   
    # REDUCE LEARNING RATE ON PLATEAU
    
    
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        
        monitor='val_loss',
        
        factor=0.5,
        
        patience=10,
        
        min_lr=0.00001,
        
        verbose=0
       
    )
    
    
    # TRAIN THE MODEL
    
    history = model.fit(
       
        X_train, y_train,
    
        epochs=EPOCHS,
        
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        class_weight=class_weight_dict,
        callbacks=[early_stop, reduce_lr],
        verbose=1
        
    )
    
    return model, history
   