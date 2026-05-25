import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization, 
    LSTM, Conv1D, MaxPooling1D, Flatten,
    Input, Reshape, MultiHeadAttention, LayerNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, 
    EarlyStopping, 
    ReduceLROnPlateau,
    TensorBoard
)
from tensorflow.keras.regularizers import l2
import matplotlib.pyplot as plt
import json
import datetime

class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim//num_heads)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="relu"), 
            Dense(embed_dim),
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)

    def call(self, inputs, training):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

def load_data(data_dir):
    """Load preprocessed data with error handling and data validation."""
    try:
        X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
        X_val = np.load(os.path.join(data_dir, 'X_val.npy'))
        y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
        y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
        
        # Data validation
        assert len(X_train) == len(y_train), "Mismatch in training data and labels"
        assert len(X_val) == len(y_val), "Mismatch in validation data and labels"
        
        # Load class mapping
        with open(os.path.join(data_dir, 'class_mapping.json'), 'r') as f:
            class_to_idx = json.load(f)
        
        num_classes = len(class_to_idx)
        
        # Convert labels to one-hot encoding
        y_train = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
        y_val = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)
        
        # Add sequence length dimension for LSTM/Transformer
        if len(X_train.shape) == 2:
            X_train = np.expand_dims(X_train, axis=1)
            X_val = np.expand_dims(X_val, axis=1)
        
        return X_train, X_val, y_train, y_val, num_classes, class_to_idx
    
    except Exception as e:
        print(f"Error loading data: {e}")
        raise

def create_model(input_shape, num_classes, use_transformer=True):
    """Create an enhanced model with options for CNN-LSTM or Transformer architecture."""
    model = Sequential()
    
    # Input layer
    model.add(Input(shape=input_shape))
    
    if use_transformer:
        # Transformer-based architecture
        model.add(Dense(128, activation='relu'))
        model.add(LayerNormalization(epsilon=1e-6))
        model.add(Dropout(0.3))
        
        # Positional encoding could be added here for better sequence understanding
        model.add(TransformerBlock(embed_dim=128, num_heads=4, ff_dim=512))
        model.add(Dropout(0.3))
        
        # Global average pooling instead of Flatten to reduce parameters
        model.add(tf.keras.layers.GlobalAveragePooling1D())
        
    else:
        # CNN-LSTM architecture
        model.add(Reshape((input_shape[0]//3, 3)))  # Reshape for temporal data
        
        # Temporal Convolutional Layers with residual connections
        for filters in [64, 128, 256]:
            res = model.output
            model.add(Conv1D(filters, 3, padding='same', kernel_regularizer=l2(0.01)))
            model.add(BatchNormalization())
            model.add(tf.keras.layers.Activation('relu'))
            model.add(MaxPooling1D(2))
            model.add(Dropout(0.3))
            
            # Add residual connection if dimensions match
            if model.output_shape[1] == res.shape[1] and model.output_shape[2] == res.shape[2]:
                model.add(tf.keras.layers.Add()([res, model.output]))
        
        # LSTM layers
        model.add(LSTM(128, return_sequences=True, kernel_regularizer=l2(0.01)))
        model.add(Dropout(0.3))
        model.add(LSTM(64, kernel_regularizer=l2(0.01)))
        model.add(Dropout(0.3))
    
    # Common dense layers
    model.add(Dense(128, activation='relu', kernel_regularizer=l2(0.01)))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # Output layer
    model.add(Dense(num_classes, activation='softmax'))
    
    return model

def train():
    # Parameters
    # Determine project root
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    
    data_dir = os.path.join(project_root, 'data', 'processed')
    model_dir = os.path.join(project_root, 'models')
    
    batch_size = 64  # Increased batch size
    epochs = 200     # Increased epochs with early stopping
    learning_rate = 0.001
    use_transformer = True  # Toggle between Transformer and CNN-LSTM
    
    # Create model directory with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = os.path.join(model_dir, f"model_{timestamp}")
    os.makedirs(model_dir, exist_ok=True)
    
    # Enable mixed precision training if GPU is available
    if tf.config.list_physical_devices('GPU'):
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        print('Mixed precision enabled')
    
    # Load data
    X_train, X_val, y_train, y_val, num_classes, class_to_idx = load_data(data_dir)
    
    # Print dataset information
    print(f"\n{'='*50}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Number of classes: {num_classes}")
    print(f"Input shape: {X_train.shape[1:]}")
    print(f"Using {'Transformer' if use_transformer else 'CNN-LSTM'} architecture")
    print(f"Batch size: {batch_size}, Learning rate: {learning_rate}")
    print(f"Model directory: {model_dir}")
    print('='*50 + '\n')
    
    # Data augmentation
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.GaussianNoise(0.01),  # Using GaussianNoise instead of RandomNoise
    ])
    
    # Create model
    input_shape = X_train.shape[1:]
    model = create_model(input_shape, num_classes, use_transformer=use_transformer)
    
    # Learning rate schedule
    initial_learning_rate = learning_rate
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate,
        decay_steps=len(X_train)//batch_size * 10,  # 10 epochs
        alpha=0.1  # Minimum learning rate will be initial_lr * alpha
    )
    
    # Optimizer with weight decay
    optimizer = Adam(
        learning_rate=lr_schedule,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-07,
        amsgrad=False,
        weight_decay=0.01
    )
    
    # Compile model
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', 
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall'),
                tf.keras.metrics.AUC(name='auc')]
    )
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            os.path.join(model_dir, 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=20,  # Increased patience
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        TensorBoard(
            log_dir=os.path.join(model_dir, 'logs'),
            histogram_freq=1,
            update_freq='batch'
        )
    ]
    
    # Data generator with augmentation
    train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        preprocessing_function=lambda x: data_augmentation(x, training=True)
    )
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
        shuffle=True
    )
    
    # Save the final model
    model.save(os.path.join(model_dir, 'final_model.h5'))
    
    # Save class mapping
    with open(os.path.join(model_dir, 'class_mapping.json'), 'w') as f:
        json.dump(class_to_idx, f)
    
    # Plot training history
    plot_training_history(history, model_dir)
    
    return model, history

def plot_training_history(history, output_dir):
    """Plot training and validation metrics."""
    metrics = ['loss', 'accuracy', 'precision', 'recall', 'auc']
    
    for metric in metrics:
        plt.figure(figsize=(10, 6))
        
        # Plot training metric
        if metric in history.history:
            plt.plot(history.history[metric], label=f'Training {metric}')
        
        # Plot validation metric
        val_metric = f'val_{metric}'
        if val_metric in history.history:
            plt.plot(history.history[val_metric], label=f'Validation {metric}')
        
        plt.title(f'Model {metric.capitalize()}')
        plt.xlabel('Epoch')
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.grid(True)
        
        # Save figure
        plt.savefig(os.path.join(output_dir, f'training_{metric}.png'))
        plt.close()

if __name__ == "__main__":
    # Set memory growth for GPU if available
    physical_devices = tf.config.list_physical_devices('GPU')
    if len(physical_devices) > 0:
        try:
            for device in physical_devices:
                tf.config.experimental.set_memory_growth(device, True)
            print("GPU memory growth enabled")
        except RuntimeError as e:
            print(f"Error setting GPU memory growth: {e}")
    
    train()