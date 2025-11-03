"""
Deep Learning Model for Traffic Symbol Prediction
This module implements a CNN-based model for real-time traffic sign recognition
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from config import MODEL_CONFIG, PREPROCESSING_CONFIG


class TrafficSymbolModel:
    """
    Convolutional Neural Network for traffic symbol classification
    
    Architecture:
    - 3 Convolutional blocks with batch normalization and max pooling
    - Dropout layers for regularization
    - Dense layers for classification
    - Optimized for real-time inference
    """
    
    def __init__(self, input_shape=None, num_classes=None):
        """
        Initialize the traffic symbol prediction model
        
        Args:
            input_shape: Tuple of (height, width, channels)
            num_classes: Number of traffic sign classes to predict
        """
        self.input_shape = input_shape or MODEL_CONFIG['input_shape']
        self.num_classes = num_classes or MODEL_CONFIG['num_classes']
        self.model = None
        
    def build_model(self):
        """
        Build the CNN architecture for traffic symbol recognition
        
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # First Convolutional Block
            layers.Conv2D(32, (3, 3), activation='relu', 
                         input_shape=self.input_shape, padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second Convolutional Block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third Convolutional Block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Flatten and Dense Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output Layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        self.model = model
        return model
    
    def compile_model(self, learning_rate=None):
        """
        Compile the model with optimizer, loss, and metrics
        
        Args:
            learning_rate: Learning rate for the optimizer
        """
        lr = learning_rate or MODEL_CONFIG['learning_rate']
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
    def get_data_augmentation(self):
        """
        Create data augmentation generator for training
        
        Returns:
            ImageDataGenerator for data augmentation
        """
        aug_config = PREPROCESSING_CONFIG['augmentation']
        
        return ImageDataGenerator(
            rotation_range=aug_config['rotation_range'],
            width_shift_range=aug_config['width_shift_range'],
            height_shift_range=aug_config['height_shift_range'],
            zoom_range=aug_config['zoom_range'],
            horizontal_flip=aug_config['horizontal_flip'],
            fill_mode='nearest'
        )
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=None, batch_size=None):
        """
        Train the traffic symbol prediction model
        
        Args:
            X_train: Training images
            y_train: Training labels (one-hot encoded)
            X_val: Validation images
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Training history
        """
        epochs = epochs or MODEL_CONFIG['epochs']
        batch_size = batch_size or MODEL_CONFIG['batch_size']
        
        # Data augmentation
        datagen = self.get_data_augmentation()
        datagen.fit(X_train)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7
            ),
            keras.callbacks.ModelCheckpoint(
                'models/best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            )
        ]
        
        # Train the model
        if X_val is not None and y_val is not None:
            history = self.model.fit(
                datagen.flow(X_train, y_train, batch_size=batch_size),
                epochs=epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks,
                verbose=1
            )
        else:
            history = self.model.fit(
                datagen.flow(X_train, y_train, batch_size=batch_size),
                epochs=epochs,
                validation_split=MODEL_CONFIG['validation_split'],
                callbacks=callbacks,
                verbose=1
            )
        
        return history
    
    def predict(self, image):
        """
        Predict traffic symbol from image
        
        Args:
            image: Preprocessed image array
            
        Returns:
            Tuple of (class_index, confidence)
        """
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        predictions = self.model.predict(image, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = predictions[0][class_idx]
        
        return class_idx, confidence
    
    def save_model(self, filepath):
        """
        Save the trained model to disk
        
        Args:
            filepath: Path to save the model
        """
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a trained model from disk
        
        Args:
            filepath: Path to the saved model
        """
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def summary(self):
        """
        Print model architecture summary
        """
        if self.model:
            self.model.summary()
        else:
            print("Model not built yet. Call build_model() first.")


def create_model():
    """
    Factory function to create and compile a traffic symbol model
    
    Returns:
        Compiled TrafficSymbolModel instance
    """
    model = TrafficSymbolModel()
    model.build_model()
    model.compile_model()
    return model


if __name__ == "__main__":
    # Example usage and model summary
    print("Traffic Symbol Prediction Model")
    print("=" * 50)
    
    model = create_model()
    model.summary()
    
    print("\nModel created successfully!")
    print(f"Input shape: {MODEL_CONFIG['input_shape']}")
    print(f"Number of classes: {MODEL_CONFIG['num_classes']}")
    print(f"Total parameters: {model.model.count_params():,}")
