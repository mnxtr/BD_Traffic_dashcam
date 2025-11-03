"""
Training script for traffic symbol prediction model
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from model import create_model
from preprocessing import ImagePreprocessor
from config import MODEL_CONFIG, DATA_CONFIG


class ModelTrainer:
    """
    Handles the training process for traffic symbol model
    """
    
    def __init__(self):
        """
        Initialize the trainer
        """
        self.model = None
        self.history = None
        self.preprocessor = ImagePreprocessor()
        
    def prepare_data(self, X, y, test_size=0.2):
        """
        Prepare data for training
        
        Args:
            X: Image data
            y: Labels
            test_size: Proportion of data to use for validation
            
        Returns:
            Tuple of (X_train, X_val, y_train, y_val)
        """
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Preprocess images
        X_train = self.preprocessor.preprocess_batch(X_train)
        X_val = self.preprocessor.preprocess_batch(X_val)
        
        # Convert labels to categorical
        num_classes = MODEL_CONFIG['num_classes']
        y_train = to_categorical(y_train, num_classes)
        y_val = to_categorical(y_val, num_classes)
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Validation set: {X_val.shape[0]} samples")
        print(f"Number of classes: {num_classes}")
        
        return X_train, X_val, y_train, y_val
    
    def train_model(self, X_train, y_train, X_val, y_val):
        """
        Train the model
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_val: Validation images
            y_val: Validation labels
            
        Returns:
            Training history
        """
        # Create model
        print("Creating model...")
        self.model = create_model()
        self.model.summary()
        
        # Train model
        print("\nStarting training...")
        self.history = self.model.train(
            X_train, y_train, X_val, y_val,
            epochs=MODEL_CONFIG['epochs'],
            batch_size=MODEL_CONFIG['batch_size']
        )
        
        return self.history
    
    def save_model(self, filepath=None):
        """
        Save the trained model
        
        Args:
            filepath: Path to save the model
        """
        if filepath is None:
            filepath = DATA_CONFIG['model_save_path']
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        self.model.save_model(filepath)
    
    def plot_training_history(self, save_path='training_history.png'):
        """
        Plot and save training history
        
        Args:
            save_path: Path to save the plot
        """
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
        plt.close()
    
    def evaluate_model(self, X_test, y_test):
        """
        Evaluate the model on test data
        
        Args:
            X_test: Test images
            y_test: Test labels (one-hot encoded)
            
        Returns:
            Dictionary of evaluation metrics
        """
        print("\nEvaluating model...")
        results = self.model.model.evaluate(X_test, y_test, verbose=1)
        
        metrics = {
            'loss': results[0],
            'accuracy': results[1],
        }
        
        # Add top_k_accuracy if available
        if len(results) > 2:
            metrics['top_k_accuracy'] = results[2]
        
        print(f"\nTest Loss: {metrics['loss']:.4f}")
        print(f"Test Accuracy: {metrics['accuracy']:.4f}")
        if 'top_k_accuracy' in metrics:
            print(f"Top-3 Accuracy: {metrics['top_k_accuracy']:.4f}")
        
        return metrics


def load_dataset_example():
    """
    Example function to load a dataset
    This should be replaced with actual dataset loading logic
    
    Returns:
        Tuple of (X, y) where X is images and y is labels
    """
    print("=" * 60)
    print("DATASET LOADING EXAMPLE")
    print("=" * 60)
    print("\nThis is a placeholder function.")
    print("Replace this with your actual dataset loading code.")
    print("\nCommon traffic sign datasets:")
    print("  1. GTSRB (German Traffic Sign Recognition Benchmark)")
    print("  2. BTSD (Belgian Traffic Sign Dataset)")
    print("  3. CTSD (Chinese Traffic Sign Dataset)")
    print("\nExample code for GTSRB:")
    print("""
    import pandas as pd
    from PIL import Image
    
    # Load training data
    data = pd.read_csv('Train.csv')
    X = []
    y = []
    
    for idx, row in data.iterrows():
        img_path = row['Path']
        img = Image.open(img_path)
        X.append(np.array(img))
        y.append(row['ClassId'])
    
    X = np.array(X)
    y = np.array(y)
    """)
    
    return None, None


def main():
    """
    Main training function
    """
    print("Traffic Symbol Model Training")
    print("=" * 60)
    
    # Load dataset
    print("\n1. Loading dataset...")
    X, y = load_dataset_example()
    
    if X is None or y is None:
        print("\n" + "=" * 60)
        print("IMPORTANT: Please implement dataset loading")
        print("=" * 60)
        print("\nTo train the model:")
        print("1. Download a traffic sign dataset (e.g., GTSRB)")
        print("2. Implement the load_dataset_example() function")
        print("3. Run this script again")
        return
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Prepare data
    print("\n2. Preparing data...")
    X_train, X_val, y_train, y_val = trainer.prepare_data(X, y)
    
    # Train model
    print("\n3. Training model...")
    trainer.train_model(X_train, y_train, X_val, y_val)
    
    # Save model
    print("\n4. Saving model...")
    trainer.save_model()
    
    # Plot training history
    print("\n5. Plotting training history...")
    trainer.plot_training_history()
    
    # Evaluate model (if test data is available)
    print("\n6. Evaluation complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
