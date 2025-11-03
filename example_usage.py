"""
Example usage scripts for the traffic symbol prediction system
"""

import numpy as np
from model import create_model, TrafficSymbolModel
from preprocessing import ImagePreprocessor
from inference import RealTimePredictor


def example_1_create_and_view_model():
    """
    Example 1: Create and view model architecture
    """
    print("=" * 60)
    print("Example 1: Create and View Model Architecture")
    print("=" * 60)
    
    # Create model
    model = create_model()
    
    # Display architecture
    model.summary()
    
    print("\nModel created successfully!")
    print(f"Total parameters: {model.model.count_params():,}")


def example_2_preprocess_images():
    """
    Example 2: Image preprocessing demonstration
    """
    print("\n" + "=" * 60)
    print("Example 2: Image Preprocessing")
    print("=" * 60)
    
    # Create preprocessor
    preprocessor = ImagePreprocessor(target_size=(64, 64), normalize=True)
    
    # Create sample images
    sample_images = [
        np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8),
        np.random.randint(0, 255, (200, 150, 3), dtype=np.uint8),
        np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8),
    ]
    
    print(f"\nOriginal image shapes:")
    for i, img in enumerate(sample_images):
        print(f"  Image {i+1}: {img.shape}")
    
    # Preprocess batch
    preprocessed = preprocessor.preprocess_batch(sample_images)
    
    print(f"\nPreprocessed batch shape: {preprocessed.shape}")
    print(f"Value range: [{preprocessed.min():.2f}, {preprocessed.max():.2f}]")
    print("All images resized to (64, 64, 3) and normalized!")


def example_3_train_dummy_model():
    """
    Example 3: Training with dummy data (for demonstration)
    """
    print("\n" + "=" * 60)
    print("Example 3: Model Training (Dummy Data)")
    print("=" * 60)
    
    # Create dummy training data
    print("\nGenerating dummy training data...")
    num_samples = 1000
    num_classes = 43
    
    X_train = np.random.rand(num_samples, 64, 64, 3).astype(np.float32)
    y_train = np.random.randint(0, num_classes, size=(num_samples,))
    
    # Convert labels to one-hot encoding
    from tensorflow.keras.utils import to_categorical
    y_train_cat = to_categorical(y_train, num_classes)
    
    # Create and compile model
    print("\nCreating model...")
    model = TrafficSymbolModel()
    model.build_model()
    model.compile_model()
    
    print("\nTraining for 2 epochs (demo only)...")
    history = model.train(
        X_train, y_train_cat,
        epochs=2,
        batch_size=32
    )
    
    print("\nTraining completed!")
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.4f}")


def example_4_single_image_prediction():
    """
    Example 4: Predict on a single image (requires trained model)
    """
    print("\n" + "=" * 60)
    print("Example 4: Single Image Prediction")
    print("=" * 60)
    
    print("\nThis example requires a trained model.")
    print("\nTo use this example:")
    print("1. Train a model using: python train.py")
    print("2. Place test image in the directory")
    print("3. Run: python inference.py --image test_image.jpg")
    
    print("\nExample code:")
    print("""
from inference import RealTimePredictor

# Initialize predictor with trained model
predictor = RealTimePredictor('models/traffic_symbol_model.h5')

# Predict on single image
result = predictor.predict_image('test_image.jpg')

# Display result
import cv2
cv2.imshow('Prediction', result)
cv2.waitKey(0)
cv2.destroyAllWindows()
    """)


def example_5_webcam_inference():
    """
    Example 5: Real-time inference from webcam
    """
    print("\n" + "=" * 60)
    print("Example 5: Real-time Webcam Inference")
    print("=" * 60)
    
    print("\nThis example requires a trained model and webcam.")
    print("\nTo use this example:")
    print("1. Train a model using: python train.py")
    print("2. Connect a webcam to your computer")
    print("3. Run: python inference.py --source 0")
    
    print("\nExample code:")
    print("""
from inference import RealTimePredictor

# Initialize predictor
predictor = RealTimePredictor('models/traffic_symbol_model.h5')

# Process webcam feed (press 'q' to quit)
predictor.process_video(video_source=0)
    """)


def example_6_custom_model_config():
    """
    Example 6: Creating model with custom configuration
    """
    print("\n" + "=" * 60)
    print("Example 6: Custom Model Configuration")
    print("=" * 60)
    
    # Create model with custom parameters
    custom_model = TrafficSymbolModel(
        input_shape=(32, 32, 3),  # Smaller input size
        num_classes=10            # Fewer classes
    )
    
    custom_model.build_model()
    custom_model.compile_model(learning_rate=0.0001)
    
    print("\nCustom model created!")
    print(f"Input shape: {custom_model.input_shape}")
    print(f"Number of classes: {custom_model.num_classes}")
    print(f"Total parameters: {custom_model.model.count_params():,}")
    
    custom_model.summary()


def example_7_roi_detection():
    """
    Example 7: Region of Interest detection
    """
    print("\n" + "=" * 60)
    print("Example 7: ROI Detection")
    print("=" * 60)
    
    # Create preprocessor
    preprocessor = ImagePreprocessor()
    
    # Create a dummy image with some colored regions
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Add some red regions (simulating traffic signs)
    dummy_image[100:150, 200:250] = [200, 0, 0]  # Red region
    dummy_image[300:380, 400:480] = [0, 0, 200]  # Blue region
    
    print("\nDetecting regions of interest...")
    bboxes = preprocessor.detect_roi(dummy_image)
    
    print(f"Found {len(bboxes)} potential traffic signs")
    for i, bbox in enumerate(bboxes):
        x, y, w, h = bbox
        print(f"  Region {i+1}: x={x}, y={y}, w={w}, h={h}")


def main():
    """
    Run all examples
    """
    print("\n" + "=" * 60)
    print("TRAFFIC SYMBOL PREDICTION - USAGE EXAMPLES")
    print("=" * 60)
    
    try:
        # Example 1: Model architecture
        example_1_create_and_view_model()
        
        # Example 2: Preprocessing
        example_2_preprocess_images()
        
        # Example 3: Training (dummy data)
        print("\nSkipping Example 3 (training) - uncomment to run")
        # example_3_train_dummy_model()
        
        # Example 4: Single image prediction
        example_4_single_image_prediction()
        
        # Example 5: Webcam inference
        example_5_webcam_inference()
        
        # Example 6: Custom configuration
        example_6_custom_model_config()
        
        # Example 7: ROI detection
        example_7_roi_detection()
        
        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Some examples require TensorFlow to be installed.")
        print("Install dependencies: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
