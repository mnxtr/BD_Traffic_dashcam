"""
Configuration file for traffic symbol prediction model
"""

# Model Configuration
MODEL_CONFIG = {
    'input_shape': (64, 64, 3),  # Image size: 64x64 RGB
    'num_classes': 43,  # Standard traffic sign dataset has 43 classes
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
    'validation_split': 0.2,
}

# Data Configuration
DATA_CONFIG = {
    'train_data_path': 'data/train',
    'test_data_path': 'data/test',
    'model_save_path': 'models/traffic_symbol_model.h5',
    'class_names_path': 'models/class_names.txt',
}

# Real-time Prediction Configuration
INFERENCE_CONFIG = {
    'confidence_threshold': 0.85,  # Minimum confidence for prediction
    'frame_skip': 2,  # Process every nth frame for performance
    'display_fps': True,
    'overlay_color': (0, 255, 0),  # Green for bounding boxes
}

# Preprocessing Configuration
PREPROCESSING_CONFIG = {
    'image_size': (64, 64),
    'normalization': True,
    'augmentation': {
        'rotation_range': 15,
        'width_shift_range': 0.1,
        'height_shift_range': 0.1,
        'zoom_range': 0.1,
        'horizontal_flip': False,  # Traffic signs should not be flipped
    }
}
