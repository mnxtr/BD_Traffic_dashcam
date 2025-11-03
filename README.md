# BD Traffic Dashcam - Real-Time Traffic Symbol Prediction

A deep learning-based system for real-time traffic symbol detection and classification using dashcam footage. This project implements a Convolutional Neural Network (CNN) optimized for accurate and fast inference on traffic signs.

## 🎯 Project Overview

This system can:
- **Detect** traffic symbols in real-time from video feeds or dashcam footage
- **Classify** 43 different types of traffic signs with high accuracy
- **Process** video streams efficiently with optimized inference
- **Provide** confidence scores for each prediction
- **Support** both live camera feeds and pre-recorded videos

## 🏗️ Model Architecture

The traffic symbol prediction model uses a deep Convolutional Neural Network with the following architecture:

### Architecture Components:
1. **Three Convolutional Blocks** - Each with:
   - 2 Convolutional layers (32, 64, 128 filters)
   - Batch Normalization for training stability
   - Max Pooling for spatial dimension reduction
   - Dropout (0.25) for regularization

2. **Dense Layers** - Fully connected layers:
   - Flatten layer
   - 512 neurons + Batch Norm + Dropout (0.5)
   - 256 neurons + Batch Norm + Dropout (0.5)
   - Output layer with 43 classes (softmax activation)

3. **Optimization**:
   - Adam optimizer with learning rate scheduling
   - Categorical cross-entropy loss
   - Early stopping and model checkpointing
   - Data augmentation for better generalization

### Input Specifications:
- **Image Size**: 64x64 RGB
- **Normalization**: Pixel values scaled to [0, 1]
- **Preprocessing**: Automatic resizing, contrast enhancement, ROI detection

## 📋 Requirements

### Core Dependencies:
```
tensorflow>=2.12.1
keras>=2.12.0
numpy>=1.23.0
opencv-python>=4.8.1.78
pillow>=10.3.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
pandas>=2.0.0
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/mnxtr/BD_Traffic_dashcam.git
cd BD_Traffic_dashcam

# Install dependencies
pip install -r requirements.txt
```

### 2. Model Training

```python
# Train the model with your dataset
python train.py

# The script will:
# - Load and preprocess your traffic sign dataset
# - Train the CNN model with data augmentation
# - Save the best model to models/traffic_symbol_model.h5
# - Generate training history plots
```

**Note**: You need to provide your own traffic sign dataset. Popular datasets include:
- [GTSRB](https://benchmark.ini.rub.de/) - German Traffic Sign Recognition Benchmark
- [BTSD](https://btsd.ethz.ch/shareddata/) - Belgian Traffic Sign Dataset

### 3. Real-Time Inference

#### From Webcam:
```bash
python inference.py --source 0
```

#### From Video File:
```bash
python inference.py --source path/to/video.mp4
```

#### From Single Image:
```bash
python inference.py --image path/to/image.jpg
```

#### With Custom Model:
```bash
python inference.py --model models/custom_model.h5 --source 0
```

#### Save Output Video:
```bash
python inference.py --source input.mp4 --output output.mp4
```

## 📁 Project Structure

```
BD_Traffic_dashcam/
├── config.py              # Configuration settings
├── model.py               # CNN model architecture
├── preprocessing.py       # Image preprocessing utilities
├── inference.py           # Real-time prediction script
├── train.py              # Model training script
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── models/               # Trained models directory
│   └── traffic_symbol_model.h5
└── data/                 # Dataset directory
    ├── train/
    └── test/
```

## 🔧 Configuration

Edit `config.py` to customize:

### Model Configuration:
```python
MODEL_CONFIG = {
    'input_shape': (64, 64, 3),
    'num_classes': 43,
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 0.001,
}
```

### Inference Configuration:
```python
INFERENCE_CONFIG = {
    'confidence_threshold': 0.85,  # Minimum confidence for prediction
    'frame_skip': 2,               # Process every nth frame
    'display_fps': True,           # Show FPS counter
}
```

## 🎯 Model Performance

Expected performance metrics:
- **Accuracy**: 95%+ on validation set
- **Inference Speed**: 30+ FPS on modern hardware
- **Model Size**: ~10-15 MB
- **Top-3 Accuracy**: 98%+

## 🔍 Features in Detail

### 1. Automatic Region of Interest Detection
- Color-based detection for red and blue signs
- Shape-based filtering for circular/rectangular signs
- Morphological operations for noise reduction

### 2. Real-Time Processing
- Optimized inference pipeline
- Frame skipping for performance
- Batch processing support
- GPU acceleration (if available)

### 3. Robust Preprocessing
- Automatic contrast enhancement (CLAHE)
- Image normalization
- Resizing and color space conversion
- Data augmentation during training

### 4. Confidence Scoring
- Softmax probability outputs
- Configurable confidence thresholds
- Top-K predictions available

## 📊 Usage Examples

### Example 1: Basic Model Creation
```python
from model import create_model

# Create and view model architecture
model = create_model()
model.summary()
```

### Example 2: Custom Training
```python
from model import TrafficSymbolModel
from preprocessing import ImagePreprocessor
import numpy as np

# Load your data
X_train = np.load('train_images.npy')
y_train = np.load('train_labels.npy')

# Create and train model
model = TrafficSymbolModel()
model.build_model()
model.compile_model()
history = model.train(X_train, y_train)
model.save_model('my_model.h5')
```

### Example 3: Prediction on Single Image
```python
from inference import RealTimePredictor

# Initialize predictor
predictor = RealTimePredictor('models/traffic_symbol_model.h5')

# Predict on image
result = predictor.predict_image('test_image.jpg')
```

## 🛠️ Development

### Testing the Model
```python
# View model architecture
python model.py

# Test preprocessing
python preprocessing.py
```

### Customization
- Modify `model.py` to change architecture
- Adjust `config.py` for hyperparameters
- Update `preprocessing.py` for custom preprocessing

## 📈 Performance Optimization

1. **GPU Acceleration**: Install `tensorflow-gpu` for faster training
2. **Model Quantization**: Reduce model size for edge deployment
3. **Frame Skipping**: Adjust `frame_skip` in config for speed/accuracy trade-off
4. **Batch Processing**: Process multiple frames simultaneously

## 🐛 Troubleshooting

### Common Issues:

**Issue**: Model file not found
```bash
# Ensure model is trained and saved
python train.py
```

**Issue**: Low FPS during inference
```bash
# Increase frame_skip in config.py
# Or reduce input resolution
```

**Issue**: Poor detection accuracy
```bash
# Check confidence_threshold in config.py
# Retrain with more data or augmentation
```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Support for additional traffic sign datasets
- Model architecture optimizations
- Mobile/embedded deployment
- Multi-language support for sign classification
- Enhanced visualization features

## 📝 License

This project is open source and available for educational and research purposes.

## 🙏 Acknowledgments

- GTSRB Dataset creators
- TensorFlow/Keras teams
- OpenCV community

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Note**: This is a research/educational project. For production deployment in safety-critical systems, additional validation and testing is required.