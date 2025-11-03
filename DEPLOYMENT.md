# Deployment Guide for Real-Time Traffic Symbol Prediction

This guide covers deploying the traffic symbol prediction model for real-time inference in various scenarios.

## 📋 Table of Contents
1. [System Requirements](#system-requirements)
2. [Pre-deployment Checklist](#pre-deployment-checklist)
3. [Deployment Scenarios](#deployment-scenarios)
4. [Performance Optimization](#performance-optimization)
5. [Edge Deployment](#edge-deployment)
6. [Troubleshooting](#troubleshooting)

## 🖥️ System Requirements

### Minimum Requirements (CPU Inference):
- **Processor**: Intel Core i5 or equivalent (2.5 GHz+)
- **RAM**: 4 GB
- **Storage**: 500 MB for model and dependencies
- **OS**: Windows 10+, Ubuntu 18.04+, macOS 10.14+
- **Python**: 3.8+

### Recommended Requirements (GPU Inference):
- **GPU**: NVIDIA GPU with 2GB+ VRAM (GTX 1050 or better)
- **Processor**: Intel Core i7 or equivalent
- **RAM**: 8 GB
- **CUDA**: 11.2+ (for TensorFlow GPU)
- **cuDNN**: 8.1+

### Dashcam Integration:
- **Camera**: 720p or higher resolution
- **Frame Rate**: 30 FPS minimum
- **Connection**: USB 3.0 or network streaming capability

## ✅ Pre-deployment Checklist

### 1. Model Training and Validation
```bash
# Ensure model is trained and saved
python train.py

# Verify model file exists
ls -lh models/traffic_symbol_model.h5

# Test model loading
python -c "from model import TrafficSymbolModel; m = TrafficSymbolModel(); m.load_model('models/traffic_symbol_model.h5')"
```

### 2. Performance Testing
```python
# Test inference speed
from inference import RealTimePredictor
import time

predictor = RealTimePredictor('models/traffic_symbol_model.h5')

# Benchmark on test video
start = time.time()
predictor.process_video('test_video.mp4')
print(f"Processing time: {time.time() - start:.2f}s")
```

### 3. Accuracy Validation
```python
# Validate on test set
from train import ModelTrainer
trainer = ModelTrainer()
trainer.model.load_model('models/traffic_symbol_model.h5')
metrics = trainer.evaluate_model(X_test, y_test)
print(f"Test Accuracy: {metrics['accuracy']:.2%}")
```

## 🚀 Deployment Scenarios

### Scenario 1: Desktop Application with Webcam

**Use Case**: Development, testing, demonstration

```bash
# Start real-time detection from webcam
python inference.py --source 0 --confidence 0.85

# With output recording
python inference.py --source 0 --output demo_output.mp4
```

**Configuration**:
```python
# In config.py
INFERENCE_CONFIG = {
    'confidence_threshold': 0.85,
    'frame_skip': 1,  # Process every frame
    'display_fps': True,
}
```

### Scenario 2: Dashcam Video Processing

**Use Case**: Offline analysis of dashcam footage

```bash
# Process dashcam video file
python inference.py --source /path/to/dashcam/video.mp4 --output annotated.mp4

# Batch processing multiple videos
for video in videos/*.mp4; do
    python inference.py --source "$video" --output "processed_$video"
done
```

**Configuration**:
```python
# In config.py
INFERENCE_CONFIG = {
    'confidence_threshold': 0.90,  # Higher threshold for safety
    'frame_skip': 2,  # Balance speed and accuracy
    'display_fps': False,  # Not needed for offline processing
}
```

### Scenario 3: Live Dashcam Stream

**Use Case**: Real-time monitoring in vehicles

```python
# Custom streaming implementation
from inference import RealTimePredictor
import cv2

predictor = RealTimePredictor('models/traffic_symbol_model.h5')

# Connect to IP camera or RTSP stream
stream_url = "rtsp://192.168.1.100:554/stream"
predictor.process_video(stream_url)
```

**Configuration**:
```python
# In config.py
INFERENCE_CONFIG = {
    'confidence_threshold': 0.88,
    'frame_skip': 3,  # Higher skip for network streams
    'display_fps': True,
}
```

### Scenario 4: Embedded System (Raspberry Pi)

**Use Case**: Standalone dashcam device

```bash
# Install TensorFlow Lite for Raspberry Pi
pip install tflite-runtime

# Convert model to TFLite format
python convert_to_tflite.py

# Run optimized inference
python inference_lite.py --source 0
```

**Optimization Steps**:
1. Model quantization (INT8)
2. Reduce input resolution (32x32)
3. Frame skipping (process every 5th frame)
4. Disable unnecessary features

## ⚡ Performance Optimization

### 1. GPU Acceleration

```bash
# Install TensorFlow GPU
pip uninstall tensorflow
pip install tensorflow-gpu

# Verify GPU availability
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

### 2. Model Optimization

```python
# Model quantization for faster inference
import tensorflow as tf

model = tf.keras.models.load_model('models/traffic_symbol_model.h5')

# Convert to TFLite with quantization
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

with open('models/model_quantized.tflite', 'wb') as f:
    f.write(tflite_model)
```

### 3. Inference Optimization

```python
# Adjust config.py for optimal performance
INFERENCE_CONFIG = {
    'confidence_threshold': 0.85,
    'frame_skip': 2,  # Adjust based on hardware
    'display_fps': True,
}

# Enable mixed precision (for GPUs)
# Add to model.py
from tensorflow.keras import mixed_precision
policy = mixed_precision.Policy('mixed_float16')
mixed_precision.set_global_policy(policy)
```

### 4. Batch Processing

```python
# Process multiple frames in batch
def process_batch(frames, predictor):
    predictions = []
    for frame in frames:
        pred = predictor.predict_frame(frame)
        predictions.append(pred)
    return predictions
```

## 🔌 Edge Deployment

### Raspberry Pi Setup

```bash
# System setup
sudo apt-get update
sudo apt-get install python3-pip python3-opencv

# Install dependencies
pip3 install -r requirements_rpi.txt

# Enable camera
sudo raspi-config
# Navigate to Interface Options > Camera > Enable

# Test camera
raspistill -o test.jpg

# Run inference
python3 inference.py --source 0 --confidence 0.88
```

### NVIDIA Jetson Nano

```bash
# Install JetPack SDK
# https://developer.nvidia.com/embedded/jetpack

# Install TensorRT for optimized inference
pip3 install pycuda
pip3 install tensorrt

# Convert model to TensorRT
python3 convert_to_tensorrt.py

# Run optimized inference
python3 inference_tensorrt.py --source 0
```

### Mobile Deployment (TensorFlow Lite)

```python
# Convert model for mobile
import tensorflow as tf

model = tf.keras.models.load_model('models/traffic_symbol_model.h5')
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]

tflite_model = converter.convert()
with open('models/model_mobile.tflite', 'wb') as f:
    f.write(tflite_model)
```

## 🔧 Troubleshooting

### Issue 1: Low FPS / Slow Inference

**Symptoms**: FPS < 10, laggy video stream

**Solutions**:
```python
# Increase frame_skip in config.py
INFERENCE_CONFIG['frame_skip'] = 5

# Reduce input resolution
MODEL_CONFIG['input_shape'] = (32, 32, 3)

# Use GPU if available
pip install tensorflow-gpu

# Disable unnecessary processing
INFERENCE_CONFIG['display_fps'] = False
```

### Issue 2: High Memory Usage

**Symptoms**: System slowdown, out of memory errors

**Solutions**:
```python
# Enable memory growth for GPU
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

# Reduce batch size
MODEL_CONFIG['batch_size'] = 16

# Close video stream properly
cap.release()
cv2.destroyAllWindows()
```

### Issue 3: Poor Detection Accuracy

**Symptoms**: Missing signs, false positives

**Solutions**:
```python
# Adjust confidence threshold
INFERENCE_CONFIG['confidence_threshold'] = 0.90

# Retrain with more data
python train.py

# Improve preprocessing
# Enable contrast enhancement in preprocessing.py
enhanced = preprocessor.enhance_contrast(image)
```

### Issue 4: Camera Connection Issues

**Symptoms**: Cannot open video source

**Solutions**:
```bash
# List available cameras
python -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"

# Test different camera indices
python inference.py --source 1
python inference.py --source 2

# Check camera permissions
sudo chmod 666 /dev/video0

# For IP cameras, verify RTSP URL
ffplay rtsp://192.168.1.100:554/stream
```

## 📊 Performance Benchmarks

### Expected Performance:

| Platform | FPS | Latency | Power |
|----------|-----|---------|-------|
| Desktop (GPU) | 60+ | 16ms | 50W |
| Desktop (CPU) | 30+ | 33ms | 15W |
| Laptop | 20-30 | 40ms | 20W |
| Raspberry Pi 4 | 10-15 | 80ms | 5W |
| Jetson Nano | 25-35 | 30ms | 10W |

## 🔒 Security Considerations

1. **Model Security**: Keep trained models secure
2. **Network Streams**: Use encrypted RTSP/HTTPS
3. **Data Privacy**: Anonymize or secure recorded footage
4. **Access Control**: Restrict access to deployment system

## 📈 Monitoring and Logging

```python
# Add logging to inference.py
import logging

logging.basicConfig(
    filename='inference.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Log predictions
logging.info(f"Detected: {class_name} (confidence: {confidence:.2f})")
```

## 🔄 Updates and Maintenance

```bash
# Update model
cp new_model.h5 models/traffic_symbol_model.h5

# Update dependencies
pip install --upgrade -r requirements.txt

# Test after updates
python inference.py --image test_image.jpg
```

---

For additional support or questions, please refer to the main README.md or open an issue on GitHub.
