# Models Directory

This directory stores trained model files.

## Files

- `traffic_symbol_model.h5` - Main trained model (generated after training)
- `best_model.h5` - Best model checkpoint during training
- `class_names.txt` - List of class names for predictions

## Usage

Models are created by running:
```bash
python train.py
```

The trained model can be used for inference:
```bash
python inference.py --model models/traffic_symbol_model.h5
```

## Model Format

Models are saved in HDF5 format (.h5) which includes:
- Model architecture
- Trained weights
- Optimizer state
- Training configuration

## Note

Model files are large (typically 10-20 MB) and are excluded from git via `.gitignore`.
