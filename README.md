# Handwritten Math Equation Recognizer

A complete end-to-end deep learning pipeline that recognizes handwritten mathematical equations from images or canvas drawings, segments individual symbols, classifies them with a CNN, reconstructs the equation, and computes the answer.

## Architecture

```
Image Input -> Segmentation (OpenCV) -> Classification (CNN) -> Parsing (SymPy) -> Answer
```

### Phase 1: Data Pipeline
- **Datasets**: MNIST (digits 0-9) + HASYv2 (operators +, -, x, /, (, ))
- **Augmentation**: Rotation, zoom, shift, shear, elastic distortion, morphological thickness variation
- **Normalization**: Pixel values scaled to [0, 1] for faster gradient convergence

### Phase 2: CNN Model
Two architectures available:
- **Sequential CNN**: 3 conv blocks (32->64->128 filters), BatchNorm, MaxPool, Dropout, Dense head
- **Residual CNN** (`--residual`): ResNet-style skip connections, GlobalAveragePooling, He initialization

Both use:
- **Label smoothing** (0.1) to prevent overconfident predictions
- **L2 regularization** to reduce overfitting
- **He normal initialization** for stable gradient flow with ReLU

### Phase 3: Image Segmentation
- **CLAHE** contrast normalization for uneven lighting
- **Adaptive + Otsu thresholding** with automatic fallback
- **Contour detection** with relative size filtering
- **Stroke grouping** for multi-component symbols (=, division sign)
- **Left-to-right sorting** to preserve equation order

### Phase 4: Inference & Post-Processing
- **Test-Time Augmentation (TTA)**: averages predictions over small rotations/shifts
- **Heuristic shape analysis**: detects plus-like crosses and slash-like diagonals
- **Confidence-weighted context repair**: fixes misrecognized operators between digits
- **SymPy evaluation**: safe mathematical expression parsing

### Phase 5: Streamlit UI
- Draw on canvas or upload image
- Displays segmented bounding boxes, per-symbol predictions with confidence
- Manual symbol correction and re-evaluation
- Model Performance tab: metrics, training curves, confusion matrix, per-class accuracy

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

## Training

```bash
# 1. Build dataset (downloads MNIST + HASYv2, augments, saves .npy files)
python -m src.data_pipeline

# 2. Train (choose one)
python -m src.train                    # Sequential CNN
python -m src.train --residual         # ResNet-style model
python -m src.train --residual --mixup # ResNet + mixup augmentation
```

Training artifacts saved to `models/`:
- `math_symbol_cnn.keras` - trained model
- `training_history.json` - accuracy/loss per epoch
- `metrics.json` - test accuracy, loss, TTA accuracy
- `classification_report.json` - per-class precision/recall/F1
- `confusion_matrix.npy` - full confusion matrix
- `confusion_matrix.png` - heatmap visualization
- `training_plots.png` - accuracy/loss curves

## Run

```bash
streamlit run app.py
```

## Training on Google Colab (GPU)

Use `notebooks/colab_train_t4.py` for GPU-accelerated training:

```python
!python notebooks/colab_train_t4.py
```

Saves artifacts to Google Drive. Copy into local `models/` or set `MODEL_PATH` env var.

## Tests

```bash
python -m pytest tests/ -v
```

72 tests covering equation parsing, segmentation, and inference heuristics.

## Supported Symbols

| Digits | Operators |
|--------|-----------|
| 0-9    | + - * / ( ) |

## Key Optimizations

| Area | Technique | Impact |
|------|-----------|--------|
| Model | Residual skip connections | Better gradient flow, deeper learning |
| Model | Label smoothing (0.1) | Prevents overconfident, brittle predictions |
| Model | He initialization + L2 reg | Stable training, reduced overfitting |
| Training | Cosine annealing LR | Better convergence vs fixed LR decay |
| Training | Hard-negative fine-tuning | Reduces operator/digit confusion |
| Training | Mixup augmentation | Smoother decision boundaries |
| Data | Elastic distortion | Simulates natural handwriting warping |
| Data | Morphological augmentation | Simulates different pen thicknesses |
| Segmentation | CLAHE + adaptive threshold | Handles uneven lighting, shadows |
| Segmentation | Relative size filtering | Rejects noise specks near real symbols |
| Inference | Test-Time Augmentation | More robust predictions via averaging |
| Inference | Shape heuristics (+, /) | Corrects common CNN confusions |
| Parser | Confidence-weighted repair | Fixes low-confidence misrecognitions |
