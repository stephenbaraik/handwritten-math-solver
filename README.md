# Handwritten Math Equation Recognizer

This project recognizes handwritten equations by combining OpenCV-based segmentation, a CNN classifier, and SymPy evaluation.

## What Was Updated

- Streamlit UI is now the main polished interface and includes:
  - Drawing/upload tabs for inference
  - Configurable model path input (for Colab-trained model files)
  - Segmented symbol visualization and per-symbol confidence
  - Manual symbol correction and re-evaluation
  - Dedicated **Model Performance** tab showing test metrics, per-class report, and training curves
- Inference now supports loading from a custom model path.
- Training now exports analytics artifacts used by the UI:
  - `metrics.json`
  - `classification_report.json`
  - `training_history.json`
  - `confusion_matrix.npy`

## Local Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

## Local Train (optional)

```bash
python -m src.data_pipeline
python -m src.train
```

Artifacts are saved into `models/`.

## Train on Colab (T4 GPU) and Save to Google Drive

Use the script:

- `notebooks/colab_train_t4.py`

In Colab:

```python
!python notebooks/colab_train_t4.py
```

It will:

1. Mount Google Drive
2. Build/augment dataset and train on GPU
3. Save these files to:
   - `/content/drive/MyDrive/rancel_math_recognizer/math_symbol_cnn.keras`
   - `/content/drive/MyDrive/rancel_math_recognizer/training_history.json`
   - `/content/drive/MyDrive/rancel_math_recognizer/metrics.json`
   - `/content/drive/MyDrive/rancel_math_recognizer/classification_report.json`
   - `/content/drive/MyDrive/rancel_math_recognizer/confusion_matrix.npy`
   - `/content/drive/MyDrive/rancel_math_recognizer/label_map.json`

Then copy those files into your local `models/` folder (or point Streamlit to the local path you synced from Drive).

## Run Streamlit UI

```bash
streamlit run app.py
```

In sidebar:

- Set **Model Path** to your trained `.keras` model path.
- Keep analytics files in the same directory as the model for automatic performance display.

## Notes

- Supported symbols: `0-9`, `+`, `-`, `*`, `/`, `(`, `)`
- Segmentation includes thresholding, contour extraction, grouping, sorting, and ROI normalization.
