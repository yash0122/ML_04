# PRODIGY_ML_04 - Hand Gesture Recognition

This project builds a fast, fully local hand-gesture classifier for `rock`, `paper`, and `scissors` using synthetic image generation and a scikit-learn pipeline.

## What It Includes

- Synthetic dataset generation with Pillow
- Preprocessing and feature flattening
- Logistic Regression classifier
- Evaluation with accuracy, precision, recall, F1, and confusion matrix
- Saved model and generated plots

## Run

```bash
python src/main.py --output-dir artifacts
```

## Outputs

- `artifacts/figures/sample_gestures.png`
- `artifacts/figures/confusion_matrix.png`
- `artifacts/models/hand_gesture_classifier.joblib`
- `artifacts/metrics.json`

## Future Improvements

- Replace synthetic samples with a real webcam dataset
- Add real-time inference with OpenCV
- Compare Logistic Regression with SVM and CNN baselines
