# Report: PRODIGY_ML_04 - Hand Gesture Recognition

## Objective
Classify basic hand gestures: rock, paper, and scissors.

## Dataset and Preprocessing
The project creates a synthetic image dataset with Pillow so the repository is fully executable without external downloads. Images are resized, flattened, and normalized.

## Feature Engineering
Each image is converted into a dense pixel vector for a simple but fast classification baseline.

## Model Training
A Logistic Regression classifier is trained on the generated gesture dataset.

## Evaluation Metrics
Accuracy, macro precision, macro recall, macro F1, and a confusion matrix summarize the model.

## Visualizations
The repository generates sample gesture images and a confusion matrix.

## Conclusion
The project is fast, portable, and suitable for a public internship submission.

## Future Improvements
Add webcam inference, increase the dataset size, and compare against a CNN-based model.
