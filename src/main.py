from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image, ImageDraw, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sns.set_theme(style='whitegrid', palette='pastel')

IMAGE_SIZE = 64
CLASS_NAMES = ['rock', 'paper', 'scissors']
RESAMPLE_BICUBIC = getattr(Image, 'Resampling', Image).BICUBIC


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    figures: Path
    models: Path
    metrics: Path


def setup_paths(output_dir: Path) -> ProjectPaths:
    figures = output_dir / 'figures'
    models = output_dir / 'models'
    figures.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    return ProjectPaths(root=output_dir, figures=figures, models=models, metrics=output_dir / 'metrics.json')


def _base_canvas(rng: np.random.Generator) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    bg = int(rng.integers(220, 250))
    img = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), (bg, bg, bg))
    return img, ImageDraw.Draw(img), bg


def _finalize(img: Image.Image, rng: np.random.Generator, bg: int) -> np.ndarray:
    img = img.rotate(float(rng.uniform(-10, 10)), resample=RESAMPLE_BICUBIC, fillcolor=(bg, bg, bg))
    if rng.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.0, 0.5))))
    return np.asarray(img, dtype=np.uint8)


def draw_rock(rng: np.random.Generator) -> np.ndarray:
    img, draw, bg = _base_canvas(rng)
    cx, cy = IMAGE_SIZE // 2, IMAGE_SIZE // 2
    tone = int(rng.integers(90, 140))
    draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(tone, tone, tone), outline=(40, 40, 40), width=3)
    draw.arc([cx - 22, cy - 18, cx + 22, cy + 12], start=20, end=160, fill=(50, 50, 50), width=2)
    return _finalize(img, rng, bg)


def draw_paper(rng: np.random.Generator) -> np.ndarray:
    img, draw, bg = _base_canvas(rng)
    skin = int(rng.integers(220, 245))
    outline = int(rng.integers(50, 80))
    cx, cy = IMAGE_SIZE // 2, IMAGE_SIZE // 2
    draw.rounded_rectangle([cx - 14, cy - 8, cx + 16, cy + 22], radius=6, fill=(skin, skin, skin), outline=(outline, outline, outline), width=2)
    for xoff in (-14, -6, 2, 10):
        draw.rounded_rectangle([cx + xoff, cy - 22, cx + xoff + 5, cy + 0], radius=2, fill=(skin, skin, skin), outline=(outline, outline, outline))
    return _finalize(img, rng, bg)


def draw_scissors(rng: np.random.Generator) -> np.ndarray:
    img, draw, bg = _base_canvas(rng)
    blade = int(rng.integers(180, 230))
    handle = int(rng.integers(50, 90))
    cx, cy = IMAGE_SIZE // 2, IMAGE_SIZE // 2
    draw.line([cx - 14, cy + 14, cx + 18, cy - 18], fill=(blade, blade, blade), width=4)
    draw.line([cx - 14, cy - 18, cx + 18, cy + 14], fill=(blade, blade, blade), width=4)
    draw.ellipse([cx - 22, cy + 8, cx - 10, cy + 20], outline=(handle, handle, handle), width=2)
    draw.ellipse([cx - 8, cy + 8, cx + 4, cy + 20], outline=(handle, handle, handle), width=2)
    draw.ellipse([cx + 6, cy - 24, cx + 18, cy - 12], outline=(handle, handle, handle), width=2)
    draw.ellipse([cx + 18, cy - 24, cx + 30, cy - 12], outline=(handle, handle, handle), width=2)
    return _finalize(img, rng, bg)


def generate_dataset(samples_per_class: int = 40, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    images, labels = [], []
    generators = [draw_rock, draw_paper, draw_scissors]
    for label, generator in enumerate(generators):
        for _ in range(samples_per_class):
            images.append(generator(rng))
            labels.append(label)
    x = np.asarray(images, dtype=np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.3, random_state=random_state, stratify=y)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp)
    return x_train, y_train, x_val, y_val, x_test, y_test


def preprocess(images: np.ndarray) -> np.ndarray:
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def build_model() -> Pipeline:
    return Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=500, random_state=42)),
    ])


def plot_samples(images: np.ndarray, labels: np.ndarray, output_path: Path, count: int = 9) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for ax, idx in zip(axes.flatten(), range(min(count, len(images)))):
        ax.imshow(images[idx])
        ax.set_title(CLASS_NAMES[int(labels[idx])])
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', cbar=False, ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Hand Gesture Confusion Matrix')
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Hand gesture recognition using scikit-learn')
    parser.add_argument('--output-dir', type=Path, default=Path('artifacts'))
    parser.add_argument('--image', type=Path, help='Optional path to a custom image for inference')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    paths = setup_paths(args.output_dir)

    x_train, y_train, x_val, y_val, x_test, y_test = generate_dataset()
    plot_samples(x_train, y_train, paths.figures / 'sample_gestures.png')

    x_train_f = preprocess(x_train)
    x_val_f = preprocess(x_val)
    x_test_f = preprocess(x_test)

    model = build_model()
    model.fit(np.vstack([x_train_f, x_val_f]), np.hstack([y_train, y_val]))
    predictions = model.predict(x_test_f)

    report = classification_report(y_test, predictions, target_names=CLASS_NAMES, output_dict=True)
    metrics = {
        'accuracy': float(report['accuracy']),
        'macro_f1': float(report['macro avg']['f1-score']),
        'macro_precision': float(report['macro avg']['precision']),
        'macro_recall': float(report['macro avg']['recall']),
    }
    plot_confusion(y_test, predictions, paths.figures / 'confusion_matrix.png')

    joblib.dump(model, paths.models / 'hand_gesture_classifier.joblib')
    with paths.metrics.open('w', encoding='utf-8') as fh:
        json.dump({'classification_report': report, 'summary': metrics}, fh, indent=2)

    logging.info('Metrics: %s', metrics)
    logging.info('Artifacts saved to %s', paths.root.resolve())

    if args.image:
        image = Image.open(args.image).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE))
        prediction = model.predict(preprocess(np.asarray([image])))[0]
        print(json.dumps({'class': CLASS_NAMES[int(prediction)]}, indent=2))


if __name__ == '__main__':
    main()
