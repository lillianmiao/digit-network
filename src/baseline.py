"""Nearest-average baseline: classify a digit by the closest class average.

Run ``python -m src.baseline`` to score it on the MNIST test set.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from src.data import (
    IMAGE_SIZE, NUM_CLASSES, PROJECT_DIR, RESULTS_DIR, load_raw, preprocess,
)


def compute_averages(images, labels, num_classes=NUM_CLASSES):
    """Average the (n, d) images of each class, giving (num_classes, d)."""
    return np.stack([
        images[labels == c].mean(axis=0, dtype=np.float64) for c in range(num_classes)
    ])


def squared_distances(images, averages):
    """Return the (n, k) squared distances from (n, d) images to (k, d) averages.

    Expanding |x - a|^2 = |x|^2 - 2 x.a + |a|^2 avoids an (n, k, d) array.
    """
    image_norms = (images ** 2).sum(axis=1, keepdims=True)  # (n, 1)
    average_norms = (averages ** 2).sum(axis=1)  # (k,)
    return image_norms - 2 * images @ averages.T + average_norms


def predict(images, averages):
    """Return the index of the closest average for each image, shape (n,)."""
    return squared_distances(images, averages).argmin(axis=1)


def accuracy(predictions, labels):
    """Return the fraction of predictions that match the labels."""
    return float((predictions == labels).mean())


def plot_averages(averages, path):
    """Save the (10, 784) class averages as a labeled 2 x 5 grid."""
    fig, axes = plt.subplots(2, 5, figsize=(7.5, 3.8))
    for digit, ax in enumerate(axes.flat):
        ax.imshow(averages[digit].reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="gray_r")
        ax.set_title(digit)
        ax.axis("off")
    fig.suptitle("Average image of each digit")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_metrics(name, values, path):
    """Store ``values`` under ``name`` in a JSON file, keeping other entries."""
    metrics = json.loads(path.read_text()) if path.exists() else {}
    metrics[name] = values
    path.write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    """Fit the baseline on all 60,000 non-test images and score it."""
    x_train, y_train, x_test, y_test = load_raw()
    averages = compute_averages(preprocess(x_train), y_train)
    test_accuracy = accuracy(predict(preprocess(x_test), averages), y_test)
    print(f"Baseline test accuracy: {test_accuracy:.2%}")

    RESULTS_DIR.mkdir(exist_ok=True)
    plot_path = RESULTS_DIR / "average_digits.png"
    metrics_path = RESULTS_DIR / "metrics.json"
    plot_averages(averages, plot_path)
    save_metrics("baseline", {"test_accuracy": test_accuracy}, metrics_path)
    print(f"Saved {plot_path.relative_to(PROJECT_DIR)}")
    print(f"Saved {metrics_path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
