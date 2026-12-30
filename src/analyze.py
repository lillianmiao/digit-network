"""Describe where the saved model fails, and how much digit position matters.

Run ``python -m src.analyze``. Mistakes are counted on the test set, only to
describe the final model. The position check uses the validation set.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.baseline import accuracy, save_metrics
from src.data import IMAGE_SIZE, NUM_CLASSES, PROJECT_DIR, RESULTS_DIR, load_data
from src.network import NeuralNetwork
from src.train import MODEL_PATH

CONFIDENT = 0.9
MAX_SHIFT = 4
DIRECTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


def confusion_matrix(labels, predictions, num_classes=NUM_CLASSES):
    """Count each (true, predicted) pair in a (k, k) array, true digits on rows."""
    pairs = labels.astype(int) * num_classes + predictions  # (n,), one number per pair
    return np.bincount(pairs, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def precision_recall(matrix):
    """Return (precision, recall) for each class, both shape (k,).

    Precision is the share of predictions of a digit that were right. Recall is
    the share of real examples of a digit that were found. A digit that is never
    predicted, or never appears, scores 0.
    """
    correct = np.diag(matrix)
    precision = correct / np.maximum(matrix.sum(axis=0), 1)
    recall = correct / np.maximum(matrix.sum(axis=1), 1)
    return precision, recall


def most_common_mixups(matrix, count=5):
    """Return the ``count`` largest mistakes as (true, predicted, times) tuples."""
    mistakes = matrix - np.diag(np.diag(matrix))
    largest = np.argsort(-mistakes, axis=None, kind="stable")[:count]
    rows, columns = np.unravel_index(largest, matrix.shape)
    return [(int(t), int(p), int(mistakes[t, p])) for t, p in zip(rows, columns)]


def most_confident_mistakes(probs, labels, count=25):
    """Return the indices of wrong predictions, from the most confident down."""
    wrong = np.flatnonzero(probs.argmax(axis=1) != labels)
    confidence = probs[wrong].max(axis=1)
    return wrong[np.argsort(-confidence, kind="stable")[:count]]


def confidence_summary(probs, labels, threshold=CONFIDENT):
    """Compare the confidence of (n, k) predictions with how often they are right."""
    confidence = probs.max(axis=1)  # (n,)
    correct = probs.argmax(axis=1) == labels  # (n,)
    confident = confidence >= threshold
    return {
        "mean_when_right": float(confidence[correct].mean()),
        "mean_when_wrong": float(confidence[~correct].mean()),
        "threshold": threshold,
        "accuracy_above_threshold": float(correct[confident].mean()),
        "share_above_threshold": float(confident.mean()),
    }


def shift_images(images, down, right):
    """Move (n, 784) images by whole pixels, filling the gap with black.

    Negative values move up or left. Pixels pushed over the edge are lost.
    """
    pad = max(abs(down), abs(right))
    grid = images.reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
    padded = np.pad(grid, ((0, 0), (pad, pad), (pad, pad)))
    top, left = pad - down, pad - right
    return padded[:, top:top + IMAGE_SIZE, left:left + IMAGE_SIZE].reshape(images.shape)


def shift_accuracies(network, x, y):
    """Return one dict per shift distance, with accuracy by direction and the mean."""
    results = []
    for distance in range(MAX_SHIFT + 1):
        by_direction = {
            name: accuracy(network.predict(shift_images(x, down * distance, right * distance)), y)
            for name, (down, right) in DIRECTIONS.items()
        }
        mean = float(np.mean(list(by_direction.values())))
        results.append({"pixels": distance, "mean_accuracy": mean, **by_direction})
    return results


def plot_confusion_matrix(matrix, path):
    """Save the counts as a grid, with color for the mistakes only."""
    is_diagonal = np.eye(len(matrix), dtype=bool)
    mistakes = np.ma.masked_array(matrix, mask=is_diagonal)
    colors = plt.get_cmap("Blues").with_extremes(bad="#e5e5e5")

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(mistakes, cmap=colors, vmin=0)
    for (row, column), count in np.ndenumerate(matrix):
        if row == column:
            color = "#191919"
        elif count == 0:
            color = "#b0b0b0"
        else:
            color = "white" if count > mistakes.max() * 0.6 else "#191919"
        ax.text(column, row, count, ha="center", va="center", color=color)
    ax.set(xticks=range(len(matrix)), yticks=range(len(matrix)),
           xlabel="Predicted digit", ylabel="True digit",
           title="Test set predictions (gray = correct, blue = mistakes)")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.colorbar(image, label="Number of mistakes", shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_mistakes(images, labels, probs, path):
    """Save 25 (784,) images in a grid, with the true and predicted digits."""
    fig, axes = plt.subplots(5, 5, figsize=(8, 9.8))
    for ax, image, label, row in zip(axes.flat, images, labels, probs):
        ax.imshow(image.reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="gray_r")
        ax.set_title(f"True {label}, read as {row.argmax()}\n{row.max():.2%} sure", fontsize=10)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_color("#cccccc")
    fig.suptitle("The 25 mistakes the model was most confident about (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_shift_accuracies(results, path):
    """Save mean accuracy against shift distance."""
    pixels = [r["pixels"] for r in results]
    means = [r["mean_accuracy"] for r in results]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(pixels, means, color="#257de0", linewidth=2, marker="o", markersize=8)
    for x, y in zip(pixels, means):
        ax.annotate(f"{y:.2%}", (x, y), xytext=(9, 8), textcoords="offset points",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set(xticks=pixels, xlim=(-0.2, MAX_SHIFT + 0.5), ylim=(0, 1.08),
           xlabel="Shift in pixels (images are 28 pixels wide)", ylabel="Validation accuracy",
           title="Accuracy when digits are moved off-center\n(mean of up, down, left and right)")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y", color="#e5e5e5", linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze_mistakes(network, x, y):
    """Print and plot the model's mistakes, and return the main numbers."""
    probs = network.predict_proba(x)
    matrix = confusion_matrix(y, probs.argmax(axis=1))
    precision, recall = precision_recall(matrix)
    mixups = most_common_mixups(matrix)
    confidence = confidence_summary(probs, y)
    worst = most_confident_mistakes(probs, y)

    print("Digit  precision  recall")
    for digit in range(NUM_CLASSES):
        print(f"{digit:>5}  {precision[digit]:>9.2%}  {recall[digit]:.2%}")
    print("Most common mix-ups: "
          + ", ".join(f"{t} read as {p} ({times} times)" for t, p, times in mixups))
    print(f"Mean confidence: {confidence['mean_when_right']:.2%} when right, "
          f"{confidence['mean_when_wrong']:.2%} when wrong")
    print(f"At least {CONFIDENT:.0%} confident: {confidence['share_above_threshold']:.2%} "
          f"of images, {confidence['accuracy_above_threshold']:.2%} accurate")

    plot_confusion_matrix(matrix, RESULTS_DIR / "confusion_matrix.png")
    plot_mistakes(x[worst], y[worst], probs[worst], RESULTS_DIR / "misclassified.png")
    return {
        "precision": precision.round(4).tolist(),
        "recall": recall.round(4).tolist(),
        "most_common_mixups": [
            {"true": t, "predicted": p, "count": times} for t, p, times in mixups
        ],
        "confidence": {name: round(value, 4) for name, value in confidence.items()},
    }


def analyze_shifts(network, x, y):
    """Print and plot accuracy on shifted images, and return the numbers."""
    results = shift_accuracies(network, x, y)
    for r in results:
        directions = ", ".join(f"{name} {r[name]:.2%}" for name in DIRECTIONS)
        print(f"Shifted {r['pixels']} px: {r['mean_accuracy']:.2%} ({directions})")
    plot_shift_accuracies(results, RESULTS_DIR / "shift_robustness.png")
    return [{name: round(value, 4) for name, value in r.items()} for r in results]


def main():
    """Analyze the saved model and save the plots and main numbers."""
    network = NeuralNetwork.load(MODEL_PATH)
    _, _, x_val, y_val, x_test, y_test = load_data()
    metrics_path = RESULTS_DIR / "metrics.json"
    save_metrics("analysis", analyze_mistakes(network, x_test, y_test), metrics_path)
    save_metrics("shift_robustness", analyze_shifts(network, x_val, y_val), metrics_path)
    print(f"Saved plots and metrics to {RESULTS_DIR.relative_to(PROJECT_DIR)}/")


if __name__ == "__main__":
    main()
