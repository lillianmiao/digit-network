"""Download, cache, split and preprocess the MNIST digits.

Run ``python -m src.data`` to fetch the dataset and save a grid of samples.
"""

from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np

DATA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "mnist.npz"
RESULTS_DIR = PROJECT_DIR / "results"

IMAGE_SIZE = 28
NUM_CLASSES = 10
VAL_SIZE = 10_000
SEED = 0


def download_mnist(path=DATA_PATH):
    """Download MNIST to ``path`` unless it is already cached there."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL}")
    # Rename only once complete, so an interrupted download is never cached.
    partial_path = path.with_suffix(".part")
    urlretrieve(DATA_URL, partial_path)
    partial_path.replace(path)


def load_raw(path=DATA_PATH):
    """Return the original arrays as (x_train, y_train, x_test, y_test).

    Images are uint8 with shape (n, 28, 28); labels are uint8 with shape (n,).
    """
    download_mnist(path)
    with np.load(path) as arrays:
        return tuple(arrays[key] for key in ("x_train", "y_train", "x_test", "y_test"))


def preprocess(images):
    """Flatten (n, 28, 28) uint8 images to (n, 784) floats between 0 and 1."""
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def split_train_val(images, labels, val_size=VAL_SIZE, seed=SEED):
    """Shuffle, then hold out ``val_size`` examples for validation.

    Returns (x_train, y_train, x_val, y_val). The same seed gives the same split.
    """
    order = np.random.default_rng(seed).permutation(len(images))
    val_idx, train_idx = order[:val_size], order[val_size:]
    return images[train_idx], labels[train_idx], images[val_idx], labels[val_idx]


def load_data(seed=SEED):
    """Return preprocessed (x_train, y_train, x_val, y_val, x_test, y_test).

    The sizes are 50,000 training, 10,000 validation and 10,000 test examples.
    """
    x_rest, y_rest, x_test, y_test = load_raw()
    x_train, y_train, x_val, y_val = split_train_val(x_rest, y_rest, seed=seed)
    return (
        preprocess(x_train), y_train,
        preprocess(x_val), y_val,
        preprocess(x_test), y_test,
    )


def plot_samples(images, labels, path, per_digit=10, seed=SEED):
    """Save a grid of random samples from (n, 784) images, one row per digit."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(NUM_CLASSES, per_digit, figsize=(per_digit * 0.7, 7.5))
    for digit, row in enumerate(axes):
        chosen = rng.choice(np.flatnonzero(labels == digit), per_digit, replace=False)
        for ax, image in zip(row, images[chosen]):
            ax.imshow(image.reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="gray_r")
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
        row[0].set_ylabel(digit, rotation=0, labelpad=14, va="center", fontsize=14)
    fig.suptitle("MNIST training samples (label on the left)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    """Load the data, print a summary and save the sample grid."""
    x_train, y_train, x_val, y_val, x_test, y_test = load_data()
    for name, x, y in (
        ("train", x_train, y_train),
        ("validation", x_val, y_val),
        ("test", x_test, y_test),
    ):
        print(f"{name:<10}  images {x.shape}  labels {y.shape}  "
              f"pixels {x.min():.1f} to {x.max():.1f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "samples.png"
    plot_samples(x_train, y_train, path)
    print(f"Saved {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
