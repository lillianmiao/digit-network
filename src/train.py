"""Train the network with mini-batch gradient descent.

Run ``python -m src.train`` to train on MNIST and save the model, its history
and the learning curves. Add ``--help`` to see the options.
"""

import argparse
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from src.augment import distort
from src.baseline import accuracy, save_metrics
from src.data import PROJECT_DIR, RESULTS_DIR, SEED, load_data
from src.network import NeuralNetwork, cross_entropy

MODEL_PATH = PROJECT_DIR / "models" / "digit_network.npz"

EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.1
HIDDEN_SIZE = 128

# Entries in metrics.json that describe the saved model.
MODEL_SCORES = ("network", "analysis", "shift_robustness")


def minibatches(x, y, batch_size, rng):
    """Shuffle, then yield (images, labels) batches that cover every example once.

    The last batch is smaller if ``batch_size`` does not divide evenly.
    """
    order = rng.permutation(len(x))
    for start in range(0, len(x), batch_size):
        batch = order[start:start + batch_size]
        yield x[batch], y[batch]


def score(network, x, y):
    """Return (loss, accuracy) on (n, d) images and (n,) labels."""
    scores = network.forward(x)["z2"]  # (n, k)
    return cross_entropy(scores, y), accuracy(scores.argmax(axis=1), y)


def best_epoch(history):
    """Return the record with the best validation accuracy, then the lowest loss."""
    return max(history, key=lambda r: (r["val_accuracy"], -r["val_loss"]))


def require_finite(loss, epoch):
    """Raise an error if the loss is nan or inf."""
    if not math.isfinite(loss):
        raise FloatingPointError(
            f"Training stopped: the loss became {loss} in epoch {epoch}. "
            "Try a lower learning rate."
        )


def train_one_epoch(network, x, y, batch_size, learning_rate, rng, epoch, augment):
    """Update the network once for each mini-batch of (n, d) images."""
    for x_batch, y_batch in minibatches(x, y, batch_size, rng):
        if augment:
            x_batch = distort(x_batch, rng)
        cache = network.forward(x_batch)
        require_finite(cross_entropy(cache["z2"], y_batch), epoch)
        network.update(network.backward(cache, y_batch), learning_rate)


def train(x_train, y_train, x_val, y_val, epochs=EPOCHS, batch_size=BATCH_SIZE,
          learning_rate=LEARNING_RATE, hidden_size=HIDDEN_SIZE, seed=SEED,
          augment=False, verbose=True):
    """Train a new network and return (network, history).

    The network has the weights from the best epoch. The history is a list with
    one dict of scores per epoch, which are also printed if ``verbose`` is set.
    With ``augment``, every epoch trains on newly distorted copies of the training
    images. The scores always use the original images.
    """
    network = NeuralNetwork(x_train.shape[1], hidden_size, seed=seed)
    rng = np.random.default_rng(seed)
    history = []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_one_epoch(network, x_train, y_train, batch_size, learning_rate, rng, epoch,
                        augment)

        train_loss, train_accuracy = score(network, x_train, y_train)
        val_loss, val_accuracy = score(network, x_val, y_val)
        require_finite(train_loss, epoch)
        require_finite(val_loss, epoch)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })
        if verbose:
            print_epoch(history[-1], epochs, time.perf_counter() - start)

        if best_epoch(history) is history[-1]:
            # update() changes the arrays in place, so keep copies.
            best_params = {name: p.copy() for name, p in network.params.items()}

    network.params = best_params
    return network, history


def print_epoch(record, epochs, seconds):
    """Print one epoch's scores and time on a single line."""
    print(f"Epoch {record['epoch']:>2}/{epochs}  "
          f"train loss {record['train_loss']:.4f}  acc {record['train_accuracy']:.2%}  |  "
          f"val loss {record['val_loss']:.4f}  acc {record['val_accuracy']:.2%}  |  "
          f"{seconds:.1f}s", flush=True)


def plot_learning_curves(history, path):
    """Save loss and accuracy per epoch, training against validation."""
    epochs = [r["epoch"] for r in history]
    chosen = best_epoch(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split, name, color in (
            ("train", "Training", "#257de0"),
            ("val", "Validation", "#f47230"),
        ):
            values = [r[f"{split}_{metric}"] for r in history]
            ax.plot(epochs, values, color=color, linewidth=2, label=name)
        ax.axvline(chosen["epoch"], color="#666666", linestyle="--", linewidth=1.5,
                   zorder=1, label=f"Chosen epoch ({chosen['epoch']})")
        ax.set(xlabel="Epoch", ylabel=metric.capitalize(), title=metric.capitalize())
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(color="#e5e5e5", linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def round_values(record):
    """Round a dict's numbers to 5 decimals, to keep saved files readable."""
    return {name: round(value, 5) for name, value in record.items()}


def discard_stale_scores(network, model_path, metrics_path):
    """Remove the saved model's scores if ``network`` has different weights.

    Call this before replacing the model, so old scores never describe a new one.
    """
    if model_path.exists():
        saved = NeuralNetwork.load(model_path).params
        if all(np.array_equal(saved[name], p) for name, p in network.params.items()):
            return
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    kept = {name: entry for name, entry in metrics.items() if name not in MODEL_SCORES}
    metrics_path.write_text(json.dumps(kept, indent=2) + "\n")
    print("This model is new, so any scores for the old one were removed. Run "
          "python -m src.evaluate and python -m src.analyze to score it, and "
          "python -m src.export_web to put it in the demo.")


def parse_args():
    """Read the training settings from the command line."""
    parser = argparse.ArgumentParser(
        description="Train the digit network.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="passes over the data")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="images per update")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE, help="step size")
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE, help="hidden units")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="seed for the weights and shuffling, not the data split")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                        help="distort the training images at random")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.learning_rate, args.hidden_size) <= 0:
        parser.error("epochs, batch size, learning rate and hidden size must be above 0")
    return args


def main():
    """Train on MNIST, then save the model, history, curves and scores."""
    settings = vars(parse_args())
    x_train, y_train, x_val, y_val = load_data()[:4]
    start = time.perf_counter()
    network, history = train(x_train, y_train, x_val, y_val, **settings)

    chosen = best_epoch(history)
    print(f"Trained in {time.perf_counter() - start:.1f}s. Chose epoch {chosen['epoch']}, "
          f"with {chosen['val_accuracy']:.2%} validation accuracy.")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    metrics_path = RESULTS_DIR / "metrics.json"
    discard_stale_scores(network, MODEL_PATH, metrics_path)
    network.save(MODEL_PATH, settings)
    history_path = RESULTS_DIR / "training_history.json"
    history_path.write_text(json.dumps([round_values(r) for r in history], indent=2) + "\n")
    curves_path = RESULTS_DIR / "learning_curves.png"
    plot_learning_curves(history, curves_path)
    scores = {name: value for name, value in chosen.items() if name != "epoch"}
    save_metrics("training", {
        **settings, "chosen_epoch": chosen["epoch"], **round_values(scores),
    }, metrics_path)
    for path in (MODEL_PATH, history_path, curves_path, metrics_path):
        print(f"Saved {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
