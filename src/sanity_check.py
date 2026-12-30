"""Quick checks on real digits before writing the full training loop.

Run ``python -m src.sanity_check``. It uses training and validation images only.
"""

from src.baseline import accuracy, save_metrics
from src.data import PROJECT_DIR, RESULTS_DIR, load_data
from src.network import NeuralNetwork

OVERFIT_IMAGES = 100
OVERFIT_UPDATES = 300
LEARNING_RATE = 0.1


def check_untrained(x_val, y_val):
    """Score a new network, which should do no better than guessing."""
    network = NeuralNetwork()
    return {
        "untrained_val_accuracy": accuracy(network.predict(x_val), y_val),
        "untrained_val_loss": network.loss(x_val, y_val),
    }


def check_overfit(x, y):
    """Train on one small fixed batch, which the network should memorize."""
    network = NeuralNetwork()
    for _ in range(OVERFIT_UPDATES):
        network.update(network.backward(network.forward(x), y), LEARNING_RATE)
    return {
        "overfit_images": len(x),
        "overfit_updates": OVERFIT_UPDATES,
        "overfit_accuracy": accuracy(network.predict(x), y),
        "overfit_loss": network.loss(x, y),
    }


def main():
    """Run both checks, print the results and add them to the metrics file."""
    x_train, y_train, x_val, y_val = load_data()[:4]
    # The training images are already shuffled, so the first ones are a random sample.
    metrics = {
        **check_untrained(x_val, y_val),
        **check_overfit(x_train[:OVERFIT_IMAGES], y_train[:OVERFIT_IMAGES]),
    }
    metrics = {name: round(value, 4) for name, value in metrics.items()}
    for name, value in metrics.items():
        print(f"{name:<24}{value}")

    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "metrics.json"
    save_metrics("sanity_check", metrics, path)
    print(f"Saved {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
