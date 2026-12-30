"""Score the saved model on the MNIST test set.

Run ``python -m src.evaluate`` after training. The test score is only for
reporting, so it should never be used to choose settings.
"""

from src.baseline import save_metrics
from src.data import PROJECT_DIR, RESULTS_DIR, load_raw, preprocess
from src.network import NeuralNetwork
from src.train import MODEL_PATH, round_values, score


def main():
    """Load the model, score it on the 10,000 test images and save the result."""
    network = NeuralNetwork.load(MODEL_PATH)
    _, _, x_test, y_test = load_raw()
    loss, accuracy = score(network, preprocess(x_test), y_test)
    print(f"Network test accuracy: {accuracy:.2%} (loss {loss:.4f})")

    path = RESULTS_DIR / "metrics.json"
    save_metrics("network", round_values({"test_accuracy": accuracy, "test_loss": loss}), path)
    print(f"Saved {path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
