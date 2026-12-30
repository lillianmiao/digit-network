"""Export the saved model for the browser demo, plus data to test it with.

Run ``python -m src.export_web`` after training a new model.
"""

import base64
import json

from src.data import PROJECT_DIR, load_raw, preprocess, split_train_val
from src.network import NeuralNetwork
from src.train import MODEL_PATH

DOCS_DIR = PROJECT_DIR / "docs"
SAMPLES_PATH = PROJECT_DIR / "tests" / "validation_samples.json"
VALIDATION_PATH = PROJECT_DIR / "data" / "validation.bin"
SAMPLE_COUNT = 200


def export_weights(network, folder):
    """Write weights.bin, and weights.json to say which arrays it holds.

    The binary file is every parameter in order, row by row, as little-endian
    float32 values with nothing in between.
    """
    data = b"".join(p.astype("<f4").tobytes() for p in network.params.values())
    layout = {
        "format": "little-endian float32, row by row",
        "arrays": [{"name": name, "shape": p.shape} for name, p in network.params.items()],
    }
    (folder / "weights.bin").write_bytes(data)
    (folder / "weights.json").write_text(json.dumps(layout, indent=2) + "\n")


def export_samples(network, images, path):
    """Write (n, 28, 28) uint8 images and Python's probabilities for them."""
    probs = network.predict_proba(preprocess(images))  # (n, 10)
    path.write_text(json.dumps({
        "count": len(images),
        "images": base64.b64encode(images.tobytes()).decode("ascii"),
        "probabilities": probs.round(8).tolist(),
    }) + "\n")


def export_validation(images, labels, path):
    """Write all (n, 28, 28) uint8 images, followed by their n uint8 labels."""
    path.write_bytes(images.tobytes() + labels.tobytes())


def main():
    """Export the weights to docs/ and the validation data for the tests."""
    network = NeuralNetwork.load(MODEL_PATH)
    x_rest, y_rest = load_raw()[:2]
    x_val, y_val = split_train_val(x_rest, y_rest)[2:]

    DOCS_DIR.mkdir(exist_ok=True)
    export_weights(network, DOCS_DIR)
    export_samples(network, x_val[:SAMPLE_COUNT], SAMPLES_PATH)
    export_validation(x_val, y_val, VALIDATION_PATH)
    for path in (DOCS_DIR / "weights.bin", DOCS_DIR / "weights.json",
                 SAMPLES_PATH, VALIDATION_PATH):
        print(f"Saved {path.relative_to(PROJECT_DIR)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
