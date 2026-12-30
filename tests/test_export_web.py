"""Tests for src/export_web.py, using a tiny network instead of the real model."""

import base64
import json

import numpy as np

from src import export_web
from src.network import NeuralNetwork


def test_weights_can_be_rebuilt_from_the_exported_files(tmp_path):
    network = NeuralNetwork(5, 4, 3, seed=0)
    export_web.export_weights(network, tmp_path)
    values = np.frombuffer((tmp_path / "weights.bin").read_bytes(), dtype="<f4")
    start = 0
    for entry in json.loads((tmp_path / "weights.json").read_text())["arrays"]:
        size = int(np.prod(entry["shape"]))
        array = values[start:start + size].reshape(entry["shape"])
        np.testing.assert_allclose(array, network.params[entry["name"]], rtol=1e-6)
        start += size
    assert start == len(values)


def test_samples_hold_the_images_and_their_probabilities(tmp_path):
    images = np.random.default_rng(0).integers(0, 256, (3, 28, 28), dtype=np.uint8)
    network = NeuralNetwork(hidden_size=4)
    path = tmp_path / "samples.json"
    export_web.export_samples(network, images, path)
    samples = json.loads(path.read_text())
    assert samples["count"] == 3
    assert base64.b64decode(samples["images"]) == images.tobytes()
    expected = network.predict_proba(images.reshape(3, 784) / 255)
    np.testing.assert_allclose(samples["probabilities"], expected, atol=1e-6)


def test_validation_file_is_images_then_labels(tmp_path):
    images = np.arange(2 * 28 * 28).reshape(2, 28, 28).astype(np.uint8)
    path = tmp_path / "validation.bin"
    export_web.export_validation(images, np.array([7, 3], dtype=np.uint8), path)
    data = path.read_bytes()
    assert data[:-2] == images.tobytes()
    assert list(data[-2:]) == [7, 3]
