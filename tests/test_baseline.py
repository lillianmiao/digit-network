"""Tests for src/baseline.py, using small made-up arrays instead of MNIST."""

import json

import numpy as np

from src import baseline


def test_compute_averages():
    images = np.array([[0.0, 0.0], [10.0, 0.0], [2.0, 4.0]])
    labels = np.array([0, 1, 0])
    averages = baseline.compute_averages(images, labels, num_classes=2)
    np.testing.assert_allclose(averages, [[1.0, 2.0], [10.0, 0.0]])


def test_squared_distances_match_direct_calculation():
    rng = np.random.default_rng(0)
    images = rng.random((6, 784))
    averages = rng.random((10, 784))
    # (6, 1, 784) - (1, 10, 784) gives every image-average pair.
    expected = ((images[:, None] - averages[None]) ** 2).sum(axis=2)
    result = baseline.squared_distances(images, averages)
    assert result.shape == (6, 10)
    np.testing.assert_allclose(result, expected)


def test_predict_picks_closest_average():
    averages = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    images = np.array([[1.0, 2.0], [0.0, 7.0], [9.0, 1.0]])
    np.testing.assert_array_equal(baseline.predict(images, averages), [0, 2, 1])


def test_accuracy():
    assert baseline.accuracy(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 0])) == 0.75


def test_save_metrics_keeps_other_entries(tmp_path):
    path = tmp_path / "metrics.json"
    baseline.save_metrics("first", {"test_accuracy": 0.5}, path)
    baseline.save_metrics("second", {"test_accuracy": 0.9}, path)
    baseline.save_metrics("first", {"test_accuracy": 0.6}, path)
    assert json.loads(path.read_text()) == {
        "first": {"test_accuracy": 0.6},
        "second": {"test_accuracy": 0.9},
    }
