"""Tests for src/analyze.py, using small made-up arrays instead of MNIST."""

import numpy as np
import pytest

from src import analyze


@pytest.fixture
def matrix():
    """Return a 3 x 3 confusion matrix worked out by hand. Class 2 is never predicted."""
    labels = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.uint8)
    predictions = np.array([0, 0, 1, 1, 1, 0, 1, 1])
    return analyze.confusion_matrix(labels, predictions, num_classes=3)


def test_confusion_matrix(matrix):
    np.testing.assert_array_equal(matrix, [[2, 1, 0], [0, 2, 0], [1, 2, 0]])


def test_precision_and_recall(matrix):
    precision, recall = analyze.precision_recall(matrix)
    np.testing.assert_allclose(precision, [2 / 3, 2 / 5, 0])
    np.testing.assert_allclose(recall, [2 / 3, 1, 0])


def test_most_common_mixups_ignore_correct_predictions(matrix):
    assert analyze.most_common_mixups(matrix, count=2) == [(2, 1, 2), (0, 1, 1)]


def test_most_confident_mistakes_are_chosen_in_order():
    probs = np.array([
        [0.99, 0.01],  # right, so never chosen
        [0.60, 0.40],  # wrong
        [0.05, 0.95],  # wrong, most confident
        [0.80, 0.20],  # wrong
    ])
    labels = np.array([0, 1, 0, 1])
    np.testing.assert_array_equal(analyze.most_confident_mistakes(probs, labels, 2), [2, 3])
    np.testing.assert_array_equal(analyze.most_confident_mistakes(probs, labels), [2, 3, 1])


def test_confidence_summary():
    probs = np.array([[0.9, 0.1], [0.3, 0.7], [0.96, 0.04], [0.4, 0.6]])
    summary = analyze.confidence_summary(probs, np.array([0, 1, 1, 0]), threshold=0.9)
    assert summary == pytest.approx({
        "mean_when_right": 0.8, "mean_when_wrong": 0.78, "threshold": 0.9,
        "accuracy_above_threshold": 0.5, "share_above_threshold": 0.5,
    })


@pytest.mark.parametrize("down, right, position", [
    (0, 0, (10, 20)), (-3, 0, (7, 20)), (3, 0, (13, 20)), (0, -3, (10, 17)), (0, 3, (10, 23)),
])
def test_shift_moves_pixels_the_right_way(down, right, position):
    images = np.zeros((2, 28, 28))
    images[1, 10, 20] = 1
    expected = np.zeros((2, 28, 28))
    expected[(1, *position)] = 1
    result = analyze.shift_images(images.reshape(2, 784), down, right)
    np.testing.assert_array_equal(result, expected.reshape(2, 784))


@pytest.mark.parametrize("down, right, empty", [
    (-2, 0, np.s_[:, -2:, :]), (2, 0, np.s_[:, :2, :]),
    (0, -2, np.s_[:, :, -2:]), (0, 2, np.s_[:, :, :2]),
])
def test_shift_fills_with_zeros_and_never_wraps(down, right, empty):
    result = analyze.shift_images(np.ones((3, 784)), down, right).reshape(3, 28, 28)
    assert (result[empty] == 0).all()
    assert result.sum() == 3 * 28 * 26  # everything else is still 1
