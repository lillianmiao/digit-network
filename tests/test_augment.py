"""Tests for src/augment.py, using small made-up images instead of MNIST."""

import numpy as np
import pytest

from src import augment


@pytest.fixture
def bars():
    """Return 40 centered images, alternately upright bars (0) and flat bars (1)."""
    images = np.zeros((40, 28, 28), dtype=np.float32)
    images[::2, 5:24, 13:16] = 1  # rows 5 to 23 and columns 13 to 15 average 14
    images[1::2, 13:16, 5:24] = 1
    return images.reshape(40, 784), np.arange(40) % 2


def center_of_mass(images):
    """Return the (row, column) center of each image, shape (n, 2)."""
    grid = images.reshape(-1, 28, 28)
    mass, positions = grid.sum(axis=(1, 2)), np.arange(28)
    return np.stack([grid.sum(axis=2) @ positions, grid.sum(axis=1) @ positions], axis=1) / mass[:, None]


def test_distorted_images_stay_matched_to_their_labels(bars):
    images, labels = bars
    grid = augment.distort(images, np.random.default_rng(0)).reshape(-1, 28, 28)
    height, width = (grid.sum(axis=2) > 0.5).sum(axis=1), (grid.sum(axis=1) > 0.5).sum(axis=1)
    np.testing.assert_array_equal((width > height).astype(int), labels)


def test_pixels_stay_between_0_and_1():
    images = np.random.default_rng(0).random((50, 784), dtype=np.float32)
    result = augment.distort(images, np.random.default_rng(1))
    assert result.shape == images.shape
    assert result.dtype == np.float32
    assert result.min() >= 0
    assert result.max() <= 1


def test_no_distortion_leaves_centered_images_unchanged(bars, monkeypatch):
    for limit in ("MAX_ROTATION", "MAX_SCALE", "MAX_SLANT"):
        monkeypatch.setattr(augment, limit, 0)
    images, _ = bars
    np.testing.assert_array_equal(augment.distort(images, np.random.default_rng(0)), images)


def test_same_seed_gives_same_result_and_each_call_is_new(bars):
    images, _ = bars
    rng = np.random.default_rng(1)
    first, second = augment.distort(images, rng), augment.distort(images, rng)
    np.testing.assert_array_equal(first, augment.distort(images, np.random.default_rng(1)))
    assert not np.array_equal(first, second)
    assert not np.array_equal(first[0], first[2])  # each image is distorted differently


def test_distorted_images_are_centered(bars):
    centers = center_of_mass(augment.distort(bars[0], np.random.default_rng(0)))
    assert np.abs(centers - 14).max() <= 0.501


def test_centering_moves_whole_pixels_and_keeps_all_ink():
    images = np.zeros((3, 28, 28))
    images[0, 2:5, 20:23] = 1  # centered on row 3, column 21
    images[1, 10, :25] = 0.1  # a long line whose ink is nearly all at one end
    images[1, 10, 0] = 1000
    result = augment.center_by_mass(images)
    expected = np.zeros((28, 28))
    expected[13:16, 13:16] = 1
    np.testing.assert_array_equal(result[0], expected)
    assert result[1].sum() == pytest.approx(images[1].sum())
    assert not result[2].any()  # a blank image stays blank


@pytest.mark.parametrize("matrix, position", [
    ([[2, 0], [0, 1]], (10, 20)),  # twice as wide: 3 columns right becomes 6
    ([[1, 0.5], [0, 1]], (10, 15)),  # slant 0.5: 4 rows up moves 2 columns left
    ([[0, -1], [1, 0]], (17, 18)),  # quarter turn clockwise
])
def test_warp_moves_pixels_the_right_way(matrix, position):
    images = np.zeros((1, 28, 28))
    images[0, 10, 17] = 1
    result = augment.warp(images, np.array([matrix], dtype=float))
    assert result[(0, *position)] == 1
