"""Tests for src/data.py, using small made-up arrays instead of MNIST."""

import numpy as np
import pytest

from src import data


def make_images(n, seed=0):
    """Return n random uint8 images, shape (n, 28, 28), and labels, shape (n,)."""
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(n, 28, 28), dtype=np.uint8)
    labels = rng.integers(0, 10, size=n, dtype=np.uint8)
    return images, labels


@pytest.fixture
def fake_mnist(tmp_path):
    """Write a small file with the same keys as mnist.npz and return its path."""
    x_train, y_train = make_images(30)
    x_test, y_test = make_images(5, seed=1)
    path = tmp_path / "mnist.npz"
    np.savez(path, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    return path


def test_preprocess_flattens_each_image_in_order():
    images, _ = make_images(3)
    result = data.preprocess(images)
    assert result.shape == (3, 784)
    # Pixel (row 2, column 5) lands at position 2 * 28 + 5.
    np.testing.assert_allclose(result[1, 2 * 28 + 5], images[1, 2, 5] / 255, rtol=1e-6)


def test_preprocess_scales_pixels_to_unit_range():
    images = np.zeros((1, 28, 28), dtype=np.uint8)
    images[0, 0, :3] = [0, 51, 255]
    result = data.preprocess(images)
    np.testing.assert_allclose(result[0, :3], [0.0, 0.2, 1.0], rtol=1e-6)
    assert result.min() == 0.0
    assert result.max() == 1.0


def test_split_sizes():
    images, labels = make_images(60)
    x_train, y_train, x_val, y_val = data.split_train_val(images, labels, val_size=10)
    assert x_train.shape == (50, 28, 28)
    assert y_train.shape == (50,)
    assert x_val.shape == (10, 28, 28)
    assert y_val.shape == (10,)


def test_split_uses_every_example_once_and_keeps_labels_matched():
    ids = np.arange(60)
    x_train, y_train, x_val, y_val = data.split_train_val(ids, ids * 2, val_size=10)
    np.testing.assert_array_equal(np.sort(np.concatenate([x_train, x_val])), ids)
    np.testing.assert_array_equal(y_train, x_train * 2)
    np.testing.assert_array_equal(y_val, x_val * 2)


def test_split_is_repeatable_and_depends_on_seed():
    ids = np.arange(60)
    first = data.split_train_val(ids, ids, val_size=10, seed=1)
    again = data.split_train_val(ids, ids, val_size=10, seed=1)
    other = data.split_train_val(ids, ids, val_size=10, seed=2)
    np.testing.assert_array_equal(first[2], again[2])
    assert not np.array_equal(first[2], other[2])


def test_default_split_leaves_50000_for_training():
    ids = np.arange(60_000)
    x_train, _, x_val, _ = data.split_train_val(ids, ids)
    assert len(x_train) == 50_000
    assert len(x_val) == 10_000


def test_load_raw_returns_arrays_in_order_without_downloading(fake_mnist, monkeypatch):
    def fail(*args):
        raise AssertionError("a cached file should not be downloaded again")

    monkeypatch.setattr(data, "urlretrieve", fail)
    x_train, y_train, x_test, y_test = data.load_raw(fake_mnist)
    assert x_train.shape == (30, 28, 28)
    assert y_train.shape == (30,)
    assert x_test.shape == (5, 28, 28)
    assert y_test.shape == (5,)


def test_interrupted_download_is_not_cached(tmp_path, monkeypatch):
    def interrupted(url, path):
        path.write_bytes(b"incomplete")
        raise OSError("connection lost")

    monkeypatch.setattr(data, "urlretrieve", interrupted)
    path = tmp_path / "data" / "mnist.npz"
    with pytest.raises(OSError):
        data.download_mnist(path)
    assert not path.exists()
