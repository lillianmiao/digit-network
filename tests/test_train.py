"""Tests for src/train.py, using small made-up arrays instead of MNIST."""

import json

import numpy as np
import pytest

from src import train as training
from src.network import NeuralNetwork
from src.train import best_epoch, discard_stale_scores, minibatches, train


@pytest.fixture
def easy_data():
    """Return 90 training and 30 validation points in three separate clusters."""
    rng = np.random.default_rng(0)
    centers = 3 * np.eye(3, 5)  # (3, 5)
    labels = np.arange(120) % 3
    x = centers[labels] + 0.3 * rng.standard_normal((120, 5))
    return x[:90], labels[:90], x[90:], labels[90:]


@pytest.mark.parametrize("batch_size, sizes", [(5, [5, 5]), (4, [4, 4, 2]), (20, [10])])
def test_minibatches_use_every_example_once(batch_size, sizes):
    ids = np.arange(10)
    batches = [x for x, _ in minibatches(ids, ids, batch_size, np.random.default_rng(0))]
    assert [len(batch) for batch in batches] == sizes
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), ids)


def test_minibatches_keep_labels_matched():
    ids = np.arange(50)
    images = np.stack([ids, -ids], axis=1)  # (50, 2)
    for x, y in minibatches(images, ids * 2, 8, np.random.default_rng(0)):
        np.testing.assert_array_equal(x[:, 0] * 2, y)
        np.testing.assert_array_equal(x[:, 1] * -2, y)


def test_minibatches_reshuffle_every_epoch():
    ids = np.arange(50)
    rng = np.random.default_rng(0)
    first, second = (next(minibatches(ids, ids, 50, rng))[0] for _ in range(2))
    assert not np.array_equal(first, ids)
    assert not np.array_equal(first, second)


def test_training_lowers_loss(easy_data):
    _, history = train(*easy_data, epochs=10, batch_size=16, hidden_size=8)
    assert len(history) == 10
    assert history[-1]["train_loss"] < history[0]["train_loss"] / 2
    assert history[-1]["val_accuracy"] == 1.0


def test_best_epoch_breaks_ties_by_lower_loss():
    history = [
        {"epoch": 1, "val_accuracy": 0.8, "val_loss": 0.1},
        {"epoch": 2, "val_accuracy": 0.9, "val_loss": 0.5},
        {"epoch": 3, "val_accuracy": 0.9, "val_loss": 0.4},
        {"epoch": 4, "val_accuracy": 0.9, "val_loss": 0.6},
    ]
    assert best_epoch(history)["epoch"] == 3


def test_best_weights_are_kept_when_later_epochs_are_worse(easy_data, monkeypatch):
    x_val = easy_data[2]
    val_scores = [(0.5, 0.7), (0.4, 0.9), (0.6, 0.8), (0.9, 0.3)]  # epoch 2 is best
    weights_after_epoch = []

    def fake_score(network, x, y):
        if x is not x_val:
            return 1.0, 0.5
        weights_after_epoch.append({k: p.copy() for k, p in network.params.items()})
        return val_scores[len(weights_after_epoch) - 1]

    monkeypatch.setattr(training, "score", fake_score)
    network, _ = train(*easy_data, epochs=4, batch_size=16, hidden_size=8)
    for name, param in network.params.items():
        np.testing.assert_array_equal(param, weights_after_epoch[1][name])
    assert not np.array_equal(network.params["W1"], weights_after_epoch[3]["W1"])


def test_same_seed_gives_identical_results(easy_data):
    def run(seed):
        return train(*easy_data, epochs=3, hidden_size=8, seed=seed)

    (first, first_history), (again, again_history), (other, _) = run(1), run(1), run(2)
    assert first_history == again_history
    for name in first.params:
        np.testing.assert_array_equal(first.params[name], again.params[name])
    assert not np.array_equal(first.params["W1"], other.params["W1"])


def test_only_training_batches_are_distorted(monkeypatch):
    rng = np.random.default_rng(0)
    x, labels = rng.random((40, 784)), np.arange(40) % 10
    distorted = []

    def fake_distort(images, rng):
        distorted.append(images)
        return images

    monkeypatch.setattr(training, "distort", fake_distort)
    train(x[:30], labels[:30], x[30:], labels[30:], epochs=2, batch_size=8, hidden_size=4,
          augment=True)
    seen = np.concatenate(distorted)  # every training image, once per epoch
    np.testing.assert_array_equal(np.sort(seen[:, 0]), np.sort(np.tile(x[:30, 0], 2)))


def test_same_seed_gives_identical_results_with_augmentation():
    x, labels = np.random.default_rng(0).random((40, 784)), np.arange(40) % 10
    first, again = (
        train(x, labels, x, labels, epochs=2, hidden_size=4, augment=True)[1] for _ in range(2))
    assert first == again


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_nan_loss_stops_training(easy_data):
    with pytest.raises(FloatingPointError, match="loss became nan in epoch 1"):
        train(*easy_data, epochs=3, batch_size=16, hidden_size=8, learning_rate=1e200)


@pytest.fixture
def saved_model(tmp_path):
    """Save a small model and its metrics, and return (network, model, metrics)."""
    network = NeuralNetwork(5, 4, 3, seed=0)
    model_path, metrics_path = tmp_path / "model.npz", tmp_path / "metrics.json"
    network.save(model_path, {})
    metrics_path.write_text(json.dumps({"baseline": 1, "network": 2, "analysis": 3}))
    return network, model_path, metrics_path


def test_scores_are_kept_when_the_model_is_unchanged(saved_model, capsys):
    network, model_path, metrics_path = saved_model
    discard_stale_scores(network, model_path, metrics_path)
    assert json.loads(metrics_path.read_text()) == {"baseline": 1, "network": 2, "analysis": 3}
    assert capsys.readouterr().out == ""


def test_scores_are_removed_when_the_model_changes(saved_model, capsys):
    network, model_path, metrics_path = saved_model
    network.params["b2"][0] += 1e-9
    discard_stale_scores(network, model_path, metrics_path)
    assert json.loads(metrics_path.read_text()) == {"baseline": 1}
    assert "src.evaluate" in capsys.readouterr().out
