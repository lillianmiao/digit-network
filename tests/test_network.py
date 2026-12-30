"""Tests for src/network.py, including a numerical check of backpropagation."""

import numpy as np
import pytest

from src.network import NeuralNetwork, cross_entropy, softmax

PARAM_NAMES = ["W1", "b1", "W2", "b2"]
TOLERANCE = 1e-6
STEP = 1e-5


@pytest.fixture
def tiny():
    """Return a 5 -> 4 -> 3 network with 6 made-up inputs and their labels."""
    x = np.random.default_rng(0).standard_normal((6, 5))
    labels = np.array([0, 1, 2, 0, 1, 2])
    return NeuralNetwork(5, 4, 3, seed=0), x, labels


def numerical_gradient(network, name, x, labels):
    """Estimate one parameter's gradient with central differences.

    Each entry is (loss(w + STEP) - loss(w - STEP)) / (2 * STEP).
    """
    param = network.params[name]
    grad = np.zeros_like(param)
    for index in np.ndindex(param.shape):
        original = param[index]
        param[index] = original + STEP
        loss_above = network.loss(x, labels)
        param[index] = original - STEP
        loss_below = network.loss(x, labels)
        param[index] = original
        grad[index] = (loss_above - loss_below) / (2 * STEP)
    return grad


def max_relative_error(a, b):
    """Return the largest |a - b| / (|a| + |b|) over all entries."""
    # The floor avoids dividing by zero when both gradients are exactly 0.
    return (np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-12)).max()


def test_output_shapes(tiny):
    network, x, _ = tiny
    assert network.predict_proba(x).shape == (6, 3)
    assert network.predict(x).shape == (6,)


def test_default_layer_sizes_and_types():
    params = NeuralNetwork().params
    shapes = {name: param.shape for name, param in params.items()}
    assert shapes == {"W1": (784, 128), "b1": (128,), "W2": (128, 10), "b2": (10,)}
    assert all(param.dtype == np.float64 for param in params.values())


def test_he_initialization():
    params = NeuralNetwork().params
    assert params["W1"].std() == pytest.approx(np.sqrt(2 / 784), rel=0.05)
    assert params["W2"].std() == pytest.approx(np.sqrt(2 / 128), rel=0.05)
    assert not params["b1"].any()
    assert not params["b2"].any()


def test_same_seed_gives_same_weights():
    first, again, other = (NeuralNetwork(5, 4, 3, seed=s).params for s in (1, 1, 2))
    for name in PARAM_NAMES:
        np.testing.assert_array_equal(first[name], again[name])
    assert not np.array_equal(first["W1"], other["W1"])


def test_softmax_matches_known_values():
    # exp(log(v)) = v, so these scores give probabilities 1/6, 2/6 and 3/6.
    np.testing.assert_allclose(softmax(np.log([[1.0, 2.0, 3.0]])), [[1/6, 2/6, 3/6]])


def test_softmax_is_stable_for_very_large_scores():
    scores = np.array([[1e4, -1e4, 0.0], [1e4, 1e4, 1e4], [-1e4, -1e4, -2e4]])
    probs = softmax(scores)
    assert np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    np.testing.assert_allclose(probs[1], 1 / 3)


def test_cross_entropy_matches_hand_calculation():
    # Row 1 has probabilities 1/4, 3/4 and label 1. Row 2 has 1/2, 1/2 and label 0.
    # loss = (-ln(3/4) - ln(1/2)) / 2 = (0.287682 + 0.693147) / 2 = 0.490415
    scores = np.log([[1.0, 3.0], [1.0, 1.0]])
    assert cross_entropy(scores, np.array([1, 0])) == pytest.approx(0.490415, abs=1e-6)


def test_cross_entropy_is_finite_when_confidently_wrong():
    # The correct class has probability exp(-10000), which rounds to 0.
    scores = np.array([[1e4, 0.0]])
    assert softmax(scores)[0, 1] == 0
    assert cross_entropy(scores, np.array([1])) == pytest.approx(1e4)


def test_predict_returns_most_likely_class(tiny):
    network, x, _ = tiny
    # With no weights, only the output biases matter, and class 1 has the largest.
    network.params["W2"][:] = 0
    network.params["b2"][:] = [0.0, 2.0, 1.0]
    np.testing.assert_array_equal(network.predict(x), np.ones(6))


def test_gradient_shapes_match_parameters(tiny):
    network, x, labels = tiny
    grads = network.backward(network.forward(x), labels)
    assert set(grads) == set(PARAM_NAMES)
    for name in PARAM_NAMES:
        assert grads[name].shape == network.params[name].shape


def test_gradient_check_inputs_are_suitable(tiny):
    network, x, _ = tiny
    z1 = network.forward(x)["z1"]
    # Far enough from ReLU's kink at 0 that a change of STEP cannot cross it.
    assert np.abs(z1).min() > 100 * STEP * max(1, np.abs(x).max())
    # Every hidden unit is on for some inputs and off for others.
    assert (z1 > 0).any(axis=0).all()
    assert (z1 < 0).any(axis=0).all()


@pytest.mark.parametrize("name", PARAM_NAMES)
def test_gradient_check(tiny, name):
    network, x, labels = tiny
    grad = network.backward(network.forward(x), labels)[name]
    numerical = numerical_gradient(network, name, x, labels)
    assert max_relative_error(grad, numerical) < TOLERANCE


@pytest.mark.parametrize("name", PARAM_NAMES)
def test_gradient_check_catches_one_slightly_wrong_entry(tiny, name):
    network, x, labels = tiny
    grad = network.backward(network.forward(x), labels)[name]
    numerical = numerical_gradient(network, name, x, labels)
    grad.flat[np.abs(grad).argmax()] *= 1.001
    assert max_relative_error(grad, numerical) > TOLERANCE


def test_gradient_check_catches_missing_relu_step(tiny):
    network, x, labels = tiny
    cache = network.forward(x)
    cache["z1"] = np.ones_like(cache["z1"])  # backward now treats every unit as on
    wrong_grad = network.backward(cache, labels)["W1"]
    numerical = numerical_gradient(network, "W1", x, labels)
    assert max_relative_error(wrong_grad, numerical) > TOLERANCE


def test_small_update_lowers_loss(tiny):
    network, x, labels = tiny
    loss_before = network.loss(x, labels)
    network.update(network.backward(network.forward(x), labels), learning_rate=0.01)
    assert network.loss(x, labels) < loss_before


def test_saved_network_loads_with_identical_predictions(tiny, tmp_path):
    network, x, _ = tiny
    path = tmp_path / "model.npz"
    network.save(path, {"learning_rate": 0.1, "epochs": 3})
    loaded = NeuralNetwork.load(path)
    np.testing.assert_array_equal(loaded.predict_proba(x), network.predict_proba(x))
    np.testing.assert_array_equal(loaded.predict(x), network.predict(x))
    with np.load(path) as arrays:
        assert arrays["learning_rate"] == 0.1
        assert arrays["epochs"] == 3
