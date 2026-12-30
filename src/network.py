"""A two-layer neural network with backpropagation implemented from scratch.

    x -> linear -> ReLU -> linear -> softmax -> probabilities

Shapes in the comments use n for the batch size, d for the number of inputs,
h for the number of hidden units and k for the number of classes.
"""

import numpy as np

from src.data import IMAGE_SIZE, NUM_CLASSES, SEED


def relu(z):
    """Replace negative values with zero."""
    return np.maximum(z, 0)


def softmax(scores):
    """Turn (n, k) scores into probabilities, so that each row sums to 1.

    Subtracting each row's max does not change the result, but it keeps the
    largest exponent at 0, so exp never overflows.
    """
    shifted = scores - scores.max(axis=1, keepdims=True)  # (n, k), all <= 0
    exps = np.exp(shifted)  # (n, k)
    return exps / exps.sum(axis=1, keepdims=True)  # (n, k)


def cross_entropy(scores, labels):
    """Return the mean of -log(probability of the correct class).

    Takes the (n, k) scores before softmax and (n,) integer labels. Working out
    log(softmax) directly from the scores, instead of taking the log of a
    probability that may have rounded to 0, keeps the loss exact and finite.
    """
    shifted = scores - scores.max(axis=1, keepdims=True)  # (n, k)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))  # (n, k)
    correct = log_probs[np.arange(len(labels)), labels]  # (n,)
    return float(-correct.mean())


class NeuralNetwork:
    """A network with one ReLU hidden layer and a softmax output.

    The parameters are in ``params``: W1 (d, h), b1 (h,), W2 (h, k), b2 (k,).
    """

    def __init__(self, input_size=IMAGE_SIZE ** 2, hidden_size=128,
                 output_size=NUM_CLASSES, seed=SEED):
        """Draw He-initialized weights from ``seed`` and set the biases to zero."""
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": he_init(rng, input_size, hidden_size),
            "b1": np.zeros(hidden_size),
            "W2": he_init(rng, hidden_size, output_size),
            "b2": np.zeros(output_size),
        }

    def forward(self, x):
        """Run (n, d) inputs through the network.

        Returns every intermediate value, because backpropagation needs them.
        """
        p = self.params
        z1 = x @ p["W1"] + p["b1"]  # (n, d) @ (d, h) + (h,) -> (n, h)
        a1 = relu(z1)  # (n, h)
        z2 = a1 @ p["W2"] + p["b2"]  # (n, h) @ (h, k) + (k,) -> (n, k)
        probs = softmax(z2)  # (n, k)
        return {"x": x, "z1": z1, "a1": a1, "z2": z2, "probs": probs}

    def loss(self, x, labels):
        """Return the mean cross-entropy loss on (n, d) inputs and (n,) labels."""
        return cross_entropy(self.forward(x)["z2"], labels)

    def backward(self, cache, labels):
        """Return the gradient of the loss for each parameter.

        ``cache`` is the result of ``forward``. Each step applies the chain rule,
        starting at the loss and working back. Writing dV for dLoss/dV:

        1. Softmax and cross-entropy together:  dz2 = (probs - one_hot) / n
        2. z2 = a1 @ W2 + b2, so:               dW2 = a1.T @ dz2
                                                db2 = dz2 summed over the batch
                                                da1 = dz2 @ W2.T
        3. a1 = relu(z1) has slope 1 or 0:      dz1 = da1 where z1 > 0, else 0
        4. z1 = x @ W1 + b1, as in step 2:      dW1 = x.T @ dz1
                                                db1 = dz1 summed over the batch

        Step 1 is simple because the derivatives cancel. For one example with
        correct class c, loss = -z2[c] + log(sum(exp(z2))). Its derivative for
        z2[j] is probs[j], minus 1 if j is c. Dividing by n averages the batch.
        """
        n = len(labels)

        dz2 = cache["probs"].copy()  # (n, k)
        dz2[np.arange(n), labels] -= 1  # subtract the one-hot labels
        dz2 /= n

        dW2 = cache["a1"].T @ dz2  # (h, n) @ (n, k) -> (h, k)
        db2 = dz2.sum(axis=0)  # (k,)

        da1 = dz2 @ self.params["W2"].T  # (n, k) @ (k, h) -> (n, h)
        dz1 = da1 * (cache["z1"] > 0)  # (n, h)

        dW1 = cache["x"].T @ dz1  # (d, n) @ (n, h) -> (d, h)
        db1 = dz1.sum(axis=0)  # (h,)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def update(self, grads, learning_rate):
        """Apply one gradient descent step to every parameter, in place."""
        for name, grad in grads.items():
            self.params[name] -= learning_rate * grad

    def predict_proba(self, x):
        """Return the (n, k) class probabilities for (n, d) inputs."""
        return self.forward(x)["probs"]

    def predict(self, x):
        """Return the most likely class for each of the (n, d) inputs, shape (n,)."""
        return self.predict_proba(x).argmax(axis=1)

    def save(self, path, settings):
        """Save the parameters and a dict of training settings to an .npz file."""
        np.savez(path, **self.params, **settings)

    @classmethod
    def load(cls, path):
        """Return a network with the parameters stored by ``save``."""
        network = cls()
        with np.load(path) as arrays:
            network.params = {name: arrays[name] for name in network.params}
        return network


def he_init(rng, inputs, outputs):
    """Draw (inputs, outputs) weights from a normal with variance 2 / inputs.

    This keeps the signal at a similar scale from layer to layer with ReLU.
    """
    return rng.standard_normal((inputs, outputs)) * np.sqrt(2 / inputs)
