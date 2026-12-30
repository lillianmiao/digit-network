# digit-network

A neural network that recognizes handwritten digits (MNIST), built from scratch
with NumPy. No PyTorch, TensorFlow or scikit-learn.

It scores **97.76%** on the 10,000 test images, against 82.03% for a simple baseline.

**Status:** in progress. The network is trained and tested. Error analysis and a
browser demo come next.

![Sample digits from MNIST](results/samples.png)

## Setup

Requires Python 3.10 or newer. On macOS or Linux:

```bash
git clone https://github.com/lillianmiao/digit-network.git
cd digit-network
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

## Run

Run these from the project folder:

```bash
python -m src.data           # download MNIST (11 MB, first time only), save sample digits
python -m src.baseline       # score the baseline, save its plot and accuracy
python -m src.sanity_check   # check that the untrained network behaves and can learn
python -m src.train          # train the network, save the model and learning curves
python -m src.evaluate       # score the saved model on the test set
python -m pytest             # run the tests (no download needed)
```

Plots and metrics are saved to `results/`, and the trained model to `models/`.
The model is included, so you can run `src.evaluate` without training first.

Training takes a few seconds on a laptop. Run `python -m src.train --help` to see
the options for epochs, batch size, learning rate, hidden size and seed. Each run
replaces the saved model, so run `src.evaluate` again afterwards.

If the download fails with `CERTIFICATE_VERIFY_FAILED` on macOS, your Python was
installed without root certificates. Point it at the ones macOS provides, then
try again:

```bash
export SSL_CERT_FILE=/etc/ssl/cert.pem
```

## Baseline

The baseline averages all the training images of each digit, then labels a new
image with the digit whose average is closest (smallest squared distance). It
gives the network a score to beat: 82.03% on the test set.

![Average image of each digit](results/average_digits.png)

## Network

784 inputs -> 128 hidden units (ReLU) -> 10 outputs (softmax), written by hand in
[src/network.py](src/network.py) with He initialization and cross-entropy loss.

The tests compare every backpropagation gradient on a tiny network with a
numerical estimate, and require a relative error below 1e-6. They also confirm
that the check catches gradients that are deliberately wrong.

Before full training, two quick checks on real digits:

| Check | Result |
| --- | --- |
| Untrained, 10,000 validation images | 9.08% accuracy, loss 2.41 (guessing is about 10% and 2.30) |
| Trained on only 100 images, 300 updates | 100% accuracy on those images |

## Training and results

Mini-batch gradient descent for 20 epochs, with batch size 64 and learning rate
0.1. The final model uses the weights from epoch 18, which had the best validation
accuracy.

| Model | Training | Validation | Test |
| --- | --- | --- | --- |
| Nearest average | - | - | 82.03% |
| Neural network | 99.51% | 97.55% | **97.76%** |

![Loss and accuracy per epoch](results/learning_curves.png)

The gap between the curves shows mild overfitting: the network keeps improving on
images it has seen, while validation scores level off after about epoch 13.

## Data

The 60,000 non-test images are shuffled with a fixed seed and split into 50,000
for training and 10,000 for validation. The 10,000 test images are used only for
final scores. The baseline has nothing to tune, so it uses all 60,000.

## License

[MIT](LICENSE)
