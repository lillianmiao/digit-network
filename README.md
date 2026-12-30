# digit-network

A neural network that recognizes handwritten digits (MNIST), built from scratch
with NumPy. No PyTorch, TensorFlow or scikit-learn.

It scores **97.76%** on the 10,000 test images, against 82.03% for a simple baseline.

**Status:** in progress. The network, analysis and browser demo are done.
Publishing the demo online comes next.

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
python -m src.analyze        # find where the model fails, save the plots
python -m src.experiments    # compare 9 settings with 3 seeds each (about 2 minutes)
python -m src.export_web     # export the model for the browser demo
python -m pytest             # run the tests (no download needed)
```

Plots and metrics are saved to `results/`, and the trained model to `models/`.
The model is included, so you can run `src.evaluate` and `src.analyze` without
training first.

Training takes a few seconds on a laptop. Run `python -m src.train --help` to see
the options for epochs, batch size, learning rate, hidden size and seed. Each run
replaces the saved model. If the new one is different, its old scores are removed
from `results/metrics.json` until you run `src.evaluate` and `src.analyze` again. Run `src.export_web` to
update the demo too.

If the download fails with `CERTIFICATE_VERIFY_FAILED` on macOS, your Python was
installed without root certificates. Point it at the ones macOS provides, then
try again:

```bash
export SSL_CERT_FILE=/etc/ssl/cert.pem
```

## Browser demo

Draw a digit and see the prediction and all 10 probabilities as you draw. The page
is plain HTML, CSS and JavaScript in [docs/](docs), and the network runs entirely in
the browser. To try it locally:

```bash
python -m http.server 8000 --directory docs
```

Then open <http://localhost:8000>. Opening `index.html` directly will not work,
because browsers block a local file from loading the weights.

Because position matters so much, each drawing is prepared the way MNIST was: scaled
to fit a 20x20 box, then centered by its center of mass. In a test that enlarged all
10,000 validation images and moved them off-center, the demo read 97.20% correctly,
against 97.55% for the original images.

The JavaScript tests need [Node](https://nodejs.org) 22.7 or newer, but no packages:

```bash
node --test tests/*.test.mjs
```

They check that JavaScript and Python give the same probabilities. The enlarged-image
test needs `python -m src.export_web` to have been run, and is skipped otherwise.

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

## Where it fails

The model gets 224 of the 10,000 test images wrong. The most common mix-ups are 9
read as 4 (12 times), 2 read as 8 (11), 5 read as 3 (11) and 4 read as 9 (9). It
finds 99.18% of the 0s, but only 96.63% of the 9s and 96.64% of the 5s.

![Confusion matrix for the test set](results/confusion_matrix.png)

Its confidence is a useful signal. It averages 98.41% when right and 70.57% when
wrong. On the 93.91% of images where it is at least 90% confident, it is right
99.44% of the time. Some mistakes are still very confident, though, and a few of
those digits would be hard for a person too:

![The 25 most confident mistakes](results/misclassified.png)

## Were the settings good?

Each setting was trained with three seeds and scored on the validation set. The
table shows the mean, with the lowest and highest seed in brackets.

| Hidden units | Parameters | Validation accuracy |
| --- | --- | --- |
| 16 | 12,730 | 94.72% (94.64-94.87%) |
| 32 | 25,450 | 96.32% (96.15-96.62%) |
| 64 | 50,890 | 97.01% (96.95-97.10%) |
| 128 (default) | 101,770 | 97.44% (97.29-97.55%) |
| 256 | 203,530 | 97.62% (97.57-97.70%) |

| Learning rate | Validation accuracy |
| --- | --- |
| 0.01 | 94.39% (94.15-94.56%) |
| 0.03 | 96.46% (96.35-96.55%) |
| 0.1 (default) | 97.44% (97.29-97.55%) |
| 0.3 | 97.71% (97.67-97.77%) |
| 1.0 | 96.89% (96.60-97.16%) |

![Accuracy for each hidden size and learning rate](results/experiments.png)

- **Hidden size:** more units help up to 128. Doubling to 256 gains 0.18 points,
  which is less than the spread between seeds, so it is not a clear improvement.
- **Learning rate:** 0.01 and 0.03 are too slow for 20 epochs. 0.3 scores 0.27
  points above the default, barely more than the spread between seeds, so it may be
  slightly better. The final model keeps the default settings.

## Position matters

The network has no notion of position: each weight belongs to one fixed pixel. Moving
validation digits off-center by a few pixels makes accuracy collapse:

![Accuracy against shift distance](results/shift_robustness.png)

## Data

The 60,000 non-test images are shuffled with a fixed seed and split into 50,000
for training and 10,000 for validation. The 10,000 test images are used only for
final scores. The baseline has nothing to tune, so it uses all 60,000.

## License

[MIT](LICENSE)
