# digit-network

A neural network that recognizes handwritten digits, built from scratch in NumPy, with
a live demo that reads digits as you draw them.

### [Try the live demo](https://lillianmiao.github.io/digit-network/)

[![The demo page: a hand-drawn 5 on the left, and on the right the prediction 5 with a probability bar for each digit](results/demo.png)](https://lillianmiao.github.io/digit-network/)

## Key results

| Model | Test accuracy (10,000 images) |
| --- | --- |
| Baseline: closest average digit | 82.03% |
| **This network** | **98.14%** |

- **No machine learning libraries.** The network, its training and its gradients are
  implemented directly in NumPy, without PyTorch, TensorFlow or scikit-learn.
- **Verified backpropagation.** Tests compare every gradient on a tiny network with a
  numerical estimate, and require a relative error below 1e-6. They also confirm that
  the check catches gradients that are deliberately wrong.
- **Runs in the browser.** The demo runs the same network in plain JavaScript, and tests
  check that it gives the same probabilities as Python.

## How it works

```mermaid
flowchart LR
    A["28 x 28 image<br/>784 pixels"] -->|"W1, b1"| B["128 hidden units<br/>ReLU"]
    B -->|"W2, b2"| C["10 scores<br/>softmax"]
    C --> D["10 probabilities<br/>one per digit"]
```

The code is in [src/network.py](src/network.py). Below, $x$ is a batch of $n$ images, one
per row, and $y$ holds the correct digits.

**Forward pass.** Each layer multiplies its inputs by weights and adds a bias. ReLU
replaces negative values with zero, which lets the network learn more than straight
lines. Softmax turns the final scores into probabilities that add up to 1.

```math
z_1 = x W_1 + b_1 \qquad a_1 = \max(0, z_1) \qquad z_2 = a_1 W_2 + b_2 \qquad p = \mathrm{softmax}(z_2)
```

**Loss.** Cross-entropy measures how little probability the network gave the correct
digit. Confident wrong answers cost the most.

```math
L = -\frac{1}{n} \sum_{i=1}^{n} \log p_{i, y_i}
```

**Backpropagation.** The chain rule works backwards from the loss to find how much each
weight contributed to the error. Softmax and cross-entropy simplify together, so the
first step is just the probabilities minus the correct answers, written as $Y$ with a 1
for the correct digit and 0 elsewhere. The error then flows back through the weights,
and only through hidden units that were switched on.

```math
\frac{\partial L}{\partial z_2} = \frac{p - Y}{n} \qquad
\frac{\partial L}{\partial W_2} = a_1^T \frac{\partial L}{\partial z_2}
```

```math
\frac{\partial L}{\partial z_1} = \left( \frac{\partial L}{\partial z_2} W_2^T \right) \odot (z_1 > 0) \qquad
\frac{\partial L}{\partial W_1} = x^T \frac{\partial L}{\partial z_1}
```

**Training.** Each update moves every weight slightly against its gradient, using 64
images at a time and a learning rate of 0.1. The 60,000 MNIST training images are split
into 50,000 for training and 10,000 for validation. Every epoch, each training image is
rotated, stretched and slanted a little at random, so the network never sees exactly the
same digit twice. The final model is from epoch 19 of 20, which had the best validation
accuracy: 98.05%, against 98.62% on the undistorted training images.

![Line charts of loss and accuracy per epoch: training keeps improving while validation levels off, with epoch 19 marked as the chosen one](results/learning_curves.png)

## Findings

### Testing the demo by hand led to two fixes

The first model scored 97.76% on the test set. Drawing digits in the demo by hand then
showed a problem that score had hidden: 5s were often misread. Those digits were drawn
small, so scaling them up gave them thicker strokes than MNIST's, and they leaned left,
while MNIST's usually lean right.

That is why the random distortions were added to training, not because of the test score.
The new model was chosen because it did better on validation images (98.05%, up from
97.55%) and on a small set of hand-drawn digits. Its test accuracy, measured once
afterwards, is 98.14%.

The distortions do not change stroke thickness, so thick 5s were still misread. The demo
now redraws every drawing at one standard size and thickness, matched to MNIST, before the
network reads it. On two new sets of hand-drawn digits, that fixed every misread 5, though
it also made one 8 look like a 3. The sets were small and drawn by one person, so this is
encouraging rather than proven.

### It confuses digits that look alike

On the test set, the most common mix-ups are 4 read as 9 (18 times), 7 read as 2 (9), 5
read as 3 (8) and 9 read as 4 (8). It finds 99.30% of the 1s, but only 97.05% of the 4s.

![Confusion matrix for the test set: 4 read as 9 is by far the most common mistake, followed by 7 read as 2](results/confusion_matrix.png)

Its confidence is useful but not proof. On the 93.83% of test images where it is at
least 90% confident, it is right 99.70% of the time. These are its most confident
mistakes:

![Grid of the 25 test images the network got wrong with the most confidence, many of them oddly shaped digits](results/misclassified.png)

### The settings were reasonable

Each setting was trained with three seeds and scored on the validation set. These
experiments were run **without** the random distortions, before they were added, so the
scores compare with the first model's 97.55%.

![Charts of validation accuracy: it rises with hidden size and levels off after 128 units, and it peaks at a learning rate of 0.3](results/experiments.png)

- **Hidden size:** more units help up to 128. Doubling to 256 gains less than the spread
  between seeds, so it is not a clear improvement.
- **Learning rate:** 0.01 and 0.03 are too slow for 20 epochs. 0.3 may be slightly better
  than the default of 0.1, but its lead barely exceeds the spread between seeds.

<details>
<summary>Validation accuracy for every setting (without distortions)</summary>

| Hidden units | Parameters | Mean | Lowest to highest seed |
| --- | --- | --- | --- |
| 16 | 12,730 | 94.72% | 94.64% to 94.87% |
| 32 | 25,450 | 96.32% | 96.15% to 96.62% |
| 64 | 50,890 | 97.01% | 96.95% to 97.10% |
| 128 (default) | 101,770 | 97.44% | 97.29% to 97.55% |
| 256 | 203,530 | 97.62% | 97.57% to 97.70% |

| Learning rate | Mean | Lowest to highest seed |
| --- | --- | --- |
| 0.01 | 94.39% | 94.15% to 94.56% |
| 0.03 | 96.46% | 96.35% to 96.55% |
| 0.1 (default) | 97.44% | 97.29% to 97.55% |
| 0.3 | 97.71% | 97.67% to 97.77% |
| 1.0 | 96.89% | 96.60% to 97.16% |

</details>

### Moving a digit breaks it

Shifting validation images by 3 pixels cuts accuracy from 98.05% to 63.00%.

![Line chart of validation accuracy against shift distance: 98.05% with no shift, 96.25% at 1 pixel, 85.80% at 2, 63.00% at 3 and 38.89% at 4](results/shift_robustness.png)

This happens because every weight is tied to one fixed pixel. The network never learns
that a 7 is still a 7 when it moves, and MNIST digits are always centered, so nothing in
training teaches it. A convolutional network would handle this better, because it looks
for the same small patterns everywhere in the image.

## How the demo prepares a drawing

Because position matters so much, each drawing is turned into an MNIST-style image
before the network sees it:

1. Redraw the strokes at a standard size and thickness, so that small drawings do not end
   up with thicker lines than large ones.
2. Find the box around the ink. If there is none, make no prediction.
3. Scale the longer side to 20 pixels, averaging pixels to get smooth gray edges.
4. Place it on a 28x28 black image with its center of mass in the middle.

The demo shows the result under "What the network sees". The code is in
[docs/drawing.js](docs/drawing.js) and [docs/preprocess.js](docs/preprocess.js).

## Run it yourself

Requires Python 3.10 or newer. On macOS or Linux:

```bash
git clone https://github.com/lillianmiao/digit-network.git
cd digit-network
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `python` instead of `python3`, and activate with `.venv\Scripts\activate`.

The trained model is included, so you can run any of these in any order:

```bash
python -m src.data           # download MNIST (11 MB, first time only), save sample digits
python -m src.baseline       # score the baseline
python -m src.sanity_check   # check that the untrained network behaves and can learn
python -m src.train          # train the network (about 30 seconds), replacing the saved model
python -m src.evaluate       # score the saved model on the test set
python -m src.analyze        # find where the model fails
python -m src.experiments    # compare 9 settings with 3 seeds each (about 2 minutes)
python -m src.export_web     # export the model for the browser demo
```

Results are saved to `results/`. Run `python -m src.train --help` for the training options,
including `--no-augment` to train without the random distortions.
If you train a different model, its old scores are removed, so run `src.evaluate`,
`src.analyze` and `src.export_web` again.

<details>
<summary>If the download fails with CERTIFICATE_VERIFY_FAILED on macOS</summary>

Your Python was installed without root certificates. Point it at the ones macOS provides,
then try again:

```bash
export SSL_CERT_FILE=/etc/ssl/cert.pem
```

</details>

### Run the demo locally

```bash
python -m http.server 8000 --directory docs
```

Then open <http://localhost:8000>. Opening `index.html` directly will not work, because
browsers block a local file from loading the weights.

### Run the tests

```bash
python -m pytest
```

The JavaScript tests need [Node](https://nodejs.org) 22.7 or newer, but no packages. One of
them is skipped unless you have run `python -m src.export_web`.

```bash
node --test tests/*.test.mjs
```

### Project structure

```text
src/
  data.py          download, split and preprocess MNIST
  baseline.py      closest-average baseline
  network.py       the network: forward pass, loss, backpropagation
  sanity_check.py  quick checks before full training
  augment.py       random distortions of the training images
  train.py         training loop and learning curves
  evaluate.py      final test score
  analyze.py       mistakes, confidence and the shift test
  experiments.py   hidden size and learning rate comparison
  export_web.py    export the model for the demo
tests/             Python and JavaScript tests
models/            the trained model
results/           plots and metrics
docs/              the browser demo, served by GitHub Pages
```

## Limitations

- It always answers with a digit, even for a scribble or a letter.
- It can be confident and wrong.
- It depends on careful centering, as the shift test shows.
- MNIST digits are clean, centered and written on paper. Digits drawn on a screen can be
  read less accurately than the test score suggests.

## What I learned

- **A good test score isn't the whole story.** My first model got 97.76% on the test set, but when I tried the demo myself it kept misreading my 5s. The problem turned out to be partly how thick my strokes were, which the test set could never have shown me.
- **Backpropagation is the chain rule, applied over and over.** I knew the chain rule from calc 3, but it clicked when I saw that each weight's gradient is just the error at its output times its input.
- **This kind of network doesn't really "see" shapes.** Moving a digit 3 pixels dropped accuracy from about 98% to 63%, because every weight is tied to one exact pixel. That made me understand why people use convolutional networks for images.

## License

[MIT](LICENSE)
