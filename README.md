# digit-network

A neural network that recognizes handwritten digits (MNIST), built from scratch
with NumPy. No PyTorch, TensorFlow or scikit-learn.

**Status:** in progress. Data loading and a simple baseline are done; the
network itself comes next.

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
python -m src.data       # download MNIST (11 MB, first time only), save sample digits
python -m src.baseline   # score the baseline, save its plot and accuracy
python -m pytest         # run the tests (no download needed)
```

Plots and metrics are saved to `results/`.

If the download fails with `CERTIFICATE_VERIFY_FAILED` on macOS, your Python was
installed without root certificates. Point it at the ones macOS provides, then
try again:

```bash
export SSL_CERT_FILE=/etc/ssl/cert.pem
```

## Baseline

The baseline averages all the training images of each digit, then labels a new
image with the digit whose average is closest (smallest squared distance). It
gives the network a score to beat.

| Model | Test accuracy |
| --- | --- |
| Nearest average | 82.03% |

![Average image of each digit](results/average_digits.png)

## Data

The 60,000 non-test images are shuffled with a fixed seed and split into 50,000
for training and 10,000 for validation. The 10,000 test images are used only for
final scores. The baseline has nothing to tune, so it uses all 60,000.

## License

[MIT](LICENSE)
