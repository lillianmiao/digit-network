"""Compare hidden sizes and learning rates on the validation set.

Run ``python -m src.experiments``. One setting changes at a time, the rest stay
at the defaults, and every setting is run with the same seeds. The training images
are not distorted, so these results are for the network without augmentation.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator, PercentFormatter

from src.baseline import save_metrics
from src.data import PROJECT_DIR, RESULTS_DIR, load_data
from src.network import NeuralNetwork
from src.train import (
    BATCH_SIZE, EPOCHS, HIDDEN_SIZE, LEARNING_RATE, best_epoch, train,
)

HIDDEN_SIZES = (16, 32, 64, 128, 256)
LEARNING_RATES = (0.01, 0.03, 0.1, 0.3, 1.0)
SEEDS = (0, 1, 2)
WORKERS = 4


def list_runs():
    """Return each (hidden_size, learning_rate, seed) to train, without repeats."""
    settings = [(size, LEARNING_RATE) for size in HIDDEN_SIZES]
    settings += [(HIDDEN_SIZE, rate) for rate in LEARNING_RATES]
    return [(*pair, seed) for pair in dict.fromkeys(settings) for seed in SEEDS]


def run_one(data, hidden_size, learning_rate, seed):
    """Train once and return the chosen epoch's scores, or note that it diverged."""
    try:
        # Overflow is expected when training diverges, and train() reports it.
        with np.errstate(over="ignore", invalid="ignore"):
            _, history = train(*data, hidden_size=hidden_size, learning_rate=learning_rate,
                               seed=seed, augment=False, verbose=False)
    except FloatingPointError:
        result = {"seed": seed, "diverged": True}
    else:
        best = best_epoch(history)
        result = {
            "seed": seed, "diverged": False, "chosen_epoch": best["epoch"],
            "train_accuracy": best["train_accuracy"], "val_accuracy": best["val_accuracy"],
        }
    outcome = "diverged" if result["diverged"] else f"{result['val_accuracy']:.2%}"
    print(f"hidden size {hidden_size:>3}, learning rate {learning_rate:<4}, "
          f"seed {seed}: {outcome}", flush=True)
    return result


def run_all(data):
    """Train every run, a few at a time, and return {(size, rate, seed): result}."""
    runs = list_runs()
    with ThreadPoolExecutor(WORKERS) as pool:
        return dict(zip(runs, pool.map(lambda run: run_one(data, *run), runs)))


def summarize(runs):
    """Return the mean, lowest and highest accuracy of the runs that finished."""
    scores = [r["val_accuracy"] for r in runs if not r["diverged"]]
    return {
        "mean": round(float(np.mean(scores)), 5) if scores else None,
        "lowest": min(scores, default=None),
        "highest": max(scores, default=None),
        "diverged": len(runs) - len(scores),
        "runs": runs,
    }


def count_parameters(hidden_size):
    """Return the number of weights and biases for a hidden size."""
    return sum(p.size for p in NeuralNetwork(hidden_size=hidden_size).params.values())


def group_results(results):
    """Arrange the results of ``run_all`` by the setting that was changed."""
    return {
        "hidden_size": [
            {"value": size, "parameters": count_parameters(size),
             **summarize([results[size, LEARNING_RATE, seed] for seed in SEEDS])}
            for size in HIDDEN_SIZES
        ],
        "learning_rate": [
            {"value": rate,
             **summarize([results[HIDDEN_SIZE, rate, seed] for seed in SEEDS])}
            for rate in LEARNING_RATES
        ],
    }


def plot_setting(ax, rows, default):
    """Draw mean accuracy for each value, with bars from the lowest to the highest."""
    finished = [r for r in rows if r["mean"] is not None]
    values = [r["value"] for r in finished]
    means = np.array([r["mean"] for r in finished])
    below = means - [r["lowest"] for r in finished]
    above = [r["highest"] for r in finished] - means
    ax.errorbar(values, means, yerr=[below, above], color="#257de0", linewidth=2,
                marker="o", markersize=7, capsize=5, label="Mean, with lowest to highest seed")
    ax.axvline(default, color="#666666", linestyle="--", linewidth=1.5, zorder=1,
               label=f"Default ({default})")
    for r in rows:
        if r["diverged"]:
            ax.text(r["value"], 0.03, f"{r['diverged']} of {len(r['runs'])}\ndiverged",
                    transform=ax.get_xaxis_transform(), ha="center")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.grid(axis="y", color="#e5e5e5", linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", facecolor="white", edgecolor="none", framealpha=1)


def plot_experiments(grouped, path):
    """Save accuracy against hidden size and against learning rate, side by side."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    plot_setting(left, grouped["hidden_size"], HIDDEN_SIZE)
    left.set_xticks(HIDDEN_SIZES, [
        f"{r['value']}\n({r['parameters']:,})" for r in grouped["hidden_size"]
    ])
    left.set(xlabel="Hidden units (parameters in brackets), log scale",
             ylabel="Validation accuracy", title="Hidden size")
    plot_setting(right, grouped["learning_rate"], LEARNING_RATE)
    right.set_xticks(LEARNING_RATES, LEARNING_RATES)
    right.set(xlabel="Learning rate, log scale", title="Learning rate")
    right.tick_params(labelleft=True)
    fig.suptitle(f"Validation accuracy, best of {EPOCHS} epochs, {len(SEEDS)} seeds per setting")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_table(name, rows):
    """Print one line of results for each value of a setting."""
    print(f"\n{name:<14}   mean    lowest  highest  diverged")
    for r in rows:
        scores = [f"{r[key]:.2%}" if r[key] is not None else "-"
                  for key in ("mean", "lowest", "highest")]
        print(f"{r['value']:<14}  {scores[0]:>6}  {scores[1]:>6}  {scores[2]:>6}  {r['diverged']}")


def main():
    """Run the experiments and save the results, plot and main numbers."""
    data = load_data()[:4]
    start = time.perf_counter()
    grouped = group_results(run_all(data))
    print(f"\nFinished {len(list_runs())} runs in {time.perf_counter() - start:.0f}s")
    for name, rows in grouped.items():
        print_table(name, rows)

    defaults = {"epochs": EPOCHS, "batch_size": BATCH_SIZE,
                "hidden_size": HIDDEN_SIZE, "learning_rate": LEARNING_RATE}
    json_path = RESULTS_DIR / "experiments.json"
    json_path.write_text(json.dumps({"defaults": defaults, **grouped}, indent=2) + "\n")
    plot_experiments(grouped, RESULTS_DIR / "experiments.png")
    main_numbers = {
        name: [{key: r[key] for key in ("value", "mean", "lowest", "highest")} for r in rows]
        for name, rows in grouped.items()
    }
    save_metrics("experiments", main_numbers, RESULTS_DIR / "metrics.json")
    print(f"\nSaved results and plot to {RESULTS_DIR.relative_to(PROJECT_DIR)}/")


if __name__ == "__main__":
    main()
