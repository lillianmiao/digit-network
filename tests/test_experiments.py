"""Tests for src/experiments.py, with training replaced by a fake."""

import json

import pytest

from src import experiments


@pytest.fixture
def calls(monkeypatch):
    """Replace train() with a fake that diverges at learning rate 1.0, seed 2."""
    calls = []

    def fake_train(*data, hidden_size, learning_rate, seed, augment, verbose):
        assert not augment
        calls.append((hidden_size, learning_rate, seed))
        if learning_rate == 1.0 and seed == 2:
            raise FloatingPointError("the loss became nan")
        score = 0.9 + seed / 100
        return None, [{"epoch": 1, "train_accuracy": 1.0, "val_accuracy": score, "val_loss": 0.1}]

    monkeypatch.setattr(experiments, "train", fake_train)
    return calls


def test_every_setting_and_seed_runs_once(calls):
    experiments.run_all(data=())
    pairs = {(size, 0.1) for size in (16, 32, 64, 128, 256)}
    pairs |= {(128, rate) for rate in (0.01, 0.03, 0.1, 0.3, 1.0)}
    assert len(pairs) == 9  # the shared default is counted once
    assert sorted(calls) == sorted((*pair, seed) for pair in pairs for seed in (0, 1, 2))


def test_divergence_is_recorded_and_other_runs_continue(calls):
    grouped = experiments.group_results(experiments.run_all(data=()))
    default, diverged = grouped["learning_rate"][2], grouped["learning_rate"][4]
    assert (default["mean"], default["lowest"], default["highest"]) == (0.91, 0.9, 0.92)
    assert default["diverged"] == 0
    assert diverged["diverged"] == 1
    assert diverged["runs"][2] == {"seed": 2, "diverged": True}
    assert diverged["mean"] == 0.905  # the two seeds that finished


def test_summary_when_every_run_diverges():
    summary = experiments.summarize([{"seed": 0, "diverged": True}])
    assert summary["mean"] is None
    assert summary["diverged"] == 1
    json.dumps(summary, allow_nan=False)


def test_count_parameters():
    # 784 * 16 weights + 16 biases + 16 * 10 weights + 10 biases
    assert experiments.count_parameters(16) == 12_730
