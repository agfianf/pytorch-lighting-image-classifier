"""python -m pytest test/test_lr_suggestion.py"""
import numpy as np

from src.utils.lr_suggestion import suggest_lr

LRS = np.logspace(-5, -1, 100)


def curve(noise, seed=0):
    """Flat, falls around 1e-3, explodes above 1e-2, as a finder curve does."""
    x = np.log10(LRS)
    loss = 2.0 - 1.2 / (1 + np.exp(-(x + 3) * 6)) + 6 / (1 + np.exp(-(x + 1.5) * 8))
    return loss + np.random.default_rng(seed).normal(0, noise, len(x))


def test_clean_curve():
    assert 3e-4 < suggest_lr(LRS, curve(0.0)) < 3e-3


def test_noise_never_picks_the_exploding_part():
    for seed in range(200):
        lr = suggest_lr(LRS, curve(0.5, seed))
        assert lr is None or lr < 2e-2


def test_no_answer_when_the_loss_only_rises():
    assert suggest_lr(LRS, np.linspace(1, 5, 100)) is None


def test_no_answer_on_a_short_or_broken_curve():
    assert suggest_lr(LRS[:10], np.ones(10)) is None
    assert suggest_lr(LRS, np.full(100, np.nan)) is None
