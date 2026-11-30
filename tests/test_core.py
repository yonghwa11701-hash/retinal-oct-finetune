"""Quick checks with synthetic data (no dataset or GPU needed).

Run: python -m pytest tests  (or: python tests/test_core.py)
"""
import math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import full_metrics
from federated import dirichlet_sites, BS


def test_perfect_predictions_score_one():
    y = np.repeat(np.arange(4), 25)
    p = np.eye(4)[y] * 0.96 + 0.01
    m = full_metrics(y, p, B=50)
    assert m["macro_auroc"] == 1 and m["accuracy"] == 1 and m["macro_f1"] == 1
    assert m["disease_sensitivity"] == 1 and m["disease_specificity"] == 1


def test_sites_partition_every_image_once():
    y = np.random.default_rng(0).integers(0, 4, 5000)
    sites = dirichlet_sites(y, 4, 0.5, 42)
    allidx = np.concatenate(sites)
    assert len(allidx) == len(y) and len(np.unique(allidx)) == len(y)


def test_fedavg_schedule_decays_like_pooled():
    """Regression test for the 30 Nov fix: every arm must end the cosine schedule near zero."""
    LR, n, rounds = 3e-4, 20000, 10
    total = math.ceil(rounds * n / BS); warm = int(0.05 * total)
    lr_fn = lambda s: LR * ((s + 1) / warm if s < warm else
                            0.5 * (1 + math.cos(math.pi * min(1, max(0, s - warm) / (total - warm)))))
    round_steps = math.ceil(n / BS)
    for site_n in [696, 2626, 9873]:
        local = math.ceil(site_n / BS); k = round_steps / local
        last = lr_fn((rounds - 1) * round_steps + (local - 1) * k)
        assert last < 0.01 * LR, (site_n, last / LR)


def test_doctests():
    import doctest, metrics, federated, features, external
    for mod in (metrics, federated, features, external):
        r = doctest.testmod(mod)
        assert r.failed == 0, (mod.__name__, r)


def test_bad_input_is_rejected():
    y = np.array([0, 1, 2, 3]); bad = np.full((4, 4), 0.5)  # rows sum to 2
    try:
        full_metrics(y, bad, B=5)
    except AssertionError:
        return
    raise AssertionError("full_metrics accepted non-probability input")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("passed", name)
