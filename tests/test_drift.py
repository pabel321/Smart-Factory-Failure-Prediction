import numpy as np
import pandas as pd

from predictive_maintenance.drift import categorical_psi, population_stability_index


def test_psi_detects_shift():
    rng = np.random.default_rng(42)
    reference = rng.normal(0, 1, 3000)
    stable = rng.normal(0, 1, 3000)
    shifted = rng.normal(2, 1, 3000)
    assert population_stability_index(reference, stable) < 0.1
    assert population_stability_index(reference, shifted) > 0.25


def test_categorical_psi():
    reference = pd.Series(["L"] * 70 + ["M"] * 20 + ["H"] * 10)
    current = pd.Series(["L"] * 20 + ["M"] * 20 + ["H"] * 60)
    assert categorical_psi(reference, current) > 0.25
