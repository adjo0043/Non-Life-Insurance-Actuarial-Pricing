"""Tests du protocole de validation commun : déviances par pli, comparaison appariée et validation hors temps."""

from __future__ import annotations

import numpy as np
import pytest

from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel
from actuarial_pricing.modeling.validation import (
    fold_deviance_totals,
    out_of_time_validation,
    paired_fold_comparison,
)

def test_fold_deviance_totals():
    """Vérifie que la somme des déviances par pli égale la déviance totale."""
    y = np.array([0.0, 1.0, 0.0, 2.0, 0.0])
    mu = np.array([0.2, 0.8, 0.1, 1.5, 0.4])
    folds = np.array([0, 0, 1, 1, 1])
    totals = fold_deviance_totals(y, mu, folds)
    assert totals.shape == (2,)
    assert totals.sum() == pytest.approx(float(fold_deviance_totals(y, mu, np.zeros(5, dtype=int))[0]))
    with pytest.raises(ValueError):
        fold_deviance_totals(y, mu[:4], folds)

def test_paired_fold_comparison_verdicts():
    """Vérifie que le verdict de comparaison appariée suit le signe de l'écart et le seuil de tolérance."""
    ref = np.array([100.0, 101.0, 99.0, 100.5, 100.0])
    better = paired_fold_comparison(ref - 3.0, ref)
    assert better.delta == pytest.approx(-15.0) and better.verdict == "meilleur" and better.folds_won == 5
    assert paired_fold_comparison(ref + 0.3, ref).verdict == "équivalent"
    assert paired_fold_comparison(ref + 0.5, ref).verdict == "moins bon"
    with pytest.raises(ValueError):
        paired_fold_comparison(ref[:1], ref[:1])

def test_out_of_time_validation(portfolio, standard_transformers):
    """Vérifie la validation hors temps du dernier exercice par un modèle ajusté sur les exercices antérieurs."""
    model = PoissonGLMFrequencyModel(GLMSpec((GLMTerm("driv_m_age", "log"), GLMTerm("geo_postcode_2digits", "region"))))
    out = out_of_time_validation(model, portfolio[0].for_peril("bi"), standard_transformers())
    assert out["test_year"] == 2024.0
    assert 0.5 < out["oe_ratio"] < 2.0
    assert out["deviance"] < out["null_deviance"]
