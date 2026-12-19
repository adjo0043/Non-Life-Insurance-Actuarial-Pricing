"""Tests du protocole de validation commun : déviances par pli, comparaison appariée et validation hors temps."""

from __future__ import annotations

import numpy as np
import pytest

from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.frequency.glm import GLMSpec, GLMTerm, PoissonGLMFrequencyModel
from actuarial_pricing.modeling.oof_cache import _dataset_digest
from actuarial_pricing.modeling.severity import BaselineMeanSeverityModel
from actuarial_pricing.modeling.validation import (
    build_cv_report,
    cross_validate_model,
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

def test_cv_report_weighted_mean_ddof1_and_cache_digest(portfolio):
    """Vérifie la moyenne pondérée, l'écart-type empirique (ddof=1) et l'empreinte des montants."""
    rep = build_cv_report([0.10, 0.20], fold_weights=[100.0, 300.0])
    assert rep.mean_score == pytest.approx(0.175)
    assert rep.std_score == pytest.approx(float(np.std([0.10, 0.20], ddof=1)))

    sub = portfolio[0].for_peril("md").subset_by_indices(range(200))
    d1 = _dataset_digest(sub)
    amt = np.asarray(sub.column_array("claim_amount"), dtype=np.float64).copy()
    amt[0] += 100.0
    d2 = _dataset_digest(sub._with_col_overrides({"claim_amount": amt}))
    assert d1 != d2

def test_cross_validate_severity_raises_on_empty_validation_claims(portfolio):
    """Vérifie qu'un pli de validation sans sinistre positif lève ValueError en sévérité."""
    ds = portfolio[0].for_peril("md")
    pos_idx = np.flatnonzero(ds.column_array("claim_number") >= 1.0)[:40]
    zero_idx = np.flatnonzero(ds.column_array("claim_number") == 0.0)[:40]
    tr_fold = ds.subset_by_indices(pos_idx)
    va_fold = ds.subset_by_indices(zero_idx)
    prepared_folds = ((tr_fold, va_fold, np.arange(va_fold.size())), (tr_fold, tr_fold, np.arange(tr_fold.size())))
    with pytest.raises(ValueError, match="no positive claims"):
        cross_validate_model(
            BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE),
            ds.subset_by_indices(np.concatenate([pos_idx, zero_idx])),
            prepared_folds=prepared_folds,
        )


def test_forward_temporal_cv_and_fixed_1se_and_cache_sig(prepared_md):
    """Vérifie forward_temporal CV (GLM/GAM/Baseline), monotonie 1-SE et signatures de cache OOF."""
    from actuarial_pricing.modeling.frequency.baseline import BaselineExposureFrequencyModel
    from actuarial_pricing.modeling.frequency.boosted_glm import BoostedGLMFrequencyModel
    from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel
    from actuarial_pricing.modeling.oof_cache import build_cv_signature
    from actuarial_pricing.modeling.validation import (
        cross_validate_frequency_with_oof,
        fixed_1se_tolerance,
        prepare_cv_folds,
    )
    from _common import ML_FEATURES

    ds = prepared_md[0].for_peril("md")
    sub = ds.subset_by_indices(list(range(0, ds.size(), 25)))
    spec = GLMSpec((GLMTerm("admi_risk_year", "factor"), GLMTerm("driv_m_age", "lin"), GLMTerm("veh_type", "factor")))
    years = np.asarray(sub.column_array("admi_risk_year"), dtype=np.int64)
    first_year = int(years.min())

    for model in (
        BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE),
        PoissonGLMFrequencyModel(spec, min_level_exposure=10.0),
        PoissonGAMFrequencyModel(spec, log10_lambda_grid=(2.0,), min_level_exposure=10.0),
    ):
        rep = cross_validate_model(model, sub, strategy="forward_temporal")
        assert rep.strategy == "forward_temporal" and np.isfinite(rep.mean_score)
        rep_oof, oof, fids = cross_validate_frequency_with_oof(model, sub, strategy="forward_temporal")
        assert rep_oof.mean_score == pytest.approx(rep.mean_score, rel=1e-12)
        assert bool(np.all(fids[years == first_year] == -1))
        assert bool(np.all(fids[years > first_year] >= 0))
        assert bool(np.all(np.isfinite(oof[years > first_year])))

    # Monotonie 1-SE : un candidat plus mauvais (delta plus grand) mais plus bruyant ne peut battre un meilleur
    deltas = np.array([0.0, 2.0, 5.0, 8.0])
    ses = np.array([0.0, 1.0, 1.5, 50.0])
    tol = fixed_1se_tolerance(deltas, ses, n_std_errors=1.0)
    within = deltas <= tol
    assert within[0] and not within[3] and (not within[2] or within[1])

    # Signature de cache sensible à prepared_folds et invariante au learning_rate implicite/explicite de BoostedGLM
    folds_a = prepare_cv_folds(sub, n_splits=3, random_state=1)
    folds_b = prepare_cv_folds(sub, n_splits=3, random_state=2)
    glm_m = PoissonGLMFrequencyModel(spec)
    sig_a = build_cv_signature(sub, glm_m, (), n_splits=3, prepared_folds=folds_a)
    sig_b = build_cv_signature(sub, glm_m, (), n_splits=3, prepared_folds=folds_b)
    assert sig_a != sig_b

    b_imp = BoostedGLMFrequencyModel(glm_m, ML_FEATURES, n_estimators=10, backend="sklearn")
    b_exp = BoostedGLMFrequencyModel(glm_m, ML_FEATURES, n_estimators=10, learning_rate=0.01, backend="sklearn")
    assert build_cv_signature(sub, b_imp, (), n_splits=3) == build_cv_signature(sub, b_exp, (), n_splits=3)


def test_folds_digest_cache_and_harmonizer_factor_cache(portfolio):
    """Vérifie le cache `_folds_digest` et l'équivalence bit-exacte de `CategoryHarmonizer` sur plis slicés."""
    from actuarial_pricing.modeling.oof_cache import _folds_digest
    from actuarial_pricing.modeling.validation import prepare_cv_folds
    from actuarial_pricing.preprocessing.transformers import CategoryHarmonizer

    ds = portfolio[0].for_peril("md").subset_by_indices(list(range(0, 12000, 3)))
    # Pré-remplit _factor_cache avant le découpage pour tester les modalités à effectif 0 dans un pli.
    for col in ("veh_make", "veh_fuel", "veh_type", "veh_use"):
        ds.factorized_column(col)
    folds_1 = prepare_cv_folds(ds, n_splits=3, random_state=42)
    folds_2 = prepare_cv_folds(ds, n_splits=3, random_state=7)
    d1 = _folds_digest(folds_1)
    assert _folds_digest(folds_1) == d1
    assert _folds_digest(folds_2) != d1

    tr_fold, va_fold, _ = folds_1[0]
    harm = CategoryHarmonizer(min_exposure=50.0).fit(tr_fold)
    out_va = harm.transform_dataset(va_fold)
    for rec_in, rec_out in zip(va_fold, out_va):
        assert rec_out == harm.transform_record(rec_in)
