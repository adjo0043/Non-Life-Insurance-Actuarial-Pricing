"""Tests unitaires pour le module ``actuarial_pricing.modeling`` et ses
sous-packages ``frequency/`` et ``severity/``."""

from __future__ import annotations

import csv
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from actuarial_pricing.domain import (
    ClaimOutcome,
    DriverProfile,
    EmptyDatasetError,
    ModelingPhase,
    PolicyDataset,
    UnfittedModelError,
)
from actuarial_pricing.modeling import (
    ALL_RATING_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PHASE_1_DRIVER_VEHICLE_FEATURES,
    PHASE_2_CONTRACT_HISTORY_FEATURES,
    PHASE_3_GEOGRAPHIC_FEATURES,
    PHASE_FEATURES,
    ActuarialModel,
    BaselineExposureFrequencyModel,
    BaselineMeanSeverityModel,
    CrossValidationReport,
    FrequencyModel,
    GAMFrequencyModel,
    GAMSeverityModel,
    GammaGLMSeverityModel,
    GBMFrequencyModel,
    GBMSeverityModel,
    NeuralNetFrequencyModel,
    NeuralNetSeverityModel,
    PoissonGAMFrequencyModel,
    PoissonGLMFrequencyModel,
    RandomForestFrequencyModel,
    RandomForestSeverityModel,
    SeverityModel,
    SmoothTerm,
    cross_validate_model,
    cumulative_phase_features,
    frequency,
    oof_calibration_table,
    oof_deviance_by_year,
    out_of_fold_predictions,
    severity,
)
from actuarial_pricing.modeling.frequency._tree_features import category_labels, mean_poisson_deviance
from actuarial_pricing.modeling.oof_cache import (
    build_cv_signature,
    cached_cross_validate,
    cached_cross_validate_with_oof,
    resolve_oof_cache_dir,
)
from actuarial_pricing.preprocessing import (
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
)
from tests.test_domain import DATA, TEXT


@pytest.fixture()
def ds() -> PolicyDataset:
    return PolicyDataset.from_csv_text(TEXT)


@pytest.fixture()
def train_ds(ds: PolicyDataset) -> PolicyDataset:
    train, _ = ds.split_by_purpose()
    return train


# ------------------------------------ Découpage en binôme frequency/ et severity/ --
def test_binome_subpackages_and_facade_exports():
    """Vérifie que les sous-packages ``frequency/`` et ``severity/`` exposent les
    bonnes classes et que ``families.py`` les ré-exporte à l'identique.
    """
    assert frequency.BaselineExposureFrequencyModel is BaselineExposureFrequencyModel
    assert frequency.PoissonGLMFrequencyModel is PoissonGLMFrequencyModel
    assert frequency.GAMFrequencyModel is GAMFrequencyModel
    assert frequency.RandomForestFrequencyModel is RandomForestFrequencyModel
    assert frequency.GBMFrequencyModel is GBMFrequencyModel
    assert frequency.NeuralNetFrequencyModel is NeuralNetFrequencyModel

    assert severity.BaselineMeanSeverityModel is BaselineMeanSeverityModel
    assert severity.GammaGLMSeverityModel is GammaGLMSeverityModel
    assert severity.GAMSeverityModel is GAMSeverityModel
    assert severity.RandomForestSeverityModel is RandomForestSeverityModel
    assert severity.GBMSeverityModel is GBMSeverityModel
    assert severity.NeuralNetSeverityModel is NeuralNetSeverityModel


# ------------------------------------------------ Registres de variables par phase --
def test_phase_feature_registries():
    available = set(PolicyDataset.available_columns())
    assert set(PHASE_FEATURES) == set(ModelingPhase)
    for phase, cols in PHASE_FEATURES.items():
        assert isinstance(cols, tuple) and len(cols) > 0
        assert set(cols) <= available

    assert PHASE_FEATURES[ModelingPhase.PHASE_1_DRIVER_VEHICLE] == PHASE_1_DRIVER_VEHICLE_FEATURES
    assert PHASE_FEATURES[ModelingPhase.PHASE_2_CONTRACT_HISTORY] == PHASE_2_CONTRACT_HISTORY_FEATURES
    assert PHASE_FEATURES[ModelingPhase.PHASE_3_GEOGRAPHIC] == PHASE_3_GEOGRAPHIC_FEATURES == ("geo_postcode_2digits",)

    assert cumulative_phase_features(ModelingPhase.PHASE_1_DRIVER_VEHICLE) == PHASE_1_DRIVER_VEHICLE_FEATURES
    assert cumulative_phase_features(ModelingPhase.PHASE_2_CONTRACT_HISTORY) == (
        PHASE_1_DRIVER_VEHICLE_FEATURES + PHASE_2_CONTRACT_HISTORY_FEATURES
    )
    assert cumulative_phase_features(ModelingPhase.PHASE_3_GEOGRAPHIC) == ALL_RATING_FEATURES
    assert CATEGORICAL_FEATURES | NUMERIC_FEATURES == frozenset(ALL_RATING_FEATURES)
    assert CATEGORICAL_FEATURES.isdisjoint(NUMERIC_FEATURES)


# ---------------------------------------------------- Classes de base abstraites --
def test_abstract_classes_cannot_be_instantiated():
    for cls in (ActuarialModel, FrequencyModel, SeverityModel):
        with pytest.raises(TypeError):
            cls(ModelingPhase.PHASE_1_DRIVER_VEHICLE)  # type: ignore[abstract]


# ----------------------------------------- Modèles de référence et entraînement --
def test_baseline_exposure_frequency_model_end_to_end(ds: PolicyDataset, train_ds: PolicyDataset):
    model = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE)
    assert not model.is_fitted
    assert model.training_years == frozenset()
    assert model.features == PHASE_1_DRIVER_VEHICLE_FEATURES
    assert model._rep_ok()

    # Vérification de l'immuabilité
    with pytest.raises(AttributeError):
        model._is_fitted = True  # type: ignore[misc]

    # Vérifications sur un modèle non entraîné ou un jeu vide
    with pytest.raises(UnfittedModelError):
        model.predict(train_ds)
    with pytest.raises(EmptyDatasetError):
        model.fit(PolicyDataset())

    # Ajustement sur le jeu d'entraînement (retourne une nouvelle instance sans modifier l'originale)
    fitted = model.fit(train_ds)
    assert fitted is not model
    assert not model.is_fitted
    assert fitted.is_fitted
    assert fitted._rep_ok()
    assert fitted.training_years == frozenset({2021, 2024})

    # Vérification de la fréquence empirique pondérée par l'exposition : sum(claim_number) / sum(exposition)
    expected_claims = sum(r.outcome.claim_number for r in train_ds if r.outcome is not None)
    expected_exposure = math.fsum(r.admi_risk_exposure for r in train_ds)
    expected_lambda = expected_claims / expected_exposure
    assert math.isclose(fitted.lambda_bar, expected_lambda, rel_tol=1e-12)

    # Prédiction sur train_ds et sur ds complet (incluant les polices game)
    with pytest.raises(EmptyDatasetError):
        fitted.predict(PolicyDataset())

    preds = fitted.predict(ds)
    assert isinstance(preds, np.ndarray) and preds.dtype == np.float64
    assert preds.shape == (ds.size(),)
    assert np.all(preds > 0.0)
    np.testing.assert_allclose(preds, expected_lambda * ds.column_array("admi_risk_exposure"))


def test_baseline_mean_severity_model_end_to_end(ds: PolicyDataset, train_ds: PolicyDataset):
    model = BaselineMeanSeverityModel(ModelingPhase.PHASE_2_CONTRACT_HISTORY)
    assert not model.is_fitted
    assert model.features == PHASE_2_CONTRACT_HISTORY_FEATURES
    assert model._rep_ok()

    with pytest.raises(UnfittedModelError):
        model.predict(train_ds)

    fitted = model.fit(train_ds)
    assert fitted.is_fitted and not model.is_fitted
    assert fitted._rep_ok()
    # Seule la police id=4 (année 2024) possède un sinistre positif
    assert fitted.training_years == frozenset({2024})
    assert math.isclose(fitted.severity_bar, train_ds[3].outcome.claim_amount, rel_tol=1e-12)

    preds = fitted.predict(ds)
    assert preds.shape == (ds.size(),)
    assert preds.dtype == np.float64
    assert np.all(preds > 0.0)
    np.testing.assert_allclose(preds, np.full(ds.size(), fitted.severity_bar))

    # Un sous-ensemble vide après filtrage des sinistres positifs lève EmptyDatasetError
    no_claim_ds = PolicyDataset([train_ds[0], train_ds[1], train_ds[2]])
    with pytest.raises(EmptyDatasetError):
        model.fit(no_claim_ds)


def test_pure_premium_conservation_on_baselines(train_ds: PolicyDataset):
    freq = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE).fit(train_ds)
    sev = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE).fit(train_ds)
    pure_premium = freq.predict(train_ds) * sev.predict(train_ds)
    observed_loss = train_ds.column_array("claim_amount")
    assert math.isclose(float(pure_premium.sum()), float(observed_loss.sum()), rel_tol=1e-12)


# ------------------------------------- Squelettes des 5 modèles de sévérité non implémentés --
@pytest.mark.parametrize(
    "cls",
    [
        GammaGLMSeverityModel,
        GAMSeverityModel,
        RandomForestSeverityModel,
        GBMSeverityModel,
        NeuralNetSeverityModel,
    ],
)
def test_skeleton_families_validation_and_not_implemented(cls, train_ds: PolicyDataset):
    """Vérifie que les 5 squelettes de sévérité restants valident leurs hyperparamètres,
    protègent ``predict()`` et ``fit()``, et lèvent ``NotImplementedError`` dans
    ``_fit_impl`` et ``_predict_impl``.
    """
    model = cls(ModelingPhase.PHASE_1_DRIVER_VEHICLE)
    assert isinstance(model, ActuarialModel)
    assert not model.is_fitted
    assert model._rep_ok()

    with pytest.raises(UnfittedModelError):
        model.predict(train_ds)
    with pytest.raises(EmptyDatasetError):
        model.fit(PolicyDataset())

    # L'appel à fit() sur un jeu valide atteint _fit_impl et lève NotImplementedError
    with pytest.raises(NotImplementedError, match="À implémenter dans la phase de modélisation"):
        model.fit(train_ds)

    with pytest.raises(NotImplementedError, match="À implémenter dans la phase de modélisation"):
        model._predict_impl(train_ds)


# ------------------------------------ Modèle GLM de fréquence Poisson / Quasi-Poisson --
@pytest.mark.parametrize(
    "phase",
    [
        ModelingPhase.PHASE_1_DRIVER_VEHICLE,
        ModelingPhase.PHASE_2_CONTRACT_HISTORY,
        ModelingPhase.PHASE_3_GEOGRAPHIC,
    ],
)
def test_poisson_glm_frequency_model_phases_and_balance(
    phase: ModelingPhase,
    ds: PolicyDataset,
    train_ds: PolicyDataset,
):
    """Vérifie l'ajustement et la prédiction de PoissonGLMFrequencyModel sur les 3 phases,
    avec terme quadratique d'âge et interactions, ainsi que la propriété d'équilibre global.
    """
    model = PoissonGLMFrequencyModel(
        phase=phase,
        include_quadratic_age=True,
        include_interactions=True,
        include_risk_year=(phase != ModelingPhase.PHASE_1_DRIVER_VEHICLE),
    )
    assert not model.is_fitted
    assert model._rep_ok()

    with pytest.raises(UnfittedModelError):
        model.predict(train_ds)
    with pytest.raises(UnfittedModelError):
        model.relativity_table()
    with pytest.raises(UnfittedModelError):
        model.diagnostics_summary()

    fitted = model.fit(train_ds)
    assert fitted.is_fitted and not model.is_fitted
    assert fitted._rep_ok()
    assert fitted.dispersion is not None and fitted.dispersion > 0.0

    y = train_ds.column_array("claim_number")
    preds_train = fitted.predict(train_ds)
    assert preds_train.shape == (train_ds.size(),)
    assert np.all(np.isfinite(preds_train)) and np.all(preds_train > 0.0)
    assert np.isclose(np.sum(preds_train), np.sum(y), rtol=1e-6)

    preds_all = fitted.predict(ds)
    assert preds_all.shape == (ds.size(),)
    assert np.all(np.isfinite(preds_all)) and np.all(preds_all > 0.0)


def test_poisson_glm_diagnostics_relativities_and_nested_comparison(
    ds: PolicyDataset,
    train_ds: PolicyDataset,
):
    """Vérifie relativity_table(), diagnostics_summary(), compare_nested() et la
    résistance aux modalités jamais vues ('byd', '_OTHER_OR_UNSEEN_').
    """
    m1 = PoissonGLMFrequencyModel(
        phase=ModelingPhase.PHASE_1_DRIVER_VEHICLE,
        include_quadratic_age=False,
    ).fit(train_ds)
    m3_inter = PoissonGLMFrequencyModel(
        phase=ModelingPhase.PHASE_3_GEOGRAPHIC,
        include_quadratic_age=True,
        include_risk_year=True,
        include_interactions=True,
    ).fit(train_ds)

    rel_df = m3_inter.relativity_table(use_quasipoisson=True)
    expected_cols = [
        "term",
        "coef",
        "relativity",
        "ci_95_low",
        "ci_95_high",
        "std_err_poisson",
        "p_value_poisson",
        "std_err_qp",
        "p_value_qp",
    ]
    assert list(rel_df.columns) == expected_cols
    assert "Intercept" in rel_df["term"].values
    assert "driv_m_age_sq_centered" in rel_df["term"].values
    assert any(t.startswith("inter[") for t in rel_df["term"].values)
    assert np.all(np.isfinite(rel_df["relativity"].to_numpy()))
    assert np.all(rel_df["relativity"].to_numpy() > 0.0)

    diag = m3_inter.diagnostics_summary()
    for key in (
        "n_obs",
        "df_model",
        "df_resid",
        "null_deviance",
        "deviance",
        "mean_deviance",
        "pseudo_r2_mcfadden",
        "phi_pearson",
        "aic",
        "bic",
        "balance_factor",
        "cameron_trivedi_nb1",
        "cameron_trivedi_nb2",
        "base_levels",
        "aicc",
        "merged_category_levels",
        "solver_used",
    ):
        assert key in diag
    assert len(diag["cameron_trivedi_nb1"]) == 4
    assert len(diag["cameron_trivedi_nb2"]) == 4
    assert diag["solver_used"] in {"statsmodels_irls", "penalized_irls_fallback"}

    resid_tbl, resid_extra = m3_inter.residuals_summary(train_ds)
    assert list(resid_tbl.index) == ["Résidus de Pearson r_i^P", "Résidus de déviance r_i^D"]
    assert resid_extra["r_pearson"].shape == (train_ds.size(),)
    assert math.isclose(resid_extra["deviance"], diag["deviance"], rel_tol=1e-9)

    nested = m1.compare_nested(m3_inter)
    for k in (
        "delta_df",
        "delta_deviance",
        "chi2_p_value",
        "f_stat_qp",
        "f_p_value_qp",
        "delta_aic",
        "delta_bic",
    ):
        assert k in nested and math.isfinite(nested[k])
    assert nested["delta_df"] >= 1.0
    assert 0.0 <= nested["chi2_p_value"] <= 1.0
    assert 0.0 <= nested["f_p_value_qp"] <= 1.0

    # Résistance aux modalités inconnues ("byd", "_OTHER_OR_UNSEEN_")
    rec_byd = dataclasses.replace(
        train_ds[0],
        policy_id=999901,
        purpose="game",
        outcome=None,
        outcome_bi=None,
        vehicle=dataclasses.replace(train_ds[0].vehicle, veh_make="byd"),
    )
    rec_unseen = dataclasses.replace(
        train_ds[1],
        policy_id=999902,
        purpose="game",
        outcome=None,
        outcome_bi=None,
        vehicle=dataclasses.replace(train_ds[1].vehicle, veh_make="_OTHER_OR_UNSEEN_"),
    )
    unseen_ds = PolicyDataset([rec_byd, rec_unseen])
    unseen_preds = m3_inter.predict(unseen_ds)
    assert unseen_preds.shape == (2,)
    assert np.all(np.isfinite(unseen_preds)) and np.all(unseen_preds > 0.0)

    # Regroupement des modalités catégorielles (kept_category_levels)
    m_grouped = PoissonGLMFrequencyModel(
        phase=ModelingPhase.PHASE_3_GEOGRAPHIC,
        include_quadratic_age=True,
        include_risk_year=True,
        interaction_terms=(("driv_m_age", "veh_age"),),
        kept_category_levels={"veh_fuel": ("petrol",), "veh_use": ("professional",)},
    ).fit(train_ds)
    assert m_grouped.is_fitted and m_grouped._rep_ok()
    assert m_grouped.kept_category_levels == {"veh_fuel": ("petrol",), "veh_use": ("professional",)}
    m_grouped_diag = m_grouped.diagnostics_summary()
    assert isinstance(m_grouped_diag["merged_category_levels"], dict)
    assert "veh_fuel" in m_grouped_diag["merged_category_levels"]
    grouped_preds = m_grouped.predict(unseen_ds)
    assert grouped_preds.shape == (2,)
    assert np.all(np.isfinite(grouped_preds)) and np.all(grouped_preds > 0.0)


def test_skeleton_hyperparameter_validation():
    with pytest.raises(ValueError):
        PoissonGLMFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, alpha=-1.0)
    with pytest.raises(ValueError):
        GammaGLMSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, l1_ratio=1.5)
    with pytest.raises(ValueError):
        GAMFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, include_quadratic_age=True)
    with pytest.raises(ValueError):
        GAMSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, smoothing_lambda=0.0)
    with pytest.raises(ValueError):
        RandomForestFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, max_features=0)
    with pytest.raises(ValueError):
        RandomForestSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, max_features=0.0)
    with pytest.raises(ValueError):
        GBMFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, learning_rate=0.0)
    with pytest.raises(ValueError):
        GBMSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, num_leaves=1)
    with pytest.raises(ValueError):
        NeuralNetFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, activation="invalid")
    with pytest.raises(ValueError):
        NeuralNetSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, hidden_layers=())


def test_degenerate_columns_automatically_filtered_in_fit(train_ds: PolicyDataset):
    """Vérifie que ``ActuarialModel.fit`` écarte automatiquement les colonnes constantes
    détectées par ``PolicyDataset.degenerate_columns()`` sur un sous-échantillon de 2021.
    """
    recs = [train_ds[0], train_ds[1], train_ds[2]]
    recs[0] = dataclasses.replace(recs[0], outcome=ClaimOutcome(claim_number=1, claim_amount=500.0))
    ds_deg = PolicyDataset(recs)
    deg_cols = ds_deg.degenerate_columns()
    assert {"driv_y_age", "driv_y_add_flg", "veh_years_claim_free"} <= deg_cols

    baseline = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE).fit(ds_deg)
    assert baseline.is_fitted and baseline._rep_ok()
    assert "driv_y_age" not in baseline.features
    assert "driv_y_add_flg" not in baseline.features


# ----------------------------------------------- Validation croisée et Stabilité --
def test_cross_validation_report_rep_ok():
    report = CrossValidationReport(
        fold_scores=(0.20, 0.25, 0.30),
        mean_score=0.25,
        std_score=0.05,
    )
    assert report._rep_ok()

    assert not CrossValidationReport(fold_scores=(), mean_score=0.0, std_score=0.0)._rep_ok()
    assert not dataclasses.replace(report, std_score=-0.01)._rep_ok()
    assert not dataclasses.replace(report, mean_score=0.99)._rep_ok()
    assert not CrossValidationReport(fold_scores=(0.25, 0.25), mean_score=0.25, std_score=0.1)._rep_ok()


def test_validation_with_leak_free_transformers(train_ds: PolicyDataset):
    model = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE)

    # Les transformateurs non entraînés passés à cross_validate_model restent non entraînés en dehors des plis
    capper = DriverAgeCapper(18, 80)
    harmonizer = CategoryHarmonizer()
    imputer = MissingValueImputer()

    cv_strat = cross_validate_model(
        model,
        train_ds,
        n_splits=2,
        transformers=(capper, harmonizer, imputer),
        strategy="stratified_kfold",
    )
    assert cv_strat._rep_ok()
    assert len(cv_strat.fold_scores) == 2
    assert not capper.is_fitted and not harmonizer.is_fitted and not imputer.is_fitted

    cv_temp = cross_validate_model(
        model,
        train_ds,
        n_splits=2,
        transformers=(capper, harmonizer, imputer),
        strategy="forward_temporal",
    )
    assert cv_temp._rep_ok()
    assert cv_temp.strategy == "forward_temporal"

    with pytest.raises(EmptyDatasetError):
        cross_validate_model(model, PolicyDataset())
    with pytest.raises(ValueError):
        cross_validate_model(model, train_ds, n_splits=1)


# ----------------------------------------- Nouveaux tests d'audit et péril BI --
_BELGIAN_REGION_GROUPS: dict[str, str] = {
    **{str(pc): "Bruxelles" for pc in range(10, 13)},
    **{str(pc): "Wallonie" for pc in (13, 14, *range(40, 80))},
    **{str(pc): "Flandre" for pc in (*range(15, 40), *range(80, 100))},
}

_BI_AGE_BINS: tuple[tuple[float, float, str], ...] = (
    (0.0, 30.0, "<30"),
    (30.0, 50.0, "30-50"),
    (50.0, 60.0, "50-60"),
    (60.0, 150.0, "60+"),
)


def test_oof_cache_signatures_and_temporal_delegation(train_ds: PolicyDataset, tmp_path: Path):
    """Vérifie la signature complète dans oof_cache.py et la délégation hors stratified_kfold."""
    phase1 = ModelingPhase.PHASE_1_DRIVER_VEHICLE
    phase2 = ModelingPhase.PHASE_2_CONTRACT_HISTORY

    m_off = PoissonGLMFrequencyModel(phase1, exposure_treatment="offset")
    m_free = PoissonGLMFrequencyModel(phase1, exposure_treatment="free")
    assert build_cv_signature(train_ds, m_off, ()) != build_cv_signature(train_ds, m_free, ())

    s_abs = GammaGLMSeverityModel(phase1, model_value_ratio=False)
    s_rel = GammaGLMSeverityModel(phase1, model_value_ratio=True)
    assert build_cv_signature(train_ds, s_abs, ()) != build_cv_signature(train_ds, s_rel, ())

    base_fit = BaselineExposureFrequencyModel(phase1).fit(train_ds)
    m_no_base = PoissonGLMFrequencyModel(phase2, features=("cont_seniority",))
    m_with_base = PoissonGLMFrequencyModel(phase2, features=("cont_seniority",), base_model=base_fit)
    assert build_cv_signature(train_ds, m_no_base, ()) != build_cv_signature(train_ds, m_with_base, ())

    # Le hachage des colonnes de model.features et des indicateurs flg_* invalide le cache si les données changent
    capped_ds = DriverAgeCapper(18, 80).fit(train_ds).transform_dataset(train_ds)
    assert build_cv_signature(train_ds, m_off, ()) != build_cv_signature(capped_ds, m_off, ())

    # Délégation à cross_validate_model lorsque strategy != "stratified_kfold"
    rep_temp = cached_cross_validate(
        BaselineExposureFrequencyModel(phase1),
        train_ds,
        cache_dir=tmp_path,
        model_key="base_temp",
        n_splits=2,
        strategy="forward_temporal",
    )
    assert rep_temp._rep_ok()
    assert rep_temp.strategy == "forward_temporal"


def test_oof_deviance_by_year_and_calibration_table(train_ds: PolicyDataset):
    """Vérifie oof_deviance_by_year et oof_calibration_table ainsi que l'alignement des plis OOF."""
    recs = list(train_ds)
    recs[0] = dataclasses.replace(recs[0], outcome=ClaimOutcome(claim_number=1, claim_amount=500.0))
    ds_two_claims = PolicyDataset(recs)
    model = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE)
    oof, fids = out_of_fold_predictions(model, ds_two_claims, n_splits=2, random_state=42)
    assert oof.shape == (ds_two_claims.size(),) and fids.shape == (ds_two_claims.size(),)

    by_yr = oof_deviance_by_year(ds_two_claims, oof)
    assert set(by_yr.keys()) == {2021, 2024}
    assert all(isinstance(v, float) and v >= 0.0 for v in by_yr.values())

    cal_tbl = oof_calibration_table(ds_two_claims, oof, n_bins=2)
    assert list(cal_tbl.columns) == [
        "bin",
        "n_policies",
        "exposure",
        "observed_claims",
        "expected_claims",
        "observed_frequency",
        "expected_frequency",
        "oe_ratio",
    ]
    assert cal_tbl.iloc[-1]["bin"] == "Total"
    assert int(cal_tbl.iloc[-1]["n_policies"]) == ds_two_claims.size()
    assert math.isclose(
        float(cal_tbl.iloc[-1]["observed_claims"]),
        float(ds_two_claims.column_array("claim_number").sum()),
        rel_tol=1e-12,
    )


def test_gam_phase1_active_features_alpha_and_aicc(train_ds: PolicyDataset):
    """Vérifie l'instanciation du GAM en Phase 1, _with_active_features, alpha==0.0 et aicc."""
    gam_p1 = PoissonGAMFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE)
    assert gam_p1._rep_ok()
    assert tuple(t.feature for t in gam_p1.smooth_terms) == ("driv_m_age", "veh_age")

    with pytest.raises(ValueError):
        PoissonGAMFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, alpha=0.1)

    gam_custom = PoissonGAMFrequencyModel(
        ModelingPhase.PHASE_2_CONTRACT_HISTORY,
        features=("driv_m_age", "veh_age", "veh_years_claim_free"),
        smooth_terms=(SmoothTerm("driv_m_age"), SmoothTerm("veh_years_claim_free")),
        log10_lambdas=(1.0, 2.0),
    )
    pruned = gam_custom._with_active_features(("driv_m_age", "veh_age"))
    assert pruned._rep_ok()
    assert tuple(t.feature for t in pruned.smooth_terms) == ("driv_m_age",)
    assert pruned._log10_lambdas == (1.0,)

    # Ajustement sur un jeu élargi pour vérifier aicc dans diagnostics_summary
    records = [
        dataclasses.replace(
            train_ds[i % train_ds.size()],
            policy_id=80_000 + i,
            driver=DriverProfile(driv_m_age=20 + (i % 50), driv_y_age=None, driv_y_add_flg=False),
            outcome=ClaimOutcome(claim_number=1 if i % 5 == 0 else 0, claim_amount=500.0 if i % 5 == 0 else 0.0),
        )
        for i in range(40)
    ]
    big_ds = PolicyDataset(records)
    fitted_gam = gam_p1.fit(big_ds)
    diag = fitted_gam.diagnostics_summary()
    assert "aicc" in diag and math.isfinite(diag["aicc"])


def test_baseline_with_base_model_and_tree_nn_hardening(train_ds: PolicyDataset):
    """Vérifie base_model sur BaselineExposureFrequencyModel, category_labels NaN, RF n_jobs=bool et NN diagnostics."""
    p1 = ModelingPhase.PHASE_1_DRIVER_VEHICLE
    p2 = ModelingPhase.PHASE_2_CONTRACT_HISTORY
    base_m = BaselineExposureFrequencyModel(p1).fit(train_ds)
    seq_base = BaselineExposureFrequencyModel(p2, base_model=base_m).fit(train_ds)
    assert seq_base.is_fitted and seq_base._rep_ok()
    seq_preds = seq_base.predict(train_ds)
    assert math.isclose(float(seq_preds.sum()), float(train_ds.column_array("claim_number").sum()), rel_tol=1e-12)

    # Protection de mean_poisson_deviance contre mu == 0 et category_labels contre NaN numérique
    assert math.isfinite(mean_poisson_deviance(np.array([1.0, 0.0]), np.array([0.0, 0.0])))
    ds_nan_cat = train_ds._with_col_overrides({"geo_postcode_2digits": np.array([60.0, np.nan, 45.0, 10.0])})
    lbls = category_labels(ds_nan_cat, "geo_postcode_2digits")
    assert list(lbls) == ["60", "Missing", "45", "10"]

    with pytest.raises(ValueError):
        RandomForestFrequencyModel(p1, n_jobs=True)  # type: ignore[arg-type]

    nn = NeuralNetFrequencyModel(
        p1,
        hidden_layers=(3,),
        max_epochs=3,
        batch_size=2,
        validation_fraction=0.25,
        random_state=42,
    ).fit(train_ds)
    nn_diag = nn.diagnostics_summary()
    assert set(nn_diag.keys()) == {
        "n_weights",
        "train_mean_deviance",
        "balance_factor",
        "best_epochs",
        "validation_mean_deviances",
    }
    assert nn_diag["n_weights"] > 0 and len(nn_diag["best_epochs"]) == 1


def test_glm_category_groups_numeric_bins_and_penalized_intercept(train_ds: PolicyDataset):
    """Vérifie flg_driv_y_age, category_groups, numeric_bins, compare_nested delta_df<=0 et intercept non pénalisé."""
    # Ajout d'un jeune conducteur < 18 ans pour rendre flg_driv_y_age non dégénéré après DriverAgeCapper
    rec_y16 = dataclasses.replace(
        train_ds[3],
        policy_id=777_123,
        driver=DriverProfile(driv_m_age=45, driv_y_age=16, driv_y_add_flg=True),
    )
    ds_y = DriverAgeCapper(18, 80).fit(train_ds).transform_dataset(PolicyDataset([*train_ds, rec_y16]))
    glm_y = PoissonGLMFrequencyModel(
        ModelingPhase.PHASE_1_DRIVER_VEHICLE,
        features=("driv_m_age", "flg_driv_y_age"),
        include_risk_year=False,
    ).fit(ds_y)
    assert "flg_driv_y_age" in (glm_y.coefficients or {})

    # Pénalité L2 (alpha > 0) : pen_diag[0] = 0.0 préserve l'équilibre exact avant même balance_factor
    glm_l2 = PoissonGLMFrequencyModel(
        ModelingPhase.PHASE_1_DRIVER_VEHICLE,
        features=("driv_m_age", "veh_power"),
        alpha=1.0,
        include_risk_year=False,
    ).fit(train_ds)
    assert math.isclose(glm_l2.diagnostics_summary()["balance_factor"], 1.0, rel_tol=1e-5)

    # compare_nested lève ValueError si delta_df <= 0
    with pytest.raises(ValueError, match="delta_df"):
        glm_l2.compare_nested(glm_l2)

    # GLM réduit avec numeric_bins (4 tranches d'âge) et category_groups (3 régions + 3 carburants)
    fuel_groups = {"gasoil": "gasoil", "petrol": "petrol", "hybrid": "other", "electricity": "other"}
    glm_binned = PoissonGLMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        features=("driv_m_age", "veh_power", "veh_fuel", "geo_postcode_2digits"),
        include_risk_year=False,
        category_groups={"geo_postcode_2digits": _BELGIAN_REGION_GROUPS, "veh_fuel": fuel_groups},
        numeric_bins={"driv_m_age": _BI_AGE_BINS},
    )
    assert glm_binned._rep_ok()
    fitted_binned = glm_binned.fit(train_ds)
    assert fitted_binned.is_fitted and fitted_binned._rep_ok()
    preds = fitted_binned.predict(train_ds)
    assert np.all(preds > 0.0) and math.isclose(float(preds.sum()), float(train_ds.column_array("claim_number").sum()), rel_tol=1e-6)


@pytest.mark.skipif(not DATA.exists(), reason="Data/sample_auto_ulb.csv non disponible")
def test_bi_peril_reduced_glm_oof_isolation_and_region_mapping(tmp_path: Path, full_dataset: PolicyDataset):
    """Vérifie sur la base complète : concordance 100 % code postal -> région, PolicyDataset.for_peril('bi')
    (229 sinistrés BI sur train, NaN sur game), GLM BI réduit (4 tranches d'âge + 3 régions + veh_power),
    non-collision du cache OOF entre MD et BI, et CV 5 plis stratifiée sur claim_nb_tpl_bi.
    """
    region_fr_to_short = {
        "Région de Bruxelles-Capitale": "Bruxelles",
        "Région wallonne": "Wallonie",
        "Région flamande": "Flandre",
    }
    with DATA.open("r", encoding="utf-8", newline="") as fh:
        raw_reader = csv.reader(fh, delimiter=",")
        cols = next(raw_reader)
        idx_pc = cols.index("geo_postcode_2digits")
        idx_reg = cols.index("geo_region_fr")
        for row in raw_reader:
            pc_raw = int(row[idx_pc])
            pc2 = str(pc_raw // 100 if pc_raw >= 1000 else pc_raw)
            assert _BELGIAN_REGION_GROUPS[pc2] == region_fr_to_short[row[idx_reg]]

    full_ds = full_dataset
    train_md, game_md = full_ds.split_by_purpose()
    train_bi, game_bi = full_ds.for_peril("bi").split_by_purpose()

    assert train_bi._rep_ok() and game_bi._rep_ok()
    assert train_bi.filter_positive_claims().size() == 229
    assert bool(np.all(np.isnan(game_bi.column_array("claim_number"))))
    assert bool(np.all(np.isnan(game_bi.column_array("claim_amount"))))

    glm_bi_reduced = PoissonGLMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        features=("driv_m_age", "veh_power", "geo_postcode_2digits"),
        include_risk_year=True,
        category_groups={"geo_postcode_2digits": _BELGIAN_REGION_GROUPS},
        numeric_bins={"driv_m_age": _BI_AGE_BINS},
    )
    assert glm_bi_reduced._rep_ok()

    # Non-collision du cache OOF entre MD et BI pour un même modèle et les mêmes polices
    sig_md = build_cv_signature(train_md, glm_bi_reduced, ())
    sig_bi = build_cv_signature(train_bi, glm_bi_reduced, ())
    assert sig_md != sig_bi

    fitted_bi = glm_bi_reduced.fit(train_bi)
    assert fitted_bi.is_fitted and fitted_bi._rep_ok()
    diag_bi = fitted_bi.diagnostics_summary()
    assert diag_bi["base_levels"]["driv_m_age"] == "30-50"
    assert diag_bi["base_levels"]["geo_postcode_2digits"] in {"Wallonie", "Flandre"}
    terms_bi = set((fitted_bi.coefficients or {}).keys())
    assert {
        "Intercept",
        "driv_m_age[T.<30]",
        "driv_m_age[T.50-60]",
        "driv_m_age[T.60+]",
        "veh_power",
    } <= terms_bi

    # Validation croisée 5 plis stratifiée sur claim_nb_tpl_bi et cache OOF
    cv_bi, oof_bi, fids_bi = cached_cross_validate_with_oof(
        glm_bi_reduced,
        train_bi,
        cache_dir=tmp_path,
        model_key="GLM_BI_REDUCED",
        n_splits=5,
        random_state=42,
    )
    assert cv_bi._rep_ok() and len(cv_bi.fold_scores) == 5
    assert oof_bi.shape == (train_bi.size(),) and np.all(oof_bi > 0.0)
    # Vérifie que les 229 polices sinistrées BI sont réparties équitablement entre les 5 plis
    bi_pos = train_bi.column_array("claim_number") > 0.0
    pos_per_fold = [int(np.sum(bi_pos & (fids_bi == k))) for k in range(5)]
    assert sum(pos_per_fold) == 229
    assert max(pos_per_fold) - min(pos_per_fold) <= 2


def test_baseline_severity_offset_and_value_ratio(train_ds: PolicyDataset):
    """Vérifie BaselineMeanSeverityModel avec model_value_ratio=True et base_model."""
    recs = list(train_ds)
    recs[0] = dataclasses.replace(recs[0], outcome=ClaimOutcome(claim_number=2, claim_amount=3000.0))
    sev_ds = PolicyDataset(recs)
    pos = sev_ds.filter_positive_claims()
    total_cost = float(pos.column_array("claim_amount").sum())

    base_abs = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE).fit(sev_ds)
    ratio_only = BaselineMeanSeverityModel(ModelingPhase.PHASE_2_CONTRACT_HISTORY, model_value_ratio=True).fit(sev_ds)
    assert ratio_only._rep_ok()
    pred_ratio = ratio_only.predict(pos)
    expected_r = total_cost / float((pos.column_array("claim_number") * pos.column_array("veh_value")).sum())
    assert math.isclose(ratio_only.severity_bar, expected_r, rel_tol=1e-12)
    np.testing.assert_allclose(pred_ratio, expected_r * pos.column_array("veh_value"), rtol=1e-12)
    assert math.isclose(float((pos.column_array("claim_number") * pred_ratio).sum()), total_cost, rel_tol=1e-12)

    seq_abs = BaselineMeanSeverityModel(ModelingPhase.PHASE_2_CONTRACT_HISTORY, base_model=base_abs).fit(sev_ds)
    assert seq_abs._rep_ok()
    assert math.isclose(float((pos.column_array("claim_number") * seq_abs.predict(pos)).sum()), total_cost, rel_tol=1e-12)

    seq_ratio = BaselineMeanSeverityModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        base_model=base_abs,
        model_value_ratio=True,
    ).fit(sev_ds)
    assert seq_ratio._rep_ok()
    assert math.isclose(float((pos.column_array("claim_number") * seq_ratio.predict(pos)).sum()), total_cost, rel_tol=1e-12)


def test_oof_cache_base_model_invalidation_and_cache_dir_resolution(train_ds: PolicyDataset, tmp_path: Path):
    """Vérifie l'invalidation du cache quand base_model change et la résolution robuste de .cache_oof."""
    phase1 = ModelingPhase.PHASE_1_DRIVER_VEHICLE
    phase2 = ModelingPhase.PHASE_2_CONTRACT_HISTORY

    recs_b = list(train_ds)
    recs_b[0] = dataclasses.replace(recs_b[0], outcome=ClaimOutcome(claim_number=3, claim_amount=1500.0))
    train_b = PolicyDataset(recs_b)

    base_a = BaselineExposureFrequencyModel(phase1).fit(train_ds)
    base_b = BaselineExposureFrequencyModel(phase1).fit(train_b)
    assert base_a.training_years == base_b.training_years
    assert repr(base_a) == repr(base_b)

    m_a = PoissonGLMFrequencyModel(phase2, features=("cont_seniority",), base_model=base_a)
    m_b = PoissonGLMFrequencyModel(phase2, features=("cont_seniority",), base_model=base_b)
    assert build_cv_signature(train_ds, m_a, ()) != build_cv_signature(train_ds, m_b, ())

    out_root = tmp_path / "outputs"
    sub_rf = out_root / "frequence_rf"
    nested = out_root / "sub" / "frequence_rf"
    sub_rf.mkdir(parents=True)
    nested.mkdir(parents=True)
    expected_cache = out_root / ".cache_oof"
    assert resolve_oof_cache_dir(out_root) == expected_cache
    assert resolve_oof_cache_dir(sub_rf) == expected_cache
    assert resolve_oof_cache_dir(nested) == expected_cache
    assert resolve_oof_cache_dir(tmp_path / "frequence_rf") == tmp_path / ".cache_oof"


def test_gam_by_validation_bins_conflict_and_glm_rank_alpha_warning(train_ds: PolicyDataset):
    """Vérifie le contrôle by=/numeric_bins sur GAM ainsi que alpha<1e-5 et le rang déficient du GLM."""
    phase3 = ModelingPhase.PHASE_3_GEOGRAPHIC
    with pytest.raises(ValueError):
        PoissonGAMFrequencyModel(phase3, smooth_terms=(SmoothTerm("driv_m_age", by="unknown_col"),))
    with pytest.raises(ValueError):
        PoissonGAMFrequencyModel(
            phase3,
            features=("driv_m_age", "veh_fuel"),
            smooth_terms=(SmoothTerm("driv_m_age", by="veh_age"),),
        )
    with pytest.raises(ValueError):
        PoissonGAMFrequencyModel(
            phase3,
            features=("driv_m_age", "veh_age"),
            smooth_terms=(SmoothTerm("driv_m_age"),),
            numeric_bins={"driv_m_age": _BI_AGE_BINS},
        )

    # Le terme s(driv_m_age, by=flg_driv_m_age) reste conservé même sans flg_driv_m_age dans features
    recs_gam = [
        dataclasses.replace(
            train_ds[i % train_ds.size()],
            policy_id=90_000 + i,
            driver=DriverProfile(driv_m_age=17 if i % 4 == 0 else 25 + (i % 45), driv_y_age=None, driv_y_add_flg=False),
            vehicle=dataclasses.replace(train_ds[i % train_ds.size()].vehicle, veh_age=1 + (i % 15), veh_years_claim_free=None),
            outcome=ClaimOutcome(claim_number=1 if i % 6 == 0 else 0, claim_amount=500.0 if i % 6 == 0 else 0.0),
        )
        for i in range(48)
    ]
    ds_gam = DriverAgeCapper(18, 80).fit(PolicyDataset(recs_gam)).transform_dataset(PolicyDataset(recs_gam))
    gam_by = PoissonGAMFrequencyModel(
        phase3,
        features=("driv_m_age", "veh_age", "veh_years_claim_free"),
        smooth_terms=(SmoothTerm("driv_m_age", by="flg_driv_m_age"), SmoothTerm("veh_age")),
        include_risk_year=False,
    ).fit(ds_gam)
    assert "s(driv_m_age, by=flg_driv_m_age)" in set(gam_by.smooth_summary()["term"])

    # alpha < 1e-5 conservé sans relèvement silencieux
    glm_tiny = PoissonGLMFrequencyModel(
        phase3, features=("driv_m_age", "veh_age"), alpha=1e-7, include_risk_year=False,
    ).fit(ds_gam)
    glm_1e5 = PoissonGLMFrequencyModel(
        phase3, features=("driv_m_age", "veh_age"), alpha=1e-5, include_risk_year=False,
    ).fit(ds_gam)
    assert glm_tiny._rep_ok() and glm_1e5._rep_ok()
    assert not math.isclose(
        glm_tiny.coefficients["driv_m_age"],
        glm_1e5.coefficients["driv_m_age"],
        rel_tol=1e-11,
        abs_tol=0.0,
    )

    # Colinéarité exacte (veh_type == 'van' <=> veh_use == 'professional') -> avertissement + df ajusté
    recs_collinear = [
        dataclasses.replace(
            ds_gam[i],
            vehicle=dataclasses.replace(
                ds_gam[i].vehicle,
                veh_type="van" if i % 2 == 0 else "car",
                veh_use="professional" if i % 2 == 0 else "personal",
            ),
        )
        for i in range(ds_gam.size())
    ]
    ds_col = PolicyDataset(recs_collinear)
    glm_col = PoissonGLMFrequencyModel(
        phase3,
        features=("driv_m_age", "veh_type", "veh_use"),
        include_risk_year=False,
        min_category_exposure=0.0,
    )
    with pytest.warns(RuntimeWarning, match="rang déficient"):
        fitted_col = glm_col.fit(ds_col)
    diag_col = fitted_col.diagnostics_summary()
    assert diag_col["solver_used"] == "penalized_irls_fallback"
    assert diag_col["df_model"] < diag_col["n_params"] - 1


def test_verify_architecture_ensure_splits_with_bi_outcomes(train_ds: PolicyDataset):
    """Vérifie que ensure_train_and_game_splits annule aussi outcome_bi sur les polices game synthétiques."""
    import scripts.verify_architecture as va

    tr, ga = va.ensure_train_and_game_splits(train_ds)
    assert tr._rep_ok() and ga._rep_ok()
    assert ga.size() >= 1
    assert all(r.purpose == "game" and r.outcome is None and r.outcome_bi is None for r in ga)
