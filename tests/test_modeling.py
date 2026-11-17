"""Tests unitaires pour le module ``actuarial_pricing.modeling`` et ses
sous-packages ``frequency/`` et ``severity/``."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from actuarial_pricing.domain import (
    ClaimOutcome,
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
    PoissonGLMFrequencyModel,
    RandomForestFrequencyModel,
    RandomForestSeverityModel,
    SeverityModel,
    cross_validate_model,
    cumulative_phase_features,
    evaluate_temporal_stability,
    frequency,
    severity,
)
from actuarial_pricing.preprocessing import (
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
)
from tests.test_domain import TEXT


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


# ------------------------------------- Squelettes des 8 modèles non implémentés --
@pytest.mark.parametrize(
    "cls",
    [
        GammaGLMSeverityModel,
        GAMSeverityModel,
        RandomForestFrequencyModel,
        RandomForestSeverityModel,
        GBMFrequencyModel,
        GBMSeverityModel,
        NeuralNetFrequencyModel,
        NeuralNetSeverityModel,
    ],
)
def test_skeleton_families_validation_and_not_implemented(cls, train_ds: PolicyDataset):
    """Vérifie que les 9 squelettes restants valident leurs hyperparamètres,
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
        vehicle=dataclasses.replace(train_ds[0].vehicle, veh_make="byd"),
    )
    rec_unseen = dataclasses.replace(
        train_ds[1],
        policy_id=999902,
        purpose="game",
        outcome=None,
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
        RandomForestFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, criterion="invalid")
    with pytest.raises(ValueError):
        RandomForestSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, max_features=0.0)
    with pytest.raises(ValueError):
        GBMFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, learning_rate=0.0)
    with pytest.raises(ValueError):
        GBMSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, num_leaves=1)
    with pytest.raises(ValueError):
        NeuralNetFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE, activation="sigmoid")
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

    stab = evaluate_temporal_stability(model, train_ds, transformers=(capper, harmonizer, imputer))
    assert set(stab.keys()) == {2021, 2024}
    assert all(v >= 0.0 and math.isfinite(v) for v in stab.values())

    with pytest.raises(EmptyDatasetError):
        cross_validate_model(model, PolicyDataset())
    with pytest.raises(EmptyDatasetError):
        evaluate_temporal_stability(model, PolicyDataset())
    with pytest.raises(ValueError):
        cross_validate_model(model, train_ds, n_splits=1)
