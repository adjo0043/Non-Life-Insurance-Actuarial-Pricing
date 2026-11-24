"""Tests de la forêt aléatoire de Poisson pour la fréquence."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.domain.policy import PolicyRecord
from actuarial_pricing.domain.primitives import ClaimOutcome, DriverProfile, VehicleSpec
from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel, _bootstrap_counts
from actuarial_pricing.modeling.validation import cross_validate_model

PHASE = ModelingPhase.PHASE_3_GEOGRAPHIC
FEATURES = ("driv_m_age", "driv_y_add_flg", "driv_y_age", "veh_age", "veh_fuel", "cont_seniority", "geo_postcode_2digits")


def _record(i: int, rng: np.random.Generator, *, purpose: str = "train", year: int = 2023, postcode: int = 10) -> PolicyRecord:
    """Construit une police simulée."""
    age = int(rng.integers(18, 81))
    second = bool(rng.random() < 0.2)
    exposure = float(rng.uniform(0.1, 1.0))
    lam = 0.08 * (1.6 if age < 25 else 1.0) * (1.4 if postcode == 10 else 1.0)
    n = int(rng.poisson(exposure * lam)) if purpose == "train" else 0
    return PolicyRecord(
        policy_id=i,
        purpose=purpose,
        admi_risk_year=year,
        admi_risk_exposure=exposure,
        cont_seniority=int(rng.integers(0, 20)),
        vehicle=VehicleSpec(veh_age=int(rng.integers(0, 20)), veh_power=80.0, veh_value=20000.0, veh_weight=1300.0, veh_seats=5, veh_fuel=str(rng.choice(["gasoil", "petrol"])), veh_make="volkswagen", veh_type="car", veh_use="personal", veh_years_claim_free=None),
        driver=DriverProfile(driv_m_age=age, driv_y_age=int(rng.integers(18, 30)) if second else None, driv_y_add_flg=second),
        geo_postcode_2digits=postcode,
        outcome=ClaimOutcome(claim_number=n, claim_amount=1000.0 * n) if purpose == "train" else None,
    )


@pytest.fixture(scope="module")
def train() -> PolicyDataset:
    """Échantillon simulé de 3 000 polices sur deux exercices et trois zones."""
    rng = np.random.default_rng(1)
    return PolicyDataset([_record(i + 1, rng, year=2023 + i % 2, postcode=(10, 50, 90)[i % 3]) for i in range(3000)])


@pytest.fixture(scope="module")
def fitted(train: PolicyDataset) -> PoissonRandomForestFrequencyModel:
    """Forêt ajustée sur l'échantillon simulé."""
    model = PoissonRandomForestFrequencyModel(PHASE, FEATURES, n_estimators=30, max_features=3, min_samples_leaf=100, random_state=0, n_jobs=1)
    return model.fit(train)


def test_weighted_frequency_deviance_equals_offset_deviance() -> None:
    """La déviance pondérée de la fréquence vaut la déviance du nombre avec offset."""
    rng = np.random.default_rng(0)
    e = rng.uniform(0.05, 1.0, 500)
    y = rng.poisson(0.3 * e).astype(float)
    c = rng.uniform(0.1, 0.5, 500)
    f = y / e
    with np.errstate(divide="ignore", invalid="ignore"):
        weighted = np.sum(e * (np.where(f > 0, f * np.log(f / c), 0.0) - (f - c)))
        offset = np.sum(np.where(y > 0, y * np.log(y / (e * c)), 0.0) - (y - e * c))
    assert weighted == pytest.approx(offset, rel=1e-12)


def test_bootstrap_is_uniform_over_policies(train: PolicyDataset, fitted: PoissonRandomForestFrequencyModel) -> None:
    """Chaque police a la même chance d'être hors sac, quelle que soit son exposition."""
    expo = train.column_array("admi_risk_exposure")
    oob = np.mean([_bootstrap_counts(int(s), train.size()) == 0 for s in fitted._backend["seeds"]], axis=0)
    assert oob.mean() == pytest.approx(np.exp(-1.0), abs=0.01)
    assert oob[expo < 0.3].mean() == pytest.approx(oob[expo > 0.8].mean(), abs=0.02)


def test_fit_returns_new_balanced_model(train: PolicyDataset, fitted: PoissonRandomForestFrequencyModel) -> None:
    """L'ajustement renvoie une nouvelle instance dont les prédictions respectent l'équilibre global."""
    preds = fitted.predict(train)
    assert fitted.is_fitted and preds.shape == (train.size(),) and np.all(preds > 0.0)
    assert preds.sum() == pytest.approx(train.column_array("claim_number").sum(), rel=1e-10)
    assert np.isfinite(fitted._backend["oob_mean_deviance"])


def test_prediction_is_proportional_to_exposure(train: PolicyDataset, fitted: PoissonRandomForestFrequencyModel) -> None:
    """L'exposition multiplie la fréquence annuelle prédite."""
    full = fitted.predict(train.with_exposure(1.0))
    half = fitted.predict(train.with_exposure(0.5))
    np.testing.assert_allclose(full, 2.0 * half, rtol=1e-12)
    np.testing.assert_allclose(fitted.predict_annual_frequency(train), full, rtol=1e-12)


def test_model_is_immutable(fitted: PoissonRandomForestFrequencyModel) -> None:
    """Le modèle ajusté ne peut pas être modifié."""
    with pytest.raises(AttributeError):
        fitted._n_estimators = 5


def test_unfitted_model_cannot_predict(train: PolicyDataset) -> None:
    """Un modèle non ajusté refuse de prédire."""
    with pytest.raises(UnfittedModelError):
        PoissonRandomForestFrequencyModel(PHASE, FEATURES).predict(train)


@pytest.mark.parametrize("kwargs", [{"n_estimators": 0}, {"max_features": 0}, {"min_samples_leaf": 0}, {"n_jobs": 0}, {"random_state": -1}, {"compute_oob": 1}])
def test_invalid_hyperparameters_are_rejected(kwargs: dict) -> None:
    """Un hyperparamètre hors bornes est refusé."""
    with pytest.raises(ValueError):
        PoissonRandomForestFrequencyModel(PHASE, FEATURES, **kwargs)


def test_unseen_postcode_and_game_year(train: PolicyDataset, fitted: PoissonRandomForestFrequencyModel) -> None:
    """Une zone inconnue est prédite et une police game est projetée sur l'exercice de référence."""
    rng = np.random.default_rng(5)
    rec = _record(10_001, rng, purpose="game", year=2021, postcode=33)
    other = dataclasses.replace(rec, policy_id=10_002, admi_risk_year=2024)
    preds = fitted.predict(PolicyDataset([rec, other]))
    assert np.all(np.isfinite(preds)) and preds[0] == pytest.approx(preds[1], rel=1e-12)


def test_oob_tools_need_training_sample(train: PolicyDataset, fitted: PoissonRandomForestFrequencyModel) -> None:
    """L'importance et la trajectoire hors sac exigent l'échantillon d'ajustement."""
    imp = fitted.permutation_importance(train)
    path = fitted.oob_deviance_path(train)
    assert set(imp["feature"]) == set(fitted.feature_names) and len(path) == 30
    assert path["oob_mean_deviance"].iloc[-1] == pytest.approx(fitted._backend["oob_mean_deviance"], rel=1e-6)
    with pytest.raises(ValueError):
        fitted.permutation_importance(train.subset_by_indices(range(100)))


def test_partial_dependence_and_cross_validation(train: PolicyDataset, fitted: PoissonRandomForestFrequencyModel) -> None:
    """La dépendance partielle et la validation croisée s'exécutent."""
    pdp = fitted.partial_dependence(train, "geo_postcode_2digits")
    assert list(pdp["value"]) == ["10", "50", "90"] and np.all(pdp["annual_frequency"] > 0.0)
    model = PoissonRandomForestFrequencyModel(PHASE, FEATURES, n_estimators=10, min_samples_leaf=200, compute_oob=False, random_state=0, n_jobs=1)
    report = cross_validate_model(model, train, n_splits=3)
    assert len(report.fold_scores) == 3 and report.mean_score > 0.0