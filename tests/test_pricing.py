"""Tests unitaires pour le moteur de tarification technique."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from actuarial_pricing.domain import (
    EmptyDatasetError,
    ModelingPhase,
    PolicyDataset,
    UnfittedModelError,
)
from actuarial_pricing.modeling import (
    BaselineExposureFrequencyModel,
    BaselineMeanSeverityModel,
)
from actuarial_pricing.pricing import TechnicalTariffEngine
from tests.test_domain import TEXT


@pytest.fixture()
def ds() -> PolicyDataset:
    return PolicyDataset.from_csv_text(TEXT)


@pytest.fixture()
def train_ds(ds: PolicyDataset) -> PolicyDataset:
    train, _ = ds.split_by_purpose()
    return train


@pytest.fixture()
def fitted_models(train_ds: PolicyDataset):
    phase = ModelingPhase.PHASE_1_DRIVER_VEHICLE
    freq_model = BaselineExposureFrequencyModel(phase).fit(train_ds)
    sev_model = BaselineMeanSeverityModel(phase).fit(train_ds)
    return freq_model, sev_model


def test_tariff_engine_construction_and_rep_ok(fitted_models):
    freq_model, sev_model = fitted_models
    engine = TechnicalTariffEngine(
        freq_model=freq_model,
        sev_model=sev_model,
        calibration_factor=1.0,
    )
    assert engine._rep_ok()
    assert engine.calibration_factor == 1.0
    assert engine.propensity_model is None and engine.excess_sev_model is None

    with pytest.raises(dataclasses.FrozenInstanceError):
        engine.calibration_factor = 2.0  # type: ignore[misc]


def test_tariff_engine_validation_errors(fitted_models):
    freq_model, sev_model = fitted_models
    phase = ModelingPhase.PHASE_1_DRIVER_VEHICLE

    # Modèle non entraîné rejeté
    unfitted_freq = BaselineExposureFrequencyModel(phase)
    with pytest.raises((UnfittedModelError, ValueError)):
        TechnicalTariffEngine(freq_model=unfitted_freq, sev_model=sev_model)

    # Mauvais type de modèle rejeté
    with pytest.raises(TypeError):
        TechnicalTariffEngine(freq_model=sev_model, sev_model=sev_model)  # type: ignore[arg-type]

    # Combinaison asymétrique propensity_model / excess_sev_model rejetée
    with pytest.raises(ValueError, match="propensity_model and excess_sev_model"):
        TechnicalTariffEngine(
            freq_model=freq_model,
            sev_model=sev_model,
            propensity_model=freq_model,
            excess_sev_model=None,
        )
    with pytest.raises(ValueError, match="propensity_model and excess_sev_model"):
        TechnicalTariffEngine(
            freq_model=freq_model,
            sev_model=sev_model,
            propensity_model=None,
            excess_sev_model=sev_model,
        )

    # Facteur de calibration invalide rejeté
    for bad_factor in (0.0, -1.5, math.nan, math.inf, True):
        with pytest.raises(ValueError):
            TechnicalTariffEngine(
                freq_model=freq_model,
                sev_model=sev_model,
                calibration_factor=bad_factor,  # type: ignore[arg-type]
            )


def test_tariff_engine_predictions_and_excess_layer(ds: PolicyDataset, train_ds: PolicyDataset, fitted_models):
    freq_model, sev_model = fitted_models
    engine = TechnicalTariffEngine(
        freq_model=freq_model,
        sev_model=sev_model,
        calibration_factor=1.0,
    )

    with pytest.raises(EmptyDatasetError):
        engine.predict_technical_premium(PolicyDataset())

    freq_preds = engine.predict_frequency(ds)
    sev_preds = engine.predict_severity(ds)
    tech_prem = engine.predict_technical_premium(ds)

    np.testing.assert_allclose(freq_preds, freq_model.predict(ds))
    np.testing.assert_allclose(sev_preds, sev_model.predict(ds))
    np.testing.assert_allclose(tech_prem, freq_preds * sev_preds)

    # Équilibre global sur l'échantillon d'entraînement lorsque calibration_factor == 1.0
    train_tech = engine.predict_technical_premium(train_ds)
    observed_total = train_ds.column_array("claim_amount")
    assert math.isclose(float(train_tech.sum()), float(observed_total.sum()), rel_tol=1e-12)

    # Avec modèles de dépassement de seuil pour les grands sinistres
    spliced_engine = TechnicalTariffEngine(
        freq_model=freq_model,
        sev_model=sev_model,
        propensity_model=freq_model,
        excess_sev_model=sev_model,
        calibration_factor=1.2,
    )
    assert spliced_engine._rep_ok()
    expected_spliced_sev = sev_model.predict(ds) + freq_model.predict(ds) * sev_model.predict(ds)
    np.testing.assert_allclose(spliced_engine.predict_severity(ds), expected_spliced_sev)
    np.testing.assert_allclose(
        spliced_engine.predict_technical_premium(ds),
        1.2 * (freq_preds * expected_spliced_sev),
    )


def test_with_recalibrated_factor(ds: PolicyDataset, fitted_models):
    freq_model, sev_model = fitted_models
    engine = TechnicalTariffEngine(freq_model=freq_model, sev_model=sev_model)
    recalibrated = engine.with_recalibrated_factor(1.15)

    assert recalibrated is not engine
    assert engine.calibration_factor == 1.0
    assert recalibrated.calibration_factor == 1.15
    assert recalibrated._rep_ok()
    np.testing.assert_allclose(
        recalibrated.predict_technical_premium(ds),
        1.15 * engine.predict_technical_premium(ds),
    )

    with pytest.raises(ValueError):
        engine.with_recalibrated_factor(0.0)
