"""Tests du GAM de Poisson pour la fréquence."""

from __future__ import annotations

import numpy as np
import pytest

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel, SmoothTerm
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel

HEADER = (
    "admi_risk_year;admi_risk_exposure;veh_years_claim_free;claim_nb_tpl_md;claim_nb_tpl_bi;"
    "claim_amt_cut_tpl_md;claim_amt_cut_tpl_bi;veh_age;veh_power;veh_value;veh_weight;cont_seniority;"
    "driv_m_age;driv_y_age;driv_y_add_flg;veh_fuel;veh_make;veh_seats;veh_type;veh_use;"
    "geo_postcode_2digits;id;purpose;geo_postcode_lng;geo_postcode_lat;geo_region_fr;geo_province_fr;geo_munty_fr"
)
FEATURES = ("driv_m_age", "veh_age")
PHASE = ModelingPhase.PHASE_1_DRIVER_VEHICLE


@pytest.fixture(scope="module")
def train_ds() -> PolicyDataset:
    """Crée 6 000 polices avec un effet d'âge en baignoire et un effet linéaire de l'âge du véhicule."""
    rng = np.random.default_rng(11)
    lines = [HEADER]
    for i in range(6000):
        e = float(rng.uniform(0.2, 0.9993))
        age = int(rng.integers(18, 81))
        vage = int(rng.integers(0, 20))
        lam = 0.06 * np.exp(1.2 * ((age - 50) / 30) ** 2 + 0.02 * vage)
        n = int(rng.random() < min(0.95, lam * e))
        lines.append(
            f"2024;{e:.8f};5;{n};0;{'1500.00' if n else '0'};0;{vage};90;20000;1400;3;{age};NA;0;gasoil;ford;5;"
            f"car;personal;6000;{i + 1};train;444.860.264;5.041.627.584;Région wallonne;Hainaut;Charleroi"
        )
    train, _ = PolicyDataset.from_csv_text("\n".join(lines)).split_by_purpose()
    return train


def _gam(**kw) -> PoissonGAMFrequencyModel:
    """Construit un GAM à deux termes lisses sur les données de test."""
    return PoissonGAMFrequencyModel(
        PHASE, features=FEATURES, include_risk_year=False,
        smooth_terms=(SmoothTerm("driv_m_age"), SmoothTerm("veh_age")), **kw,
    )


def _glm() -> PoissonGLMFrequencyModel:
    """Construit le GLM linéaire correspondant."""
    return PoissonGLMFrequencyModel(PHASE, features=FEATURES, include_risk_year=False)


def test_infinite_smoothing_recovers_the_glm(train_ds: PolicyDataset) -> None:
    """Un lissage infini redonne exactement le GLM linéaire."""
    gam = _gam(log10_lambdas=(10.0, 10.0)).fit(train_ds)
    glm = _glm().fit(train_ds)
    np.testing.assert_allclose(gam.predict(train_ds), glm.predict(train_ds), rtol=1e-5)
    assert gam._backend["deviance"] == pytest.approx(glm._backend["deviance"], rel=1e-6)


def test_balance_property_and_convergence(train_ds: PolicyDataset) -> None:
    """Le GAM converge et respecte l'équilibre global."""
    gam = _gam().fit(train_ds)
    assert gam._backend["converged"]
    assert gam.predict(train_ds).sum() == pytest.approx(train_ds.column_array("claim_number").sum(), rel=1e-6)
    assert gam._backend["balance_factor"] == pytest.approx(1.0, abs=1e-6)


def test_gam_captures_the_bathtub_age_effect(train_ds: PolicyDataset) -> None:
    """Le GAM retrouve l'effet d'âge en baignoire simulé."""
    gam = _gam().fit(train_ds)
    assert gam._backend["deviance"] < _glm().fit(train_ds)._backend["deviance"]
    summary = gam.smooth_summary().set_index("term")
    assert summary.loc["s(driv_m_age)", "edf_nonlinear"] > 0.5
    eff = gam.smooth_effect("s(driv_m_age)", grid=[20.0, 50.0, 80.0], reference=50.0).set_index("x")
    assert eff.loc[20.0, "relativity"] > 1.0 and eff.loc[80.0, "relativity"] > 1.0
    assert eff.loc[50.0, "effect"] == pytest.approx(0.0, abs=1e-12)
    assert np.all(eff["relativity_lower"] <= eff["relativity"]) and np.all(eff["relativity"] <= eff["relativity_upper"])


def test_parametric_table_and_unsupported_tests(train_ds: PolicyDataset) -> None:
    """La table des coefficients exclut les splines et le test emboîté est refusé."""
    gam = _gam().fit(train_ds)
    table = gam.relativity_table()
    assert not table["term"].str.startswith("s(").any()
    assert {"driv_m_age", "veh_age"} <= set(table["term"])
    with pytest.raises(NotImplementedError):
        gam.compare_nested(_glm().fit(train_ds))


def test_prediction_outside_training_range_is_finite(train_ds: PolicyDataset) -> None:
    """Une valeur hors du domaine d'apprentissage donne une prédiction finie."""
    gam = _gam().fit(train_ds)
    row = (
        "2024;0.5;5;NA;NA;NA;NA;30;90;20000;1400;3;95;NA;0;gasoil;ford;5;car;personal;6000;999999;game;"
        "444.860.264;5.041.627.584;Région wallonne;Hainaut;Charleroi"
    )
    _, game = PolicyDataset.from_csv_text(HEADER + "\n" + row).split_by_purpose()
    assert np.all(np.isfinite(gam.predict(game)) & (gam.predict(game) > 0.0))


def test_invalid_configurations_are_rejected() -> None:
    """Les configurations incohérentes sont refusées."""
    with pytest.raises(ValueError):
        PoissonGAMFrequencyModel(PHASE, features=FEATURES, include_quadratic_age=True)
    with pytest.raises(ValueError):
        PoissonGAMFrequencyModel(PHASE, features=("veh_age",))
    with pytest.raises(ValueError):
        _gam(log10_lambdas=(1.0,))
    with pytest.raises(ValueError):
        SmoothTerm("driv_m_age", n_basis=4)