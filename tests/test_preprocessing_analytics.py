"""Tests unitaires pour les modules de prétraitement et d'analyse exploratoire."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from actuarial_pricing.analytics import (
    CorrelationMatrixResult,
    ExtremeThresholdDiagnostics,
    compute_cramers_v_matrix,
    compute_spearman_matrix,
    run_pca_diagnostics,
    select_extreme_claim_threshold,
)
from actuarial_pricing.domain import (
    DriverProfile,
    EmptyDatasetError,
    PolicyDataset,
    PolicyRecord,
    UnfittedModelError,
)
from actuarial_pricing.preprocessing import (
    UNSEEN_CATEGORY_TOKEN,
    CategoryHarmonizer,
    DriverAgeCapper,
    FeatureTransformer,
    MissingValueImputer,
    extract_capping_and_missingness_indicators,
    extract_flg_driv_m_age,
    extract_flg_missing_ycf,
    extract_flg_veh_age,
)
from tests.test_domain import TEXT


@pytest.fixture()
def ds() -> PolicyDataset:
    return PolicyDataset.from_csv_text(TEXT)


# ----------------------------------------------------------- DriverAgeCapper --
def test_driver_age_capper_rep_ok():
    assert DriverAgeCapper()._rep_ok()
    assert DriverAgeCapper(min_age=20, max_age=75, _is_fitted=True)._rep_ok()
    assert not DriverAgeCapper(min_age=80, max_age=18)._rep_ok()
    assert not DriverAgeCapper(min_age=10, max_age=80)._rep_ok()
    assert not DriverAgeCapper(min_age=18, max_age=120)._rep_ok()
    assert not DriverAgeCapper(min_age=True, max_age=80)._rep_ok()  # type: ignore[arg-type]


def test_driver_age_capper_fit_and_transform(ds: PolicyDataset):
    unfitted = DriverAgeCapper(min_age=18, max_age=80)
    assert not unfitted.is_fitted

    with pytest.raises(UnfittedModelError):
        unfitted.transform_dataset(ds)

    with pytest.raises(EmptyDatasetError):
        unfitted.fit(PolicyDataset())

    fitted = unfitted.fit(ds)
    assert fitted.is_fitted and not unfitted.is_fitted
    assert fitted._rep_ok()

    with pytest.raises(EmptyDatasetError):
        fitted.transform_dataset(PolicyDataset())

    transformed = fitted.transform_dataset(ds)
    # La ligne 2 de TEXT a driv_m_age == 81 -> ramené à 80
    assert ds[2].driver.driv_m_age == 81
    assert transformed[2].driver.driv_m_age == 80
    assert transformed[2].driver.driv_y_age is None

    # Jeune conducteur de 16 ans -> ramené à 18
    young_rec = dataclasses.replace(ds[3], driver=DriverProfile(driv_m_age=17, driv_y_age=16, driv_y_add_flg=True))
    capped_rec = fitted.transform_record(young_rec)
    assert capped_rec.driver.driv_m_age == 18
    assert capped_rec.driver.driv_y_age == 18


# -------------------------------------------------------- CategoryHarmonizer --
def test_category_harmonizer_rep_ok():
    assert CategoryHarmonizer()._rep_ok()
    valid_fitted = CategoryHarmonizer(
        known_veh_make=frozenset({"ford"}),
        known_veh_fuel=frozenset({"petrol"}),
        known_veh_type=frozenset({"car"}),
        known_veh_use=frozenset({"personal"}),
        _is_fitted=True,
    )
    assert valid_fitted._rep_ok()
    # Non entraîné avec des ensembles non vides : invalide
    assert not dataclasses.replace(valid_fitted, _is_fitted=False)._rep_ok()
    # Entraîné avec des ensembles vides : invalide
    assert not CategoryHarmonizer(_is_fitted=True)._rep_ok()
    # Catégorie vide : invalide
    assert not dataclasses.replace(valid_fitted, known_veh_make=frozenset({""}))._rep_ok()


def test_category_harmonizer_fit_and_transform(ds: PolicyDataset):
    train_ds, game_ds = ds.split_by_purpose()
    harmonizer = CategoryHarmonizer()

    with pytest.raises(UnfittedModelError):
        harmonizer.transform_dataset(train_ds)
    with pytest.raises(UnfittedModelError):
        harmonizer.transform_record(train_ds[0])

    fitted = harmonizer.fit(train_ds)
    assert fitted.is_fitted and not harmonizer.is_fitted
    assert fitted.known_veh_make == frozenset({"citroen", "ford", "bmw"})
    assert fitted.known_veh_fuel == frozenset({"gasoil", "petrol"})
    assert fitted.known_veh_type == frozenset({"van", "car"})
    assert fitted.known_veh_use == frozenset({"personal"})

    # game_ds[0] a veh_fuel="hybrid", veh_make="volkswagen", veh_type="car", veh_use="professional"
    harmonized_game = fitted.transform_dataset(game_ds)
    v = harmonized_game[0].vehicle
    assert v.veh_make == UNSEEN_CATEGORY_TOKEN == "_OTHER_OR_UNSEEN_"
    assert v.veh_fuel == "_OTHER_OR_UNSEEN_"
    assert v.veh_type == "car"  # vu dans train_ds
    assert v.veh_use == "_OTHER_OR_UNSEEN_"


# ------------------------------------------------------- MissingValueImputer --
def test_missing_value_imputer_rep_ok_and_stubs(ds: PolicyDataset):
    imputer = MissingValueImputer()
    assert imputer._rep_ok()
    assert MissingValueImputer(
        median_claim_free_years=4.0,
        median_young_driver_age=21.0,
        _is_fitted=True,
    )._rep_ok()
    assert not MissingValueImputer(median_claim_free_years=4.0, _is_fitted=False)._rep_ok()
    assert not MissingValueImputer(median_claim_free_years=-1.0, median_young_driver_age=21.0, _is_fitted=True)._rep_ok()
    assert not MissingValueImputer(median_claim_free_years=4.0, median_young_driver_age=12.0, _is_fitted=True)._rep_ok()

    with pytest.raises(UnfittedModelError):
        imputer.transform_record(ds[0])
    with pytest.raises(UnfittedModelError):
        imputer.transform_dataset(ds)

    fitted = imputer.fit(ds)
    assert fitted.is_fitted and not imputer.is_fitted
    assert fitted._rep_ok()
    assert math.isclose(fitted.median_claim_free_years, 5.5, rel_tol=1e-12)
    assert math.isclose(fitted.median_young_driver_age, 19.0, rel_tol=1e-12)

    # Indicateur de valeur manquante avant imputation vs valeurs imputées
    raw_missing_ycf = extract_flg_missing_ycf(ds)
    assert not raw_missing_ycf.flags.writeable
    assert list(raw_missing_ycf) == [1.0, 1.0, 1.0, 0.0, 0.0]

    imputed_ds = fitted.transform_dataset(ds)
    assert imputed_ds._rep_ok()
    assert list(imputed_ds.column_array("veh_years_claim_free")) == [6.0, 6.0, 6.0, 4.0, 7.0]
    # L'indicateur de valeur manquante avant imputation est conservé après MissingValueImputer
    assert list(imputed_ds.column_array("flg_missing_ycf")) == [1.0, 1.0, 1.0, 0.0, 0.0]
    # La cohérence de DriverProfile (driv_y_age renseigné ssi driv_y_add_flg est True) est préservée
    assert all(r._rep_ok() for r in imputed_ds)

    ind_map = extract_capping_and_missingness_indicators(ds)
    assert set(ind_map.keys()) == {"flg_driv_m_age", "flg_veh_age", "flg_missing_ycf"}
    assert all(not arr.flags.writeable for arr in ind_map.values())
    assert list(extract_flg_driv_m_age(ds)) == [0.0, 0.0, 1.0, 0.0, 0.0]


def test_feature_transformer_is_abstract():
    with pytest.raises(TypeError):
        FeatureTransformer()  # type: ignore[abstract]


# --------------------------------------------------- CorrelationMatrixResult --
def test_correlation_matrix_result_rep_ok_and_immutability():
    mat = np.array([[1.0, -0.4], [-0.4, 1.0]])
    res = CorrelationMatrixResult(feature_names=("veh_age", "veh_value"), matrix=mat)
    assert res._rep_ok()
    assert not res.matrix.flags.writeable

    # Non carrée
    assert not CorrelationMatrixResult(("a", "b"), np.ones((2, 3)))._rep_ok()
    # Non symétrique
    assert not CorrelationMatrixResult(("a", "b"), np.array([[1.0, 0.5], [0.2, 1.0]]))._rep_ok()
    # Hors de [-1.0, 1.0]
    assert not CorrelationMatrixResult(("a", "b"), np.array([[1.0, 1.2], [1.2, 1.0]]))._rep_ok()
    assert not CorrelationMatrixResult(("a", "b"), np.array([[1.0, -1.1], [-1.1, 1.0]]))._rep_ok()
    # Valeur NaN
    assert not CorrelationMatrixResult(("a", "b"), np.array([[1.0, math.nan], [math.nan, 1.0]]))._rep_ok()
    # Noms de variables dupliqués
    assert not CorrelationMatrixResult(("a", "a"), np.eye(2))._rep_ok()


def test_correlation_procedural_stubs(ds: PolicyDataset):
    spearman = compute_spearman_matrix(ds, ["veh_age", "veh_power", "veh_value"])
    assert spearman._rep_ok()
    assert spearman.matrix.shape == (3, 3)
    assert not spearman.matrix.flags.writeable

    # Le V de Cramér accepte les colonnes catégorielles et numériques discrétisées
    cramers = compute_cramers_v_matrix(ds, ["veh_make", "veh_fuel", "veh_age"], n_bins=3)
    assert cramers._rep_ok()
    assert cramers.matrix.shape == (3, 3)
    assert bool(np.all((cramers.matrix >= 0.0) & (cramers.matrix <= 1.0)))

    pca = run_pca_diagnostics(ds, ["veh_age", "veh_power", "veh_value"], n_components=2)
    assert set(pca.keys()) == {
        "eigenvalues",
        "explained_variance_ratio",
        "cumulative_variance_ratio",
        "loadings",
        "condition_indices",
    }
    assert len(pca["eigenvalues"]) == 2
    assert pca["loadings"].shape == (3, 2)
    assert all(not arr.flags.writeable for arr in pca.values())

    with pytest.raises(EmptyDatasetError):
        compute_spearman_matrix(PolicyDataset(), ["veh_age"])


# ----------------------------------------------- ExtremeThresholdDiagnostics --
def test_extreme_threshold_diagnostics_rep_ok():
    diag = ExtremeThresholdDiagnostics(
        candidate_thresholds=(1000.0, 5000.0, 10000.0),
        mean_excess_values=(450.0, 620.0, 800.0),
        hill_estimates=(0.35, 0.42, 0.40),
        recommended_threshold=5000.0,
    )
    assert diag._rep_ok()

    # Seuils non croissants
    assert not dataclasses.replace(diag, candidate_thresholds=(5000.0, 1000.0, 10000.0))._rep_ok()
    # Seuil recommandé absent de la grille
    assert not dataclasses.replace(diag, recommended_threshold=7500.0)._rep_ok()
    # Excès moyen négatif
    assert not dataclasses.replace(diag, mean_excess_values=(-1.0, 620.0, 800.0))._rep_ok()
    # Estimateur de Hill non positif
    assert not dataclasses.replace(diag, hill_estimates=(0.0, 0.42, 0.40))._rep_ok()
    # Tailles de tuples incohérentes
    assert not dataclasses.replace(diag, hill_estimates=(0.35, 0.42))._rep_ok()


def test_select_extreme_claim_threshold_validation_and_stub(ds: PolicyDataset):
    evt = select_extreme_claim_threshold(ds, [50.0, 80.0, 100.0])
    assert evt._rep_ok()
    assert evt.recommended_threshold in evt.candidate_thresholds

    with pytest.raises(EmptyDatasetError):
        select_extreme_claim_threshold(PolicyDataset(), [1000.0])
    with pytest.raises(ValueError):
        select_extreme_claim_threshold(ds, [])
    with pytest.raises(ValueError):
        select_extreme_claim_threshold(ds, [-100.0, 1000.0])
    with pytest.raises(ValueError):
        select_extreme_claim_threshold(ds, [5000.0, 1000.0])
