"""Tests unitaires pour les modules de prétraitement et d'analyse exploratoire."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from actuarial_pricing.analytics import (
    CameronTrivediTestResult,
    CorrelationMatrixResult,
    ExtremeThresholdDiagnostics,
    audit_claim_to_value_ratio,
    audit_driver_age_by_year,
    cameron_trivedi_test,
    compute_correlation_matrix,
    compute_cramers_v_matrix,
    compute_hill_estimator,
    compute_mean_excess,
    compute_pca_diagnostics,
    compute_pearson_matrix,
    compute_spearman_matrix,
    select_extreme_claim_threshold,
)
from actuarial_pricing.domain import (
    ClaimOutcome,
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
    """Fournit un petit jeu de données de test issu du CSV d'exemple."""
    return PolicyDataset.from_csv_text(TEXT)


# ----------------------------------------------------------- DriverAgeCapper --
def test_driver_age_capper_rep_ok():
    """Vérifie la cohérence des bornes d'âge de DriverAgeCapper."""
    assert DriverAgeCapper()._rep_ok()
    assert DriverAgeCapper(min_age=20, max_age=75, _is_fitted=True)._rep_ok()
    assert not DriverAgeCapper(min_age=80, max_age=18)._rep_ok()
    assert not DriverAgeCapper(min_age=10, max_age=80)._rep_ok()
    assert not DriverAgeCapper(min_age=18, max_age=120)._rep_ok()
    assert not DriverAgeCapper(min_age=True, max_age=80)._rep_ok()  # type: ignore[arg-type]


def test_driver_age_capper_fit_and_transform(ds: PolicyDataset):
    """Vérifie que l'écrêtement de l'âge ne modifie pas le jeu d'origine et trace flg_driv_m_age."""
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
    assert transformed._rep_ok()
    assert transformed is not ds
    # La ligne 2 de TEXT a driv_m_age == 81 -> ramené à 80 sans modifier ds
    assert ds[2].driver.driv_m_age == 81
    assert transformed[2].driver.driv_m_age == 80
    assert transformed[2].driver.driv_y_age is None
    assert list(transformed.column_array("flg_driv_m_age")) == [0.0, 0.0, 1.0, 0.0, 0.0]

    # Jeune conducteur de 16 ans -> ramené à 18
    young_rec = dataclasses.replace(ds[3], driver=DriverProfile(driv_m_age=17, driv_y_age=16, driv_y_add_flg=True))
    capped_rec = fitted.transform_record(young_rec)
    assert capped_rec.driver.driv_m_age == 18
    assert capped_rec.driver.driv_y_age == 18


# -------------------------------------------------------- CategoryHarmonizer --
def test_category_harmonizer_rep_ok():
    """Vérifie les invariants de CategoryHarmonizer."""
    assert CategoryHarmonizer()._rep_ok()
    valid_fitted = CategoryHarmonizer(
        known_veh_make=frozenset({"ford"}),
        known_veh_fuel=frozenset({"petrol"}),
        known_veh_type=frozenset({"car"}),
        known_veh_use=frozenset({"personal"}),
        _is_fitted=True,
    )
    assert valid_fitted._rep_ok()
    assert not dataclasses.replace(valid_fitted, _is_fitted=False)._rep_ok()
    assert not CategoryHarmonizer(_is_fitted=True)._rep_ok()
    assert not dataclasses.replace(valid_fitted, known_veh_make=frozenset({""}))._rep_ok()
    assert not CategoryHarmonizer(min_exposure=-1.0)._rep_ok()
    assert not CategoryHarmonizer(min_frequency=1.0)._rep_ok()


def test_category_harmonizer_fit_and_transform(ds: PolicyDataset):
    """Vérifie le regroupement des modalités rares sur train et inconnues sur game."""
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

    # Filtrage des modalités rares selon le seuil d'exposition ou d'effectif sur train
    rare_harmonizer = CategoryHarmonizer(min_count=2).fit(train_ds)
    assert rare_harmonizer.known_veh_make == frozenset({"citroen"})
    harmonized_train = rare_harmonizer.transform_dataset(train_ds)
    assert harmonized_train[0].vehicle.veh_make == "citroen"
    assert harmonized_train[1].vehicle.veh_make == "_OTHER_OR_UNSEEN_"


# ------------------------------------------------------- MissingValueImputer --
def test_missing_value_imputer_rep_ok_and_stubs(ds: PolicyDataset):
    """Vérifie l'imputation sans fuite de données de veh_years_claim_free et driv_y_age."""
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
    assert "veh_power" in fitted.fallback_medians
    assert "driv_m_age" in fitted.fallback_medians

    # Indicateur de valeur manquante avant imputation vs valeurs imputées
    raw_missing_ycf = extract_flg_missing_ycf(ds)
    assert not raw_missing_ycf.flags.writeable
    assert list(raw_missing_ycf) == [1.0, 1.0, 1.0, 0.0, 0.0]

    imputed_ds = fitted.transform_dataset(ds)
    assert imputed_ds._rep_ok()
    assert list(imputed_ds.column_array("veh_years_claim_free")) == [6.0, 6.0, 6.0, 4.0, 7.0]
    # L'indicateur de valeur manquante avant imputation est conservé après MissingValueImputer
    assert list(imputed_ds.column_array("flg_missing_ycf")) == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert all(r._rep_ok() for r in imputed_ds)

    # Vérification sans fuite de données (calibré uniquement sur train_ds) et des 3 états de driv_y_add_flg
    train_ds, game_ds = ds.split_by_purpose()
    train_imputer = MissingValueImputer().fit(train_ds)
    assert math.isclose(train_imputer.median_claim_free_years, 4.0, rel_tol=1e-12)
    assert math.isclose(train_imputer.median_young_driver_age, 19.0, rel_tol=1e-12)

    imputed_train = train_imputer.transform_dataset(train_ds)
    # Sur train_ds, la médiane est 4.0 (la valeur 7.0 de game_ds n'a pas fuité)
    assert list(imputed_train.column_array("veh_years_claim_free")) == [4.0, 4.0, 4.0, 4.0]
    # État 0 (ligne 0) et État None (ligne 1) : driv_y_age reste None
    assert imputed_train[0].driver.driv_y_add_flg is False and imputed_train[0].driver.driv_y_age is None
    assert imputed_train[1].driver.driv_y_add_flg is None and imputed_train[1].driver.driv_y_age is None
    # État 1 (ligne 3) : driv_y_age est présent
    assert imputed_train[3].driver.driv_y_add_flg is True and imputed_train[3].driver.driv_y_age == 19

    # Test d'une police où driv_y_add_flg == True mais driv_y_age est manquant (None)
    drv_missing_ya = DriverProfile(driv_m_age=45, driv_y_age=19, driv_y_add_flg=True)
    object.__setattr__(drv_missing_ya, "driv_y_age", None)
    rec_missing_ya = dataclasses.replace(train_ds[0], driver=drv_missing_ya)
    repaired_rec = train_imputer.transform_record(rec_missing_ya)
    assert repaired_rec.driver.driv_y_add_flg is True
    assert repaired_rec.driver.driv_y_age == 19
    assert repaired_rec._rep_ok()

    ind_map = extract_capping_and_missingness_indicators(ds)
    assert set(ind_map.keys()) == {"flg_driv_m_age", "flg_veh_age", "flg_missing_ycf"}
    assert all(not arr.flags.writeable for arr in ind_map.values())
    assert list(extract_flg_driv_m_age(ds)) == [0.0, 0.0, 1.0, 0.0, 0.0]

    # Propagation des indicateurs mis en cache lors de subset_by_indices et filter_positive_claims
    capped_imputed = DriverAgeCapper(18, 80).fit(ds).transform_dataset(imputed_ds)
    sub_ci = capped_imputed.subset_by_indices([2, 3])
    assert list(extract_flg_missing_ycf(sub_ci)) == [1.0, 0.0]
    assert list(extract_flg_driv_m_age(sub_ci)) == [1.0, 0.0]
    pos_ci = capped_imputed.filter_positive_claims()
    assert list(extract_flg_missing_ycf(pos_ci)) == [0.0]
    assert list(extract_flg_driv_m_age(pos_ci)) == [0.0]


def test_feature_transformer_is_abstract():
    """Vérifie que FeatureTransformer ne peut pas être instanciée directement."""
    with pytest.raises(TypeError):
        FeatureTransformer()  # type: ignore[abstract]


# --------------------------------------------------- CorrelationMatrixResult --
def test_correlation_matrix_result_rep_ok_and_immutability():
    """Vérifie les invariants et l'immuabilité de CorrelationMatrixResult."""
    mat = np.array([[1.0, -0.4], [-0.4, 1.0]])
    res = CorrelationMatrixResult(feature_names=("veh_age", "veh_value"), matrix=mat)
    assert res._rep_ok()
    assert not res.matrix.flags.writeable

    assert not CorrelationMatrixResult(("a", "b"), np.ones((2, 3)))._rep_ok()
    assert not CorrelationMatrixResult(("a", "b"), np.array([[1.0, 0.5], [0.2, 1.0]]))._rep_ok()
    assert not CorrelationMatrixResult(("a", "b"), np.array([[1.0, 1.2], [1.2, 1.0]]))._rep_ok()
    assert not CorrelationMatrixResult(("a", "b"), np.array([[1.0, -1.1], [-1.1, 1.0]]))._rep_ok()
    assert not CorrelationMatrixResult(("a", "b"), np.array([[1.0, math.nan], [math.nan, 1.0]]))._rep_ok()
    assert not CorrelationMatrixResult(("a", "a"), np.eye(2))._rep_ok()


def test_pearson_spearman_cramers_and_pca_diagnostics(ds: PolicyDataset):
    """Vérifie Pearson, Spearman, V de Cramér et l'ACP normée."""
    cols = ["veh_age", "veh_power", "veh_value", "veh_weight", "driv_m_age", "cont_seniority"]

    pearson = compute_pearson_matrix(ds, cols)
    spearman = compute_spearman_matrix(ds, cols)
    spearman_via_generic = compute_correlation_matrix(ds, columns=cols, method="spearman")
    pearson_via_generic = compute_correlation_matrix(ds, columns=cols, method="pearson")

    for res in (pearson, spearman, spearman_via_generic, pearson_via_generic):
        assert res._rep_ok()
        assert res.matrix.shape == (len(cols), len(cols))
        assert not res.matrix.flags.writeable
        assert np.allclose(res.matrix, res.matrix.T, atol=1e-12)
        assert np.allclose(np.diag(res.matrix), 1.0, atol=1e-12)
        assert bool(np.all((res.matrix >= -1.0) & (res.matrix <= 1.0)))

    assert np.allclose(spearman.matrix, spearman_via_generic.matrix)
    assert np.allclose(pearson.matrix, pearson_via_generic.matrix)

    # Filtrage automatique des colonnes dégénérées sur la tranche 2021
    ds_2021 = ds.subset_by_indices([0, 1, 2])
    auto_pear = compute_pearson_matrix(ds_2021)
    assert "veh_years_claim_free" not in auto_pear.feature_names
    assert "driv_y_age" not in auto_pear.feature_names

    # Le V de Cramér est borné dans [0, 1] avec variables numériques discrétisées
    cramers = compute_cramers_v_matrix(ds, ["veh_make", "veh_fuel", "veh_age"], n_bins=3)
    assert cramers._rep_ok()
    assert cramers.matrix.shape == (3, 3)
    assert np.allclose(np.diag(cramers.matrix), 1.0)
    assert bool(np.all((cramers.matrix >= 0.0) & (cramers.matrix <= 1.0)))

    cramers_default = compute_cramers_v_matrix(ds, include_discretized_numeric=True, n_bins=5)
    assert cramers_default._rep_ok()
    assert "driv_m_age" in cramers_default.feature_names
    assert bool(np.all((cramers_default.matrix >= 0.0) & (cramers_default.matrix <= 1.0)))

    # ACP normée : dimensions, variance expliquée, loadings et cos2
    pca = compute_pca_diagnostics(ds, ["veh_age", "veh_power", "veh_value"], n_components=2)
    assert set(pca.keys()) == {
        "eigenvalues",
        "explained_variance_ratio",
        "cumulative_variance_ratio",
        "loadings",
        "cos2",
        "condition_indices",
    }
    assert len(pca["eigenvalues"]) == 2
    assert pca["loadings"].shape == (3, 2)
    assert pca["cos2"].shape == (3, 2)
    assert np.allclose(pca["cos2"], pca["loadings"] ** 2)
    assert bool(np.all((pca["explained_variance_ratio"] >= 0.0) & (pca["explained_variance_ratio"] <= 1.0)))
    assert float(pca["explained_variance_ratio"].sum()) <= 1.0 + 1e-12
    assert all(not arr.flags.writeable for arr in pca.values())

    with pytest.raises(EmptyDatasetError):
        compute_spearman_matrix(PolicyDataset(), ["veh_age"])


# ----------------------------------------------- ExtremeThresholdDiagnostics --
def test_extreme_threshold_diagnostics_rep_ok():
    """Vérifie les invariants de ExtremeThresholdDiagnostics."""
    diag = ExtremeThresholdDiagnostics(
        candidate_thresholds=(1000.0, 5000.0, 10000.0),
        mean_excess_values=(450.0, 620.0, 800.0),
        hill_estimates=(0.35, 0.42, 0.40),
        recommended_threshold=5000.0,
    )
    assert diag._rep_ok()

    assert not dataclasses.replace(diag, candidate_thresholds=(5000.0, 1000.0, 10000.0))._rep_ok()
    assert not dataclasses.replace(diag, recommended_threshold=7500.0)._rep_ok()
    assert not dataclasses.replace(diag, mean_excess_values=(-1.0, 620.0, 800.0))._rep_ok()
    assert not dataclasses.replace(diag, hill_estimates=(0.0, 0.42, 0.40))._rep_ok()
    assert not dataclasses.replace(diag, hill_estimates=(0.35, 0.42))._rep_ok()


def test_select_extreme_claim_threshold_and_tail_diagnostics(ds: PolicyDataset):
    """Vérifie Mean Excess (k >= 30), Hill, la sélection de seuil et le ratio Coût/Valeur > 1."""
    evt = select_extreme_claim_threshold(ds, [50.0, 80.0, 100.0], min_exceedances=1)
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

    # Construction d'un portefeuille synthétique de 60 sinistrés pour tester k >= 30 et ratio > 1
    base_rec = ds[3]
    synth_records: list[PolicyRecord] = []
    for idx in range(60):
        # Les 10 derniers sinistres dépassent la valeur du véhicule (19 000 EUR)
        amt = 500.0 + 300.0 * idx if idx < 50 else 25_000.0 + 2_000.0 * (idx - 50)
        synth_records.append(
            dataclasses.replace(
                base_rec,
                policy_id=10_000 + idx,
                outcome=ClaimOutcome(claim_number=1, claim_amount=amt),
            )
        )
    claims_ds = PolicyDataset(synth_records)

    me = compute_mean_excess(claims_ds, thresholds=[1000.0, 5000.0, 10000.0, 35000.0], min_exceedances=30)
    assert len(me["thresholds"]) > 0
    assert bool(np.all(me["exceedance_counts"] >= 30))
    assert 35000.0 not in me["thresholds"]
    assert bool(np.all(me["ci_upper"] >= me["mean_excess"]))
    assert bool(np.all(me["ci_lower"] <= me["mean_excess"]))

    hill = compute_hill_estimator(claims_ds, min_k=30, max_k=50)
    assert list(hill["k_values"]) == list(range(30, 51))
    assert bool(np.all(hill["hill_estimates"] > 0.0))

    ratio_audit = audit_claim_to_value_ratio(claims_ds, ratio_threshold=1.0)
    assert ratio_audit["n_claiming_policies"] == 60
    assert ratio_audit["n_exceeding"] == 10
    assert math.isclose(float(ratio_audit["pct_exceeding"]), 10.0 / 60.0 * 100.0, rel_tol=1e-12)


def test_audit_driver_age_by_year(ds: PolicyDataset):
    """Vérifie l'audit de l'âge des conducteurs (principal et additionnel) par année."""
    age_audit = audit_driver_age_by_year(ds, min_age=18, max_age=80)
    assert set(age_audit.keys()) == {2021, 2023, 2024}
    # En 2021 (3 polices : âges 57, 78, 81), 1 police dépasse 80 ans
    y2021 = age_audit[2021]
    assert y2021["n_policies"] == 3
    assert y2021["driv_m_age_min"] == 57
    assert y2021["driv_m_age_max"] == 81
    assert y2021["driv_m_age_above_max"] == 1
    assert y2021["driv_m_age_below_min"] == 0
    assert y2021["driv_m_age_out_of_bounds"] == 1
    assert y2021["driv_y_age_observed_count"] == 0
    assert y2021["driv_y_add_flg_0_count"] == 2
    assert y2021["driv_y_add_flg_na_count"] == 1
    # En 2024 (1 police : driv_m_age=45, driv_y_age=19, driv_y_add_flg=1)
    y2024 = age_audit[2024]
    assert y2024["n_policies"] == 1
    assert y2024["driv_y_add_flg_1_count"] == 1
    assert y2024["driv_y_age_observed_count"] == 1
    assert y2024["driv_y_age_median"] == 19.0

    with pytest.raises(EmptyDatasetError):
        audit_driver_age_by_year(PolicyDataset())
    with pytest.raises(ValueError):
        audit_driver_age_by_year(ds, min_age=80, max_age=18)


def test_cameron_trivedi_overdispersion_test(ds: PolicyDataset):
    """Vérifie le test de surdispersion de Cameron-Trivedi (formes linéaire NB1 et quadratique NB2)."""
    train_ds, _ = ds.split_by_purpose()

    ct_lin = cameron_trivedi_test(train_ds, form="linear")
    ct_quad = cameron_trivedi_test(train_ds, form="quadratic")
    assert isinstance(ct_lin, CameronTrivediTestResult)
    assert isinstance(ct_quad, CameronTrivediTestResult)
    assert ct_lin._rep_ok()
    assert ct_quad._rep_ok()
    assert ct_lin.n_observations == train_ds.size()
    assert 0.0 <= ct_lin.p_value_one_sided <= 1.0
    assert 0.0 <= ct_lin.p_value_two_sided <= 1.0
    assert ct_lin.pearson_phi > 0.0
    assert ct_lin.var_mean_ratio > 0.0

    # Portefeuille synthétique fortement surdispersé (sinistres multiples concentrés)
    base_rec = train_ds[0]
    over_records = [
        dataclasses.replace(
            base_rec,
            policy_id=50_000 + i,
            admi_risk_exposure=1.0,
            outcome=ClaimOutcome(claim_number=6, claim_amount=3000.0)
            if i < 15
            else ClaimOutcome(claim_number=0, claim_amount=0.0),
        )
        for i in range(100)
    ]
    over_ds = PolicyDataset(over_records)
    ct_over = cameron_trivedi_test(over_ds, form="linear")
    assert ct_over._rep_ok()
    assert ct_over.alpha_hat > 0.0
    assert ct_over.t_statistic > 2.0
    assert ct_over.is_overdispersed is True

    with pytest.raises(EmptyDatasetError):
        cameron_trivedi_test(PolicyDataset())
    with pytest.raises(ValueError):
        cameron_trivedi_test(train_ds, form="cubic")
    with pytest.raises(ValueError):
        cameron_trivedi_test(train_ds, alpha_level=1.5)
