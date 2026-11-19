"""Tests unitaires pour les modules de prétraitement et d'analyse exploratoire."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from actuarial_pricing.analytics import (
    DEFAULT_EXPOSURE_BAND_EDGES,
    CameronTrivediTestResult,
    CorrelationMatrixResult,
    ExposureProportionalityAudit,
    GroupedClaimsTable,
    audit_claim_to_value_ratio,
    audit_driver_age_by_year,
    audit_exposure_proportionality,
    cameron_trivedi_test,
    claims_by_year_and_level,
    compute_correlation_matrix,
    compute_cramers_v_matrix,
    compute_hill_estimator,
    compute_mean_excess,
    compute_pca_diagnostics,
    compute_pearson_matrix,
    compute_spearman_matrix,
    one_way_claims_table,
    severity_inflation_index,
    summarize_claims_by_group,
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
    QuantileClipper,
    UpperBoundCapper,
    extract_capping_and_missingness_indicators,
    extract_flg_driv_m_age,
    extract_flg_driv_y_age,
    extract_flg_missing_ycf,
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

    # Au niveau du jeu de données, l'âge d'origine 16 ans reste tracé par flg_driv_y_age
    young_ds = PolicyDataset([*ds, dataclasses.replace(young_rec, policy_id=999_001)])
    assert extract_flg_driv_y_age(young_ds)[-1] == 1.0
    capped_young = fitted.transform_dataset(young_ds)
    assert capped_young._rep_ok()
    assert capped_young[-1].driver.driv_y_age == 18
    assert extract_flg_driv_y_age(capped_young)[-1] == 1.0
    assert capped_young.column_array("flg_driv_y_age")[-1] == 1.0
    assert capped_young.column_array("flg_driv_m_age")[-1] == 1.0
    # L'indicateur suit les découpages du jeu écrêté
    assert list(capped_young.subset_by_indices([young_ds.size() - 1]).column_array("flg_driv_y_age")) == [1.0]
    # Sans conducteur additionnel renseigné, l'indicateur vaut 0
    no_y = np.isnan(young_ds.column_array("driv_y_age"))
    assert bool(np.all(extract_flg_driv_y_age(young_ds)[no_y] == 0.0))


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
    assert set(ind_map.keys()) == {"flg_driv_m_age", "flg_driv_y_age", "flg_veh_age", "flg_missing_ycf"}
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


# ------------------------------------------------- Excès moyen, Hill et ratio --
def test_mean_excess_hill_and_claim_to_value_ratio(ds: PolicyDataset):
    """Vérifie Mean Excess (k >= 30), Hill et le ratio Coût/Valeur > 1."""
    with pytest.raises(EmptyDatasetError):
        compute_mean_excess(PolicyDataset(), [1000.0])
    with pytest.raises(ValueError):
        compute_mean_excess(ds, [])
    with pytest.raises(ValueError):
        compute_mean_excess(ds, [-100.0, 1000.0])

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


# ----------------------------------------- UpperBoundCapper & QuantileClipper --
def test_upper_bound_capper_and_quantile_clipper(ds: PolicyDataset):
    """Vérifie UpperBoundCapper et QuantileClipper ainsi que la conservation des indicateurs."""
    # UpperBoundCapper
    ub_default = UpperBoundCapper()
    assert ub_default._rep_ok()
    for bad_bounds in ({}, {"unknown": 10}, {"veh_age": -1}, {"veh_age": True}):
        with pytest.raises(ValueError):
            UpperBoundCapper(bounds=bad_bounds)  # type: ignore[arg-type]

    with pytest.raises(UnfittedModelError):
        ub_default.transform_dataset(ds)

    rec_old_veh = dataclasses.replace(
        ds[0],
        policy_id=777_001,
        cont_seniority=22,
        vehicle=dataclasses.replace(ds[0].vehicle, veh_age=30),
    )
    ds_ext = PolicyDataset([*ds, rec_old_veh])
    ub = UpperBoundCapper(bounds={"veh_age": 25, "cont_seniority": 15}).fit(ds_ext)
    assert ub.is_fitted and ub._rep_ok()
    capped_ext = ub.transform_dataset(ds_ext)
    assert capped_ext._rep_ok()
    assert int(capped_ext.column_array("veh_age").max()) == 25
    assert int(capped_ext.column_array("cont_seniority").max()) == 15
    assert capped_ext[-1].vehicle.veh_age == 25
    assert capped_ext[-1].cont_seniority == 15
    assert list(capped_ext.column_array("flg_veh_age")) == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    # Borne personnalisée sur veh_age répercutée dans flg_veh_age
    ub_custom = UpperBoundCapper(bounds={"veh_age": 4}).fit(ds)
    capped_custom = ub_custom.transform_dataset(ds)
    assert int(capped_custom.column_array("veh_age").max()) == 4
    assert list(capped_custom.column_array("flg_veh_age")) == [0.0, 0.0, 1.0, 0.0, 0.0]

    # QuantileClipper
    qc_unfitted = QuantileClipper(lower=0.1, upper=0.9)
    assert qc_unfitted._rep_ok()
    with pytest.raises(UnfittedModelError):
        _ = qc_unfitted.bounds
    with pytest.raises(UnfittedModelError):
        qc_unfitted.transform_dataset(ds)
    for bad_kw in (
        {"features": ()},
        {"features": ("veh_age",)},
        {"lower": 0.6, "upper": 0.9},
        {"lower": 0.1, "upper": 0.4},
    ):
        with pytest.raises(ValueError):
            QuantileClipper(**bad_kw)  # type: ignore[arg-type]

    rec_low = dataclasses.replace(
        ds[0],
        policy_id=888_001,
        vehicle=dataclasses.replace(ds[0].vehicle, veh_power=0.0, veh_weight=0.0, veh_value=500.0),
    )
    rec_high = dataclasses.replace(
        ds[0],
        policy_id=888_002,
        vehicle=dataclasses.replace(ds[0].vehicle, veh_power=500.0, veh_weight=21000.0, veh_value=250000.0),
    )
    qc_fitted = qc_unfitted.fit(ds)
    assert qc_fitted.is_fitted and qc_fitted._rep_ok()
    ds_outliers = PolicyDataset([*ds, rec_low, rec_high])
    ds_clipped = qc_fitted.transform_dataset(ds_outliers)
    assert ds_clipped._rep_ok()
    for feat in ("veh_power", "veh_value", "veh_weight"):
        lo, hi = qc_fitted.bounds[feat]
        arr = ds_clipped.column_array(feat)
        assert float(arr.min()) >= lo - 1e-12
        assert float(arr.max()) <= hi + 1e-12


# ----------------------------------------- Module analytics.exposure ----------
def test_exposure_summarize_and_degrees_of_freedom(ds: PolicyDataset):
    """Vérifie summarize_claims_by_group, le cas d'une seule police sinistrée avec N_i=2 et les ddl m - 1."""
    train_ds, _ = ds.split_by_purpose()
    base = train_ds[0]

    # Groupe A : 1 seule police sinistrée avec N_i = 2 -> severity_se doit être NaN (et non 0.0)
    # Groupe B : 2 polices sinistrées : (N_1=2, C_1=400 => S_1=200) et (N_2=1, C_2=500 => S_2=500)
    # Moyenne pondérée = 900 / 3 = 300 ; spread avec ddl (m - 1 = 1) = 2*(200-300)^2 + 1*(500-300)^2 = 60000
    # severity_se = sqrt(60000 / 3) = sqrt(20000)
    records = [
        dataclasses.replace(base, policy_id=101, outcome=ClaimOutcome(2, 1000.0)),
        dataclasses.replace(base, policy_id=102, outcome=ClaimOutcome(0, 0.0)),
        dataclasses.replace(base, policy_id=201, outcome=ClaimOutcome(2, 400.0)),
        dataclasses.replace(base, policy_id=202, outcome=ClaimOutcome(1, 500.0)),
    ]
    custom_ds = PolicyDataset(records)
    tbl = summarize_claims_by_group(
        custom_ds,
        ["A", "A", "B", "B"],
        variable="test_grp",
        order=["A", "B"],
    )
    assert isinstance(tbl, GroupedClaimsTable)
    assert tbl._rep_ok()
    assert tbl.labels == ("A", "B")
    assert list(tbl.n_policies) == [2, 2]
    assert list(tbl.claims) == [2.0, 3.0]
    assert math.isclose(float(tbl.severity_mean[0]), 500.0, rel_tol=1e-12)
    assert math.isnan(float(tbl.severity_se[0]))
    assert math.isclose(float(tbl.severity_mean[1]), 300.0, rel_tol=1e-12)
    assert math.isclose(float(tbl.severity_se[1]), math.sqrt(20_000.0), rel_tol=1e-12)

    recs_dict = tbl.to_records()
    assert len(recs_dict) == 2 and recs_dict[0]["group"] == "A"


def test_audit_exposure_proportionality_and_edge_cases(ds: PolicyDataset):
    """Vérifie audit_exposure_proportionality en régime normal, exposition constante et zéro sinistre."""
    train_ds, _ = ds.split_by_purpose()
    audit = audit_exposure_proportionality(train_ds, band_edges=DEFAULT_EXPOSURE_BAND_EDGES)
    assert isinstance(audit, ExposureProportionalityAudit)
    assert audit._rep_ok()
    assert audit.lambda_hat > 0.0
    assert 0.0 <= audit.lr_p_value <= 1.0
    assert math.isclose(float(audit.pearson_share.sum()), 1.0, rel_tol=1e-12)

    # Exposition constante (e = 1.0 partout) : pas d'erreur LinAlgError
    const_exp_ds = train_ds.with_exposure(1.0)
    audit_const = audit_exposure_proportionality(const_exp_ds, band_edges=(0.0, 0.5, 1.011))
    assert audit_const._rep_ok()
    assert audit_const.lambda_hat > 0.0

    # Aucun sinistre (somme N_i == 0) : pas de ValueError math domain error
    zero_claims_ds = train_ds.subset_by_indices([0, 1, 2])
    audit_zero = audit_exposure_proportionality(zero_claims_ds, band_edges=(0.0, 0.5, 1.011))
    assert audit_zero._rep_ok()
    assert audit_zero.lambda_hat == 0.0
    assert float(audit_zero.pearson_share.sum()) == 0.0


def test_one_way_claims_table_year_cross_and_inflation_index(ds: PolicyDataset):
    """Vérifie one_way_claims_table, claims_by_year_and_level et severity_inflation_index."""
    train_ds, _ = ds.split_by_purpose()

    # Table univariée catégorielle, continue découpée et sur valeurs explicites
    ow_cat = one_way_claims_table(train_ds, "veh_fuel")
    assert ow_cat._rep_ok()
    assert set(ow_cat.labels) == {"gasoil", "petrol"}

    ow_num = one_way_claims_table(train_ds, "driv_m_age", bin_edges=[18.0, 60.0, 90.0])
    assert ow_num._rep_ok()
    assert len(ow_num.labels) == 2

    flg_ycf = extract_flg_missing_ycf(train_ds)
    ow_flg = one_way_claims_table(train_ds, "flg_missing_ycf", values=flg_ycf)
    assert ow_flg._rep_ok()
    assert set(ow_flg.labels) == {"0", "1"}

    # Croisement annuel x modalité
    yr_cross = claims_by_year_and_level(train_ds, "flg_missing_ycf", values=flg_ycf)
    assert yr_cross._rep_ok()
    assert "2021 | 1" in yr_cross.labels
    assert "2024 | 0" in yr_cross.labels

    # Indice d'inflation des sévérités
    r2021 = dataclasses.replace(train_ds[0], policy_id=501, admi_risk_year=2021, outcome=ClaimOutcome(1, 500.0))
    r2024 = dataclasses.replace(train_ds[3], policy_id=502, admi_risk_year=2024, outcome=ClaimOutcome(1, 1000.0))
    infl_ds = PolicyDataset([r2021, r2024])
    idx_map = severity_inflation_index(infl_ds, base_year=2024)
    assert math.isclose(idx_map[2021], 2.0, rel_tol=1e-12)
    assert math.isclose(idx_map[2024], 1.0, rel_tol=1e-12)

    ow_indexed = one_way_claims_table(infl_ds, "admi_risk_year", severity_index=idx_map)
    assert np.allclose(ow_indexed.severity_mean, [1000.0, 1000.0])

    with pytest.raises(ValueError, match="base_year"):
        severity_inflation_index(infl_ds, base_year=2022)
    with pytest.raises(ValueError, match="No claim in year"):
        severity_inflation_index(train_ds, base_year=2024)


# ---------------------- Pondération par l'exposition, NaN Cramér & EVT indexé --
def test_weighted_correlation_pca_and_cramers_v_pairwise_nan(ds: PolicyDataset):
    """Vérifie weights='exposure' dans Pearson/Spearman/ACP et l'exclusion paire par paire des NaN dans Cramér."""
    cols = ["veh_age", "veh_power", "veh_value", "veh_weight", "driv_m_age", "cont_seniority"]
    pear_w = compute_pearson_matrix(ds, cols, weights="exposure")
    spear_w = compute_spearman_matrix(ds, cols, weights="exposure")
    corr_w = compute_correlation_matrix(ds, columns=cols, method="spearman", weights="exposure")
    assert pear_w._rep_ok() and spear_w._rep_ok() and corr_w._rep_ok()
    assert np.allclose(spear_w.matrix, corr_w.matrix)

    pca_w = compute_pca_diagnostics(ds, cols, n_components=3, weights="exposure")
    assert len(pca_w["eigenvalues"]) == 3
    assert len(pca_w["condition_indices"]) == 3
    assert pca_w["loadings"].shape == (len(cols), 3)
    assert all(not arr.flags.writeable for arr in pca_w.values())

    with pytest.raises(ValueError):
        compute_correlation_matrix(ds, columns=cols, weights="invalid_weight")

    # Vérifie que deux colonnes partageant les mêmes NaN mais indépendantes sur les lignes observées
    # ne reçoivent pas un V de Cramér artificiellement gonflé par la co-absence
    base = ds[0]
    recs_nan: list[PolicyRecord] = []
    for i in range(12):
        if i < 6:
            veh = dataclasses.replace(base.vehicle, veh_years_claim_free=None, veh_fuel="petrol" if i % 2 == 0 else "gasoil")
            drv = DriverProfile(driv_m_age=40, driv_y_age=None, driv_y_add_flg=None)
        else:
            ycf_val = 2 if (i - 6) < 3 else 8
            ya_val = 20 if (i - 6) % 2 == 0 else 24
            veh = dataclasses.replace(base.vehicle, veh_years_claim_free=ycf_val, veh_fuel="petrol" if i % 2 == 0 else "gasoil")
            drv = DriverProfile(driv_m_age=40, driv_y_age=ya_val, driv_y_add_flg=True)
        recs_nan.append(dataclasses.replace(base, policy_id=90_000 + i, vehicle=veh, driver=drv))
    ds_nan = PolicyDataset(recs_nan)
    cram_nan = compute_cramers_v_matrix(
        ds_nan,
        ["veh_years_claim_free", "driv_y_age", "veh_fuel"],
        n_bins=2,
        extra_arrays={"flg_missing_ycf": extract_flg_missing_ycf(ds_nan)},
    )
    assert cram_nan._rep_ok()
    idx_ycf = cram_nan.feature_names.index("veh_years_claim_free")
    idx_ya = cram_nan.feature_names.index("driv_y_age")
    # Sur les 6 polices observées, ycf et ya sont orthogonaux -> V de Cramér corrigé == 0.0
    assert cram_nan.matrix[idx_ycf, idx_ya] == pytest.approx(0.0, abs=1e-12)
    assert "flg_missing_ycf" in cram_nan.feature_names


def test_cramers_v_weighted_invariance_and_validation(ds: PolicyDataset):
    """Vérifie la pondération par exposition du V de Cramér (exactitude sur poids constants et invariance d'échelle)."""
    cols = ["veh_make", "veh_fuel", "veh_age"]
    base = compute_cramers_v_matrix(ds, cols, n_bins=3)

    # Des poids constants positifs doivent restituer exactement la matrice non pondérée (n_eff == n)
    w_const = np.full(ds.size(), 2.5, dtype=np.float64)
    res_const = compute_cramers_v_matrix(ds, cols, n_bins=3, weights=w_const)
    assert res_const._rep_ok()
    assert np.allclose(res_const.matrix, base.matrix, rtol=1e-12, atol=1e-12)

    # Vérification sur une association strictement positive (V > 0.5) avec expositions hétérogènes
    base_rec = ds[0]
    assoc_records = [
        dataclasses.replace(
            base_rec,
            policy_id=70_000 + i,
            admi_risk_exposure=0.2 + 0.04 * (i % 10),
            vehicle=dataclasses.replace(
                base_rec.vehicle,
                veh_fuel="gasoil" if i < 10 else "petrol",
                veh_type="van" if (i < 9 or i == 19) else "car",
            ),
        )
        for i in range(20)
    ]
    assoc_ds = PolicyDataset(assoc_records)
    assoc_cols = ["veh_fuel", "veh_type"]
    assoc_base = compute_cramers_v_matrix(assoc_ds, assoc_cols, include_discretized_numeric=False)
    assoc_const = compute_cramers_v_matrix(
        assoc_ds,
        assoc_cols,
        include_discretized_numeric=False,
        weights=np.full(assoc_ds.size(), 2.5, dtype=np.float64),
    )
    assert assoc_base.matrix[0, 1] > 0.5
    assert np.allclose(assoc_const.matrix, assoc_base.matrix, rtol=1e-12, atol=1e-12)

    # Invariance au changement d'échelle des poids d'exposition
    res_exp = compute_cramers_v_matrix(assoc_ds, assoc_cols, include_discretized_numeric=False, weights="exposure")
    res_exp_3x = compute_cramers_v_matrix(
        assoc_ds,
        assoc_cols,
        include_discretized_numeric=False,
        weights=3.0 * assoc_ds.column_array("admi_risk_exposure"),
    )
    assert res_exp._rep_ok() and res_exp_3x._rep_ok()
    assert res_exp.matrix[0, 1] > 0.5
    assert np.allclose(res_exp.matrix, res_exp_3x.matrix, rtol=1e-12, atol=1e-12)
    assert bool(np.all((res_exp.matrix >= 0.0) & (res_exp.matrix <= 1.0)))

    with pytest.raises(ValueError):
        compute_cramers_v_matrix(ds, cols, weights="invalid_weight")


def test_severity_inflation_index_capped_robustness(ds: PolicyDataset):
    """Vérifie que cap_quantile protège l'indice d'inflation des sévérités contre un sinistre extrême isolé."""
    base = ds[0]
    records: list[PolicyRecord] = []
    # 2021 : 19 sinistres à 1 000 € + 1 sinistre extrême à 200 000 €
    for i in range(20):
        amt = 200_000.0 if i == 19 else 1_000.0
        records.append(
            dataclasses.replace(base, policy_id=60_000 + i, admi_risk_year=2021, outcome=ClaimOutcome(1, amt))
        )
    # 2024 : 20 sinistres à 1 200 € (inflation attritionnelle réelle de +20 %)
    for i in range(20):
        records.append(
            dataclasses.replace(base, policy_id=61_000 + i, admi_risk_year=2024, outcome=ClaimOutcome(1, 1_200.0))
        )
    synth_ds = PolicyDataset(records)

    raw_idx = severity_inflation_index(synth_ds, base_year=2024)
    capped_idx = severity_inflation_index(synth_ds, base_year=2024, cap_quantile=0.95)

    # L'indice brut est fortement distordu vers le bas (< 0,2) par l'unique sinistre de 200 000 €
    assert raw_idx[2021] < 0.2
    # Au P95 (plafond exact = 1 200 €), l'indice retrouve une inflation positive cohérente (1200 / 1010)
    assert math.isclose(capped_idx[2021], 1_200.0 / 1_010.0, rel_tol=1e-12)
    assert math.isclose(capped_idx[2024], 1.0, rel_tol=1e-12)

    for bad_q in (0.0, 1.0, -0.1, 1.2, math.nan, True):
        with pytest.raises(ValueError, match="cap_quantile"):
            severity_inflation_index(synth_ds, base_year=2024, cap_quantile=bad_q)  # type: ignore[arg-type]


def test_extremes_inflation_index_and_sample_std(ds: PolicyDataset):
    """Vérifie inflation_index dans compute_mean_excess et compute_hill_estimator."""
    base_rec = ds[3]
    synth_records = [
        dataclasses.replace(
            base_rec,
            policy_id=30_000 + idx,
            admi_risk_year=2021 if idx % 2 == 0 else 2024,
            outcome=ClaimOutcome(claim_number=1, claim_amount=500.0 + 250.0 * idx),
        )
        for idx in range(60)
    ]
    claims_ds = PolicyDataset(synth_records)
    scale_2x = {2021: 2.0, 2024: 2.0}

    me_raw = compute_mean_excess(claims_ds, thresholds=[1000.0, 3000.0], min_exceedances=10)
    me_2x = compute_mean_excess(claims_ds, thresholds=[2000.0, 6000.0], min_exceedances=10, inflation_index=scale_2x)
    assert np.allclose(me_2x["mean_excess"], 2.0 * me_raw["mean_excess"], rtol=1e-12)
    assert np.allclose(me_2x["ci_half_width"], 2.0 * me_raw["ci_half_width"], rtol=1e-12)

    # Vérification de l'écart-type d'échantillon (ddof=1) dans l'intervalle de confiance de l'excès moyen
    sev_all = claims_ds.column_array("claim_amount") / claims_ds.column_array("claim_number")
    exc_1000 = sev_all[sev_all > 1000.0] - 1000.0
    expected_hw = 1.96 * float(np.std(exc_1000, ddof=1)) / math.sqrt(float(exc_1000.size))
    assert math.isclose(float(me_raw["ci_half_width"][0]), expected_hw, rel_tol=1e-12)

    hill_raw = compute_hill_estimator(claims_ds, min_k=10, max_k=25)
    hill_2x = compute_hill_estimator(claims_ds, min_k=10, max_k=25, inflation_index=scale_2x)
    # L'estimateur de Hill est invariant par changement d'échelle uniforme, et les seuils doublent
    assert np.allclose(hill_2x["hill_estimates"], hill_raw["hill_estimates"], rtol=1e-12)
    assert np.allclose(hill_2x["thresholds"], 2.0 * hill_raw["thresholds"], rtol=1e-12)

    with pytest.raises(ValueError, match="inflation_index"):
        compute_mean_excess(claims_ds, thresholds=[1000.0], min_exceedances=5, inflation_index={2024: 1.0})

def test_transformers_preserve_peril_view(ds: PolicyDataset):
    """Vérifie que les transformateurs conservent la vue for_peril("bi") (colonnes et polices sinistrées)."""
    bi = ds.for_peril("bi")
    train_bi, _ = bi.split_by_purpose()
    expected = train_bi.column_array("claim_number_bi")
    for transformer in (
        DriverAgeCapper(),
        QuantileClipper(lower=0.1, upper=0.9),
        CategoryHarmonizer(),
        MissingValueImputer(),
        UpperBoundCapper(),
    ):
        out = transformer.fit(train_bi).transform_dataset(train_bi)
        assert out._rep_ok()
        assert np.array_equal(out.column_array("claim_number"), expected)
        assert list(out.positive_claim_indices()) == list(train_bi.positive_claim_indices())
