"""Suite de tests vérifiant la cohérence interne des objets (``_rep_ok()``),
la protection des tableaux retournés, le fonctionnement des modèles de
fréquence et de sévérité, ainsi que l'intégration complète de ``actuarial_pricing``.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from actuarial_pricing.analytics import (
    compute_cramers_v_matrix,
    compute_mean_excess,
    compute_pca_diagnostics,
    compute_spearman_matrix,
)
from actuarial_pricing.domain import (
    ClaimOutcome,
    DataQualityError,
    DriverProfile,
    EmptyDatasetError,
    ModelingPhase,
    PolicyDataset,
    PolicyRecord,
    UnfittedModelError,
    VehicleSpec,
    normalize_postcode_2digits,
)
from actuarial_pricing.modeling import (
    BaselineExposureFrequencyModel,
    BaselineMeanSeverityModel,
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
    cross_validate_model,
    evaluate_temporal_stability,
)
from actuarial_pricing.preprocessing import (
    UNSEEN_CATEGORY_TOKEN,
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
)
from actuarial_pricing.pricing import TechnicalTariffEngine

# --------------------------------------------------------------------------- #
# Extrait CSV de 17 lignes (année 2021) issu de Data/Database.csv             #
# --------------------------------------------------------------------------- #
CSV_HEADER = (
    "admi_risk_year;admi_risk_exposure;veh_years_claim_free;claim_nb_tpl_md;claim_nb_tpl_bi;"
    "claim_amt_cut_tpl_md;claim_amt_cut_tpl_bi;veh_age;veh_power;veh_value;veh_weight;cont_seniority;"
    "driv_m_age;driv_y_age;driv_y_add_flg;veh_fuel;veh_make;veh_seats;veh_type;veh_use;"
    "geo_postcode_2digits;id;purpose;geo_postcode_lng;geo_postcode_lat;geo_region_fr;geo_province_fr;geo_munty_fr"
)

CSV_2021_17_ROWS = "\n".join(
    [
        CSV_HEADER,
        "2021;0.93908282;NA;0;0;0;0;1;60;15000;1300;3;57;NA;0;gasoil;citroen;2;van;personal;6000;3093186;train;444.860.264;5.041.627.584;Région wallonne;Hainaut;Charleroi",
        "2021;0.3887748118;NA;0;0;0;0;4;100;27000;1900;9;36;NA;0;gasoil;ford;3;van;personal;6200;2760344;train;452.219.377;5.039.702.925;Région wallonne;Hainaut;Châtelet",
        "2021;0.4134154689;NA;0;0;0;0;4;70;14000;1200;4;29;NA;0;petrol;fiat;5;car;personal;9000;3044473;train;372.540.355;5.106.478.455;Région flamande;Flandre Orientale;Gand",
        "2021;0.3121149897;NA;0;0;0;0;7;60;14000;1000;5;65;NA;0;petrol;renault;5;car;personal;4100;2965508;train;551.215.433;5.058.285.875;Région wallonne;Liège;Seraing",
        "2021;0.2683093771;NA;0;0;0;0;5;130;33000;2700;6;48;NA;0;gasoil;peugeot;2;van;other;9200;2925622;train;409.054.229;5.102.758.693;Région flamande;Flandre Orientale;Termonde",
        "2021;0.2026009582;NA;0;0;0;0;16;80;18000;1400;3;61;NA;0;gasoil;renault;5;car;personal;8800;3102619;train;313.351.682;5.093.688.172;Région flamande;Flandre Occidentale;Roulers",
        "2021;0.6023271732;NA;0;0;0;0;3;70;20000;1200;20;78;NA;NA;petrol;ford;5;car;personal;7800;2641809;train;378.506.137;5.063.492.428;Région wallonne;Hainaut;Ath",
        "2021;0.2765229295;NA;0;0;0;0;3;120;30000;2000;3;35;NA;0;gasoil;ford;2;van;other;7100;3058847;train;417.779.759;5.046.738.381;Région wallonne;Hainaut;La Louvière",
        "2021;0.4216290212;NA;0;0;0;0;3;110;26000;1500;3;42;NA;NA;petrol;ford;5;car;professional;1200;3105535;train;443.165.326;5.084.775.019;Région de Bruxelles-Capitale;Région de Bruxelles-Capitale;Woluwe-Saint-Lambert",
        "2021;0.2792607803;NA;0;0;0;0;12;70;15000;1100;5;31;NA;0;gasoil;volkswagen;5;car;personal;7400;2972169;train;378.711.357;5.038.734.327;Région wallonne;Hainaut;Dour",
        "2021;0.2874743326;NA;0;0;0;0;4;110;36000;1500;12;40;NA;0;gasoil;volkswagen;5;car;professional;7300;2729737;train;378.874.981;5.042.875.533;Région wallonne;Hainaut;Boussu",
        "2021;0.3997262149;NA;0;0;0;0;7;80;25000;1400;9;58;NA;0;gasoil;volkswagen;5;car;personal;7400;2764614;train;378.711.357;5.038.734.327;Région wallonne;Hainaut;Dour",
        "2021;0.5859000684;NA;0;0;0;0;8;80;23000;1500;13;59;NA;0;gasoil;ford;5;car;personal;9100;2717286;train;416.218.686;5.117.081.312;Région flamande;Flandre Orientale;Saint-Nicolas",
        "2021;0.2683093771;NA;0;0;0;0;7;40;14000;1000;8;30;NA;0;petrol;volkswagen;5;car;personal;4000;2879664;train;556.819.583;5.064.723.725;Région wallonne;Liège;Liège",
        "2021;0.1368925394;NA;0;0;0;0;14;50;14000;1000;5;30;NA;0;gasoil;citroen;5;car;personal;6200;2973436;train;452.219.377;5.039.702.925;Région wallonne;Hainaut;Châtelet",
        "2021;0.1505817933;NA;0;0;0;0;7;120;35000;1500;4;28;NA;0;gasoil;bmw;4;car;personal;7000;3041447;train;396.752.151;5.045.602.261;Région wallonne;Hainaut;Mons",
        "2021;0.6324435318;NA;0;0;0;0;5;60;13000;1000;15;81;NA;0;petrol;citroen;5;car;personal;4500;2810623;train;522.266.366;505.087.618;Région wallonne;Liège;Huy",
    ]
)


# =========================================================================== #
# 1. Objets du domaine et normalisation du code postal à 2 chiffres           #
# =========================================================================== #
def test_domain_objects() -> None:
    """Vérifie la cohérence des objets du domaine (``_rep_ok()``) et la
    normalisation du code postal à 2 chiffres sur Charleroi (6000 -> 60) et Huy (4500 -> 45).
    """
    assert normalize_postcode_2digits(6000) == 60
    assert normalize_postcode_2digits(4500) == 45
    assert normalize_postcode_2digits(60) == 60

    for bad_pc in (0, 9, 100, 999, 10000, -10, True):
        with pytest.raises(DataQualityError):
            normalize_postcode_2digits(bad_pc)  # type: ignore[arg-type]

    # Un montant positif avec zéro sinistre lève DataQualityError
    with pytest.raises(DataQualityError):
        ClaimOutcome(claim_number=0, claim_amount=10.0)

    # Les objets valides vérifient _rep_ok() == True et sont immuables
    valid_outcome = ClaimOutcome(claim_number=1, claim_amount=250.0)
    valid_vehicle = VehicleSpec(
        veh_age=3,
        veh_power=75.0,
        veh_value=18000.0,
        veh_weight=1250.0,
        veh_seats=5,
        veh_fuel="petrol",
        veh_make="citroen",
        veh_type="car",
        veh_use="personal",
        veh_years_claim_free=None,
    )
    valid_driver = DriverProfile(driv_m_age=42, driv_y_age=None, driv_y_add_flg=False)
    valid_record = PolicyRecord(
        policy_id=1001,
        purpose="train",
        admi_risk_year=2021,
        admi_risk_exposure=1.0,
        cont_seniority=4,
        geo_postcode_2digits=6000,
        vehicle=valid_vehicle,
        driver=valid_driver,
        outcome=valid_outcome,
    )
    assert valid_outcome._rep_ok() is True
    assert valid_vehicle._rep_ok() is True
    assert valid_driver._rep_ok() is True
    assert valid_record._rep_ok() is True
    assert valid_record.geo_postcode_2digits == 60

    with pytest.raises(dataclasses.FrozenInstanceError):
        valid_record.admi_risk_exposure = 0.5  # type: ignore[misc]


# =========================================================================== #
# 2. Protection des tableaux, colonnes dégénérées et invalidation du cache    #
# =========================================================================== #
def test_dataset_readonly_and_degenerate_columns() -> None:
    """Vérifie la lecture de l'extrait CSV de 17 lignes de 2021, la détection
    automatique des colonnes constantes (0/NA), la protection en lecture seule
    de ``column_array``, l'invalidation du cache lors d'un ajout et l'écrêtage
    de l'âge par ``DriverAgeCapper(18, 80)`` sur la police 2810623 (81 -> 80).
    """
    ds = PolicyDataset.from_csv_text(CSV_2021_17_ROWS)
    assert ds.size() == 17
    assert ds._rep_ok() is True

    # Vérifie les "NA" dans veh_years_claim_free et les trois états de driv_y_add_flg
    assert all(r.vehicle.veh_years_claim_free is None for r in ds)
    assert bool(np.all(np.isnan(ds.column_array("veh_years_claim_free"))))
    assert ds.degenerate_columns() == frozenset({"veh_years_claim_free", "driv_y_age", "driv_y_add_flg"})

    records_by_id = {r.policy_id: r for r in ds}
    assert records_by_id[3093186].driver.driv_y_add_flg is False  # "0" brut
    assert records_by_id[2641809].driver.driv_y_add_flg is None  # "NA" brut
    assert records_by_id[3105535].driver.driv_y_add_flg is None  # "NA" brut
    assert records_by_id[3093186].geo_postcode_2digits == 60
    assert records_by_id[2810623].geo_postcode_2digits == 45

    # Le tableau retourné par column_array est en lecture seule
    arr = ds.column_array("driv_m_age")
    assert not arr.flags.writeable
    with pytest.raises(ValueError):
        arr[0] = 999
    with pytest.raises(ValueError):
        arr.flags.writeable = True

    # Invalidation du cache : l'ajout d'une police met à jour les colonnes mises en cache
    ds_mut = ds.copy()
    _ = ds_mut.column_array("driv_m_age")
    ds_mut.add(dataclasses.replace(ds[0], policy_id=9_999_999))
    assert ds_mut.size() == 18
    assert len(ds_mut.column_array("driv_m_age")) == 18
    assert ds_mut._rep_ok() is True

    # Application de DriverAgeCapper(18, 80) : l'âge 81 de la police 2810623 est ramené à 80
    assert records_by_id[2810623].driver.driv_m_age == 81
    capper = DriverAgeCapper(18, 80).fit(ds)
    assert capper.is_fitted is True
    assert capper._rep_ok() is True

    capped_ds = capper.transform_dataset(ds)
    assert capped_ds._rep_ok() is True
    assert ds._rep_ok() is True

    # Le jeu de données original reste inchangé
    assert {r.policy_id: r for r in ds}[2810623].driver.driv_m_age == 81

    capped_by_id = {r.policy_id: r for r in capped_ds}
    assert capped_by_id[2810623].driver.driv_m_age == 80
    assert capped_by_id[2810623]._rep_ok() is True
    assert int(capped_ds.column_array("driv_m_age").max()) == 80


# =========================================================================== #
# 3. Entraînement des modèles de référence et squelettes des 5 familles       #
# =========================================================================== #
def test_modeling_fit_predict_and_skeletons() -> None:
    """Vérifie les vérifications d'entraînement, le filtrage des polices avec
    sinistre (``claim_number >= 1``) pour la sévérité, et les squelettes des 5 familles.
    """
    base_ds = PolicyDataset.from_csv_text(CSV_2021_17_ROWS)
    records = list(base_ds)
    # Ajout de sinistres positifs sur deux polices distinctes
    records[0] = dataclasses.replace(
        records[0],
        outcome=ClaimOutcome(claim_number=2, claim_amount=1800.0),
    )
    records[1] = dataclasses.replace(
        records[1],
        outcome=ClaimOutcome(claim_number=1, claim_amount=950.0),
    )
    train_ds = PolicyDataset(records)
    assert train_ds._rep_ok() is True

    phase = ModelingPhase.PHASE_1_DRIVER_VEHICLE

    # 3a. Appeler predict() sur un modèle non entraîné lève UnfittedModelError
    unfitted_baseline = BaselineExposureFrequencyModel(phase)
    unfitted_poisson = PoissonGLMFrequencyModel(phase)
    assert unfitted_baseline._rep_ok() is True
    assert unfitted_poisson._rep_ok() is True

    with pytest.raises(UnfittedModelError):
        unfitted_baseline.predict(train_ds)
    with pytest.raises(UnfittedModelError):
        unfitted_poisson.predict(train_ds)

    # 3b. SeverityModel._prepare_training_subset ne conserve que les polices avec claim_number >= 1
    sev_model = BaselineMeanSeverityModel(phase)

    subset_pos = sev_model._prepare_training_subset(train_ds)
    assert subset_pos._rep_ok() is True
    assert subset_pos.size() == 2
    assert [r.policy_id for r in subset_pos] == [records[0].policy_id, records[1].policy_id]
    assert all(r.outcome is not None and r.outcome.claim_number >= 1 for r in subset_pos)

    # 3c. Les 5 squelettes de sévérité restants rejettent un jeu vide et lèvent NotImplementedError sur fit()
    for family_cls in (
        GammaGLMSeverityModel,
        GAMSeverityModel,
        GBMSeverityModel,
        RandomForestSeverityModel,
        NeuralNetSeverityModel,
    ):
        model = family_cls(ModelingPhase.PHASE_3_GEOGRAPHIC)
        assert model._rep_ok() is True
        with pytest.raises(EmptyDatasetError):
            model.fit(PolicyDataset())
        with pytest.raises(NotImplementedError, match="À implémenter dans la phase de modélisation"):
            model.fit(train_ds)

    # 3d. Les modèles de fréquence GBM, Forêt aléatoire et Réseau de neurones sont opérationnels
    for freq_model in (
        GBMFrequencyModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            n_estimators=5,
            min_child_samples=2,
            random_state=42,
        ),
        RandomForestFrequencyModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            n_estimators=5,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=42,
        ),
        NeuralNetFrequencyModel(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            hidden_layers=(4,),
            max_epochs=5,
            batch_size=8,
            random_state=42,
        ),
    ):
        assert freq_model._rep_ok() is True
        with pytest.raises(EmptyDatasetError):
            freq_model.fit(PolicyDataset())
        with pytest.raises(UnfittedModelError):
            freq_model.predict(train_ds)
        fitted_freq = freq_model.fit(train_ds)
        assert fitted_freq.is_fitted is True
        assert fitted_freq._rep_ok() is True
        freq_preds = fitted_freq.predict(train_ds)
        assert freq_preds.shape == (train_ds.size(),)
        assert bool(np.all(np.isfinite(freq_preds) & (freq_preds > 0.0)))

    # 3e. Le GLM de fréquence Poisson est opérationnel sur les 3 phases et respecte l'équilibre global
    glm_freq = PoissonGLMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        include_quadratic_age=True,
        include_interactions=True,
    )
    assert glm_freq._rep_ok() is True
    with pytest.raises(EmptyDatasetError):
        glm_freq.fit(PolicyDataset())
    fitted_glm_freq = glm_freq.fit(train_ds)
    assert fitted_glm_freq.is_fitted is True
    assert fitted_glm_freq._rep_ok() is True
    glm_preds = fitted_glm_freq.predict(train_ds)
    assert glm_preds.shape == (train_ds.size(),)
    assert bool(np.all(glm_preds > 0.0))
    assert bool(np.isclose(np.sum(glm_preds), np.sum(train_ds.column_array("claim_number")), rtol=1e-6))

    # Un modèle de sévérité sur un jeu sans aucun sinistre lève EmptyDatasetError avant même _fit_impl
    gamma_sev = GammaGLMSeverityModel(phase)
    with pytest.raises(EmptyDatasetError):
        gamma_sev.fit(base_ds)

    # Vérification du prétraitement, de l'analyse exploratoire et de la validation croisée
    imputer = MissingValueImputer()
    assert imputer._rep_ok() is True
    with pytest.raises(EmptyDatasetError):
        imputer.fit(PolicyDataset())
    fitted_imputer = imputer.fit(train_ds)
    assert fitted_imputer.is_fitted is True
    assert fitted_imputer._rep_ok() is True
    imputed_ds = fitted_imputer.transform_dataset(train_ds)
    assert imputed_ds._rep_ok() is True
    assert not bool(np.any(np.isnan(imputed_ds.column_array("veh_years_claim_free"))))
    assert bool(np.all(imputed_ds.column_array("flg_missing_ycf") == 1.0))

    corr_res = compute_spearman_matrix(train_ds, ["veh_age", "veh_power"])
    cramers_res = compute_cramers_v_matrix(train_ds, ["veh_make", "veh_fuel", "veh_age"], n_bins=3)
    pca_res = compute_pca_diagnostics(train_ds, ["veh_age", "veh_power"], n_components=2)
    evt_res = compute_mean_excess(train_ds, [500.0, 900.0], min_exceedances=1)
    cv_res = cross_validate_model(
        unfitted_baseline,
        train_ds,
        n_splits=2,
        transformers=(DriverAgeCapper(18, 80), CategoryHarmonizer(), MissingValueImputer()),
        strategy="stratified_kfold",
    )
    stab_res = evaluate_temporal_stability(unfitted_baseline, train_ds)

    assert corr_res._rep_ok() is True
    assert cramers_res._rep_ok() is True
    assert set(pca_res.keys()) == {
        "eigenvalues",
        "explained_variance_ratio",
        "cumulative_variance_ratio",
        "loadings",
        "cos2",
        "condition_indices",
    }
    assert all(not arr.flags.writeable for arr in pca_res.values())
    assert len(evt_res["thresholds"]) == 2
    assert all(not arr.flags.writeable for arr in evt_res.values())
    assert cv_res._rep_ok() is True
    assert 2021 in stab_res and math.isfinite(stab_res[2021])


# =========================================================================== #
# 4. Moteur de tarification de bout en bout                                   #
# =========================================================================== #
def test_tariff_engine_end_to_end() -> None:
    """Vérifie le fonctionnement de bout en bout du moteur de tarification :
    ajustement des modèles de fréquence et de sévérité, harmonisation d'un
    portefeuille ``game`` contenant une marque inconnue ``'byd'``, et vérification
    que ``prime_pure = frequence * severite > 0``.
    """
    base_ds = PolicyDataset.from_csv_text(CSV_2021_17_ROWS)
    train_records = list(base_ds)
    train_records[0] = dataclasses.replace(
        train_records[0],
        outcome=ClaimOutcome(claim_number=1, claim_amount=1250.0),
    )
    train_records[1] = dataclasses.replace(
        train_records[1],
        outcome=ClaimOutcome(claim_number=1, claim_amount=850.0),
    )
    train_ds = PolicyDataset(train_records)

    # Création d'un jeu "game" sans sinistre connu contenant la marque inédite "byd"
    game_records = [
        dataclasses.replace(
            train_records[0],
            policy_id=9_000_001,
            purpose="game",
            outcome=None,
            outcome_bi=None,
            vehicle=dataclasses.replace(train_records[0].vehicle, veh_make="byd"),
        ),
        dataclasses.replace(
            train_records[2],
            policy_id=9_000_002,
            purpose="game",
            outcome=None,
            outcome_bi=None,
        ),
    ]
    game_ds = PolicyDataset(game_records)
    assert train_ds._rep_ok() is True
    assert game_ds._rep_ok() is True

    # Ajustement de CategoryHarmonizer sur train_ds et application sur game_ds
    harmonizer = CategoryHarmonizer().fit(train_ds)
    assert harmonizer.is_fitted is True
    assert harmonizer._rep_ok() is True
    assert "byd" not in harmonizer.known_veh_make

    train_harmonized = harmonizer.transform_dataset(train_ds)
    game_harmonized = harmonizer.transform_dataset(game_ds)
    assert game_harmonized[0].vehicle.veh_make == UNSEEN_CATEGORY_TOKEN == "_OTHER_OR_UNSEEN_"
    assert game_harmonized[1].vehicle.veh_make == "fiat"
    assert game_harmonized._rep_ok() is True

    # Ajustement des modèles de référence de fréquence et de sévérité
    phase = ModelingPhase.PHASE_1_DRIVER_VEHICLE
    freq_model = BaselineExposureFrequencyModel(phase).fit(train_harmonized)
    sev_model = BaselineMeanSeverityModel(phase).fit(train_harmonized)

    for model in (freq_model, sev_model):
        assert model.is_fitted is True
        assert model._rep_ok() is True

    # Création du moteur de tarification et calcul des primes sur game_harmonized
    engine = TechnicalTariffEngine(
        freq_model=freq_model,
        sev_model=sev_model,
        calibration_factor=1.0,
    )
    assert engine._rep_ok() is True

    freq_preds = engine.predict_frequency(game_harmonized)
    sev_preds = engine.predict_severity(game_harmonized)
    tech_premium = engine.predict_technical_premium(game_harmonized)

    assert freq_preds.shape == (game_harmonized.size(),)
    assert sev_preds.shape == (game_harmonized.size(),)
    assert tech_premium.shape == (game_harmonized.size(),)
    assert bool(np.all(freq_preds > 0.0))
    assert bool(np.all(sev_preds > 0.0))
    assert bool(np.all(tech_premium > 0.0))
    np.testing.assert_allclose(tech_premium, freq_preds * sev_preds, rtol=1e-12, atol=1e-12)
