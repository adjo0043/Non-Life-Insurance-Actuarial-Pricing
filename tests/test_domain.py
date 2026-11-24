"""Tests unitaires pour le module ``actuarial_pricing.domain``."""

from __future__ import annotations

import csv
import dataclasses
import io
import math
from pathlib import Path

import numpy as np
import pytest

from actuarial_pricing.domain import (
    EXPOSURE_UPPER_BOUND,
    ClaimOutcome,
    DataQualityError,
    DriverProfile,
    EmptyDatasetError,
    PolicyDataset,
    PolicyRecord,
    VehicleSpec,
    no_dots,
    normalize_postcode_2digits,
    reduce_to,
    to_num,
)
from actuarial_pricing.domain._parsing import parse_exposure

DATA = Path(__file__).resolve().parents[1] / "Data" / "sample_auto_ulb.csv"

HEADER = (
    "admi_risk_year;admi_risk_exposure;veh_years_claim_free;claim_nb_tpl_md;claim_nb_tpl_bi;"
    "claim_amt_cut_tpl_md;claim_amt_cut_tpl_bi;veh_age;veh_power;veh_value;veh_weight;cont_seniority;"
    "driv_m_age;driv_y_age;driv_y_add_flg;veh_fuel;veh_make;veh_seats;veh_type;veh_use;"
    "geo_postcode_2digits;id;purpose;geo_postcode_lng;geo_postcode_lat;geo_region_fr;geo_province_fr;geo_munty_fr"
)
ROWS = [
    "2021;0.93908282;NA;0;0;0;0;1;60;15000;1300;3;57;NA;0;gasoil;citroen;2;van;personal;6000;3093186;train;"
    "444.860.264;5.041.627.584;Région wallonne;Hainaut;Charleroi",
    "2021;0.6023271732;NA;0;0;0;0;3;70;20000;1200;20;78;NA;NA;petrol;ford;5;car;personal;7800;2641809;train;"
    "378.506.137;5.063.492.428;Région wallonne;Hainaut;Ath",
    "2021;0.6324435318;NA;0;0;0;0;5;60;13000;1000;15;81;NA;0;petrol;citroen;5;car;personal;4500;2810623;train;"
    "522.266.366;505.087.618;Région wallonne;Liège;Huy",
    # exposition mal formatée avec plusieurs points, jeune conducteur, sinistre positif
    "2024;10.020.533.881;4;1;1;114.95;22.896.499.999.999.900;2;80;19000;1400;1;45;19;1;petrol;bmw;5;car;personal;"
    "1000;4;train;43.964.932.900.000.000;5.084.775.019;Région de Bruxelles-Capitale;Bruxelles;Bruxelles",
    # ligne game : sinistres masqués
    "2023;0.5;7;NA;NA;NA;NA;4;100;30000;1500;10;60;NA;0;hybrid;volkswagen;5;car;professional;3600;5;game;"
    "549.482.913;5.096.720.579;Région flamande;Limbourg;Genk",
]
TEXT = "\n".join([HEADER, *ROWS])


@pytest.fixture()
def ds() -> PolicyDataset:
    return PolicyDataset.from_csv_text(TEXT)


def _vehicle(**kw) -> VehicleSpec:
    base = dict(
        veh_age=1,
        veh_power=60.0,
        veh_value=15000.0,
        veh_weight=1300.0,
        veh_seats=5,
        veh_fuel="petrol",
        veh_make="ford",
        veh_type="car",
        veh_use="personal",
    )
    return VehicleSpec(**{**base, **kw})


# ----------------------------------------- Nettoyage officiel to_num / reduce_to --
def test_official_csv_cleaning_functions():
    """Vérifie le comportement exact de ``to_num``, ``no_dots`` et ``reduce_to``."""
    for token in ("", "  ", "NA", "NaN", "NULL", "444.860.264"):
        assert to_num(token) is None

    assert to_num("0.93908282") == pytest.approx(0.93908282)
    assert to_num(" 6000 ") == 6000.0

    assert no_dots("444.860.264") == 444860264.0
    assert no_dots("NA") is None

    # Réparation de l'exposition (limit=1.01), de la longitude (limit=6.0) et de la latitude (limit=52.0)
    assert reduce_to("10.020.533.881", 1.01) == pytest.approx(1.0020533881)
    assert reduce_to("1.500.000.000", 1.01) == pytest.approx(0.15)
    assert reduce_to("444.860.264", 6.0) == pytest.approx(4.44860264)
    assert reduce_to("5.041.627.584", 52.0) == pytest.approx(50.41627584)
    assert reduce_to("505.087.618", 52.0) == pytest.approx(50.5087618)
    assert reduce_to("0", 1.01) == 0.0
    assert reduce_to("NA", 1.01) is None

    # parse_exposure ramène les expositions multi-points sous EXPOSURE_UPPER_BOUND = 1.01
    assert parse_exposure("1.500.000.000") == pytest.approx(0.15)
    assert parse_exposure("1.500.000.000") <= EXPOSURE_UPPER_BOUND
    assert parse_exposure("10.020.533.881") == pytest.approx(1.0020533881)
    for bad_exp in (None, "NA", "0", "-0.5"):
        with pytest.raises(DataQualityError):
            parse_exposure(bad_exp)


# ------------------------------------------------------- geo_postcode_2digits --
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (6000, 60),
        (1000, 10),
        (9999, 99),
        (60, 60),
        (10, 10),
        (99, 99),
    ],
)
def test_postcode_2digits_normalisation(raw, expected):
    assert normalize_postcode_2digits(raw) == expected


@pytest.mark.parametrize("bad_postcode", [0, 9, 100, 999, 10000, -60, True])
def test_postcode_2digits_rejects_invalid(bad_postcode):
    with pytest.raises(DataQualityError):
        normalize_postcode_2digits(bad_postcode)  # type: ignore[arg-type]


# --------------------------------------------------------------- ClaimOutcome --
def test_outcome_observers():
    o = ClaimOutcome(2, 3000)
    assert isinstance(o.claim_amount, float)
    assert o.claim_number == 2
    assert o.claim_amount == 3000.0
    assert o.average_severity == 1500.0
    assert o.has_claim is True
    z = ClaimOutcome(0, 0.0)
    assert z.average_severity is None
    assert z.has_claim is False


@pytest.mark.parametrize(
    "args", [(-1, 0.0), (0, 10.0), (1, -1.0), (0, math.nan), (True, 1.0)]
)
def test_outcome_validation(args):
    with pytest.raises(DataQualityError):
        ClaimOutcome(*args)


def test_cap_and_floor_returns_new_outcome():
    o = ClaimOutcome(2, 300_000.0)
    c = o.cap_and_floor(floor=100.0, cap=100_000.0)
    assert c.claim_amount == 200_000.0  # par sinistre : 2 * 100k
    assert o.claim_amount == 300_000.0  # objet original inchangé

    o_small = ClaimOutcome(1, 50.0)
    assert o_small.cap_and_floor(floor=100.0, cap=10_000.0).claim_amount == 100.0

    z = ClaimOutcome(0, 0.0).cap_and_floor(floor=100.0)
    assert z.claim_amount == 0.0  # cohérence conservée
    with pytest.raises(ValueError):
        o.cap_and_floor(floor=10.0, cap=5.0)


# ------------------------------------------------- VehicleSpec / DriverProfile --
def test_vehicle_spec():
    assert _vehicle().veh_years_claim_free is None
    assert _vehicle(veh_value=15000).veh_value == 15000.0
    for bad in ({"veh_value": 0}, {"veh_seats": 0}, {"veh_fuel": ""}, {"veh_years_claim_free": -1}):
        with pytest.raises(DataQualityError):
            _vehicle(**bad)


def test_driver_profile_tristate_and_capping():
    d = DriverProfile(17, 16, True)
    c = d.with_capped_age()
    assert (c.driv_m_age, c.driv_y_age, c.driv_y_add_flg) == (18, 18, True)
    assert DriverProfile(85, None, None).with_capped_age(18, 80).driv_m_age == 80
    with pytest.raises(DataQualityError):
        DriverProfile(40, 20, False)  # âge renseigné mais indicateur jeune conducteur à False
    with pytest.raises(DataQualityError):
        DriverProfile(40, None, True)
    with pytest.raises(ValueError):
        d.with_capped_age(50, 40)


# --------------------------------------------------------------- PolicyRecord --
def test_policy_from_csv_row(ds):
    r = ds[0]
    assert r.policy_id == 3093186 and r.purpose == "train"
    assert r.driver.driv_y_add_flg is False and ds[1].driver.driv_y_add_flg is None
    assert r.outcome == ClaimOutcome(0, 0.0)
    assert r.geo_postcode_2digits == 60
    assert not hasattr(r, "geo")


def test_policy_corrupted_tokens(ds):
    r = ds[3]
    assert math.isclose(r.admi_risk_exposure, 1.0020533881)
    assert math.isclose(r.outcome.claim_amount, 114.95, rel_tol=1e-12)
    assert math.isclose(r.claim_to_vehicle_value_ratio(), 114.95 / 19000)
    assert r.driver.driv_y_age == 19 and r.driver.driv_y_add_flg is True
    assert r.geo_postcode_2digits == 10


def test_policy_bodily_injury_outcome(ds):
    """Vérifie la lecture du bloc RC corporel (BI) à côté du bloc RC matériel (MD)."""
    assert ds[0].outcome_bi == ClaimOutcome(0, 0.0)
    # Montant BI corrompu à 12 décimales réparé par parse_amount
    assert ds[3].outcome_bi.claim_number == 1
    assert math.isclose(ds[3].outcome_bi.claim_amount, 22896.5, rel_tol=1e-12)
    assert ds[4].outcome_bi is None  # game
    with pytest.raises(DataQualityError):
        dataclasses.replace(ds[4], outcome_bi=ClaimOutcome(0, 0.0))
    # _clone_trusted conserve le bloc BI
    assert ds.with_exposure(1.0)[3].outcome_bi == ds[3].outcome_bi

    bi_n = ds.column_array("claim_number_bi")
    assert list(bi_n[:4]) == [0.0, 0.0, 0.0, 1.0] and np.isnan(bi_n[4])
    assert np.array_equal(ds.column_array("claim_nb_tpl_bi")[:4], bi_n[:4])
    assert math.isclose(float(ds.column_array("claim_amt_cut_tpl_bi")[3]), 22896.5, rel_tol=1e-12)

    # Bloc BI partiellement manquant ou colonne BI absente : rejet
    row = ROWS[0].split(";")
    row[6] = "NA"
    with pytest.raises(DataQualityError, match="partially missing"):
        PolicyDataset.from_csv_text("\n".join([HEADER, ";".join(row)]))
    header_no_bi = HEADER.replace("claim_nb_tpl_bi;", "")
    row_no_bi = ROWS[0].split(";")
    del row_no_bi[4]
    with pytest.raises(DataQualityError, match="missing required columns"):
        PolicyDataset.from_csv_text("\n".join([header_no_bi, ";".join(row_no_bi)]))


def test_dataset_for_peril_view(ds):
    """Vérifie que for_peril("bi") bascule claim_number / claim_amount et tous les filtres sur le péril BI."""
    # Police avec un sinistre corporel sans sinistre matériel
    bi_only = dataclasses.replace(ds[0], policy_id=8, outcome_bi=ClaimOutcome(1, 500.0))
    base = PolicyDataset([*ds, bi_only])
    assert [r.policy_id for r in base.filter_positive_claims()] == [4]

    bi = base.for_peril("bi")
    assert bi._rep_ok()
    assert list(bi.positive_claim_indices()) == [3, 5]
    assert [r.policy_id for r in bi.filter_positive_claims()] == [4, 8]
    assert float(bi.column_array("claim_amount")[5]) == 500.0
    # Les colonnes par péril ne dépendent pas de la vue
    assert np.array_equal(bi.column_array("claim_nb_tpl_md"), base.column_array("claim_number"), equal_nan=True)
    assert np.array_equal(bi.column_array("claim_number"), base.column_array("claim_number_bi"), equal_nan=True)

    # La vue suit les découpages et les copies
    train_bi, game_bi = bi.split_by_purpose()
    assert list(train_bi.column_array("claim_number")) == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert np.isnan(game_bi.column_array("claim_number")).all()
    sub = bi.subset_by_indices([5, 0])
    assert list(sub.column_array("claim_number")) == [1.0, 0.0]
    assert [r.policy_id for r in sub.filter_positive_claims()] == [8]
    assert list(bi.with_exposure(1.0).positive_claim_indices()) == [3, 5]
    assert list(bi.copy().positive_claim_indices()) == [3, 5]

    # Retour au péril matériel
    md = bi.for_peril("md")
    assert np.array_equal(md.column_array("claim_number"), base.column_array("claim_number"), equal_nan=True)
    assert list(md.positive_claim_indices()) == [3]
    with pytest.raises(ValueError):
        base.for_peril("total")  # type: ignore[arg-type]


def test_policy_game_forces_outcome_to_none(ds):
    g = ds[4]
    assert g.outcome is None and g.claim_to_vehicle_value_ratio() is None
    with pytest.raises(DataQualityError):
        dataclasses.replace(g, outcome=ClaimOutcome(0, 0.0))

    # Même si des valeurs de sinistres figurent dans le CSV brut pour une ligne game, outcome est forcé à None
    game_with_claims = (
        "2023;0.5;7;2;1;1500.0;800.0;4;100;30000;1500;10;60;NA;0;hybrid;volkswagen;5;car;professional;3600;99;game;"
        "549.482.913;5.096.720.579;Région flamande;Limbourg;Genk"
    )
    ds_forced = PolicyDataset.from_csv_text("\n".join([HEADER, game_with_claims]))
    assert ds_forced[0].purpose == "game"
    assert ds_forced[0].outcome is None
    assert ds_forced[0].outcome_bi is None


def test_policy_partial_claims_rejected():
    row = ROWS[0].split(";")
    row[3] = "NA"
    with pytest.raises(DataQualityError, match="partially missing"):
        PolicyDataset.from_csv_text("\n".join([HEADER, ";".join(row)]))


# -------------------------------------------------------------- PolicyDataset --
def test_dataset_creators_and_errors(ds):
    assert len(ds) == 5 and 3093186 in ds and 999 not in ds
    with pytest.raises(EmptyDatasetError):
        PolicyDataset.from_csv_text(HEADER)
    with pytest.raises(DataQualityError, match="duplicate"):
        PolicyDataset.from_csv_text("\n".join([HEADER, ROWS[0], ROWS[0]]))
    with pytest.raises(DataQualityError, match=r"<text>:2"):
        PolicyDataset.from_csv_text("\n".join([HEADER, ROWS[0].replace(";6000;", ";xyz;")]))


def test_dataset_subsets_and_degenerate_columns(ds):
    train, game = ds.split_by_purpose()
    assert (len(train), len(game)) == (4, 1)
    assert [r.policy_id for r in ds.filter_positive_claims()] == [4]
    assert len(ds.filter_positive_claims()) == 1
    sub = ds.subset_by_indices(np.array([4, 0]))
    assert [r.policy_id for r in sub] == [5, 3093186]
    with pytest.raises(ValueError):
        ds.subset_by_indices([0, 0])
    with pytest.raises(IndexError):
        ds.subset_by_indices([5])
    cp = ds.copy()
    cp.add(dataclasses.replace(ds[0], policy_id=42))
    assert len(cp) == 6 and len(ds) == 5

    # Les 3 premières lignes (2021) n'ont que des NA/0 dans veh_years_claim_free, driv_y_age et driv_y_add_flg
    ds_2021 = ds.subset_by_indices([0, 1, 2])
    deg = ds_2021.degenerate_columns()
    assert {"veh_years_claim_free", "driv_y_age", "driv_y_add_flg"} <= deg

    # Colonnes numériques constantes non nulles détectées par degenerate_columns
    rec_a = ds[0]
    rec_b = dataclasses.replace(ds[0], policy_id=999_991, admi_risk_exposure=0.5)
    ds_const = PolicyDataset([rec_a, rec_b])
    deg_const = ds_const.degenerate_columns()
    assert {
        "driv_m_age",
        "veh_age",
        "veh_power",
        "veh_value",
        "veh_weight",
        "veh_seats",
        "cont_seniority",
        "geo_postcode_2digits",
    } <= deg_const
    assert "veh_make" not in PolicyDataset().degenerate_columns() - PolicyDataset().degenerate_columns()
    assert len(PolicyDataset().degenerate_columns()) == 15


def test_dataset_with_exposure_risk_year_and_observers(ds):
    """Vérifie with_exposure, with_risk_year, available_columns et positive_claim_indices."""
    # available_columns
    avail = PolicyDataset.available_columns()
    assert isinstance(avail, tuple) and len(avail) > 0
    assert {"id", "admi_risk_exposure", "admi_risk_year", "claim_number", "claim_amount", "flg_missing_ycf"} <= set(avail)
    for col in avail:
        arr = ds.column_array(col)
        assert len(arr) == len(ds) and not arr.flags.writeable

    # positive_claim_indices
    pos_idx = ds.positive_claim_indices()
    assert list(pos_idx) == [3]
    assert not pos_idx.flags.writeable
    with pytest.raises(ValueError):
        pos_idx[0] = 0

    # with_exposure
    _ = ds.column_array("flg_missing_ycf")
    ds_unit = ds.with_exposure(1.0)
    assert ds_unit._rep_ok()
    assert np.allclose(ds_unit.column_array("admi_risk_exposure"), 1.0)
    assert all(r.admi_risk_exposure == 1.0 for r in ds_unit)
    assert ds.column_array("admi_risk_exposure")[0] == pytest.approx(0.93908282)
    assert np.array_equal(ds_unit.column_array("flg_missing_ycf"), ds.column_array("flg_missing_ycf"))
    for bad_exp in (0.0, -0.5, 1.5, True):
        with pytest.raises(ValueError):
            ds.with_exposure(bad_exp)  # type: ignore[arg-type]

    # with_risk_year
    ds_2024 = ds.with_risk_year(2024)
    assert ds_2024._rep_ok()
    assert np.all(ds_2024.column_array("admi_risk_year") == 2024)
    assert all(r.admi_risk_year == 2024 for r in ds_2024)
    assert ds.column_array("admi_risk_year")[0] == 2021
    for bad_yr in (1800, 2200, True, "2024"):
        with pytest.raises(ValueError):
            ds.with_risk_year(bad_yr)  # type: ignore[arg-type]


def test_column_array_is_read_only(ds):
    expo = ds.column_array("admi_risk_exposure")
    assert expo.dtype == np.float64 and not expo.flags.writeable
    with pytest.raises(ValueError):
        expo[0] = 99.0
    with pytest.raises(ValueError):
        expo.flags.writeable = True  # le tableau sous-jacent est aussi figé
    assert ds.column_array("admi_risk_exposure")[0] == pytest.approx(0.93908282)
    assert np.isnan(ds.column_array("claim_number")[4])  # game -> inconnu
    assert list(ds.column_array("geo_postcode_2digits")) == [60, 78, 45, 10, 36]
    assert ds.column_array("veh_make")[0] == "citroen"
    with pytest.raises(KeyError):
        ds.column_array("nope")
    with pytest.raises(KeyError):
        ds.column_array("geo_postcode_lng")


def test_mutation_invalidates_caches_and_iterators(ds):
    assert len(ds.column_array("id")) == 5
    ds.add(dataclasses.replace(ds[0], policy_id=7))
    assert len(ds.column_array("id")) == 6
    with pytest.raises(DataQualityError):
        ds.add(ds[0])
    with pytest.raises(RuntimeError):
        for r in ds:
            ds.add(dataclasses.replace(r, policy_id=r.policy_id + 10_000_000))


# ------------------------------------------------------------ base complète --
@pytest.mark.skipif(not DATA.exists(), reason="Data/sample_auto_ulb.csv non disponible")
def test_full_database_loads(full_dataset: PolicyDataset):
    ds = full_dataset
    assert len(ds) == 170_318
    train, game = ds.split_by_purpose()
    assert (len(train), len(game)) == (127_745, 42_573)
    assert len(ds.filter_positive_claims()) == 3_059
    assert len(ds.for_peril("bi").filter_positive_claims()) == 229
    train_bi = train.for_peril("bi")
    assert float(train_bi.column_array("claim_amount").max()) == 100_000.0
    assert ds.column_array("admi_risk_exposure").max() <= 1.01
    postcodes = ds.column_array("geo_postcode_2digits")
    assert postcodes.min() >= 10 and postcodes.max() <= 99


def test_fast_csv_loader_matches_record_parser():
    """Vérifie l'équivalence exacte entre le lecteur rapide de PolicyDataset et PolicyRecord.from_csv_row."""
    extra_row = (
        " 2022 ; 1.0 ; 0 ; 0 ; 0 ; 0.0 ; 0 ; 2 ; 75.0 ; 22000.0 ; 1350 ; 4 ; 42 ; NA ; 0 ;"
        " petrol ; renault ; 5 ; car ; personal ; 6000 ; 999999 ; train ;"
        " 444.860.264 ; 5.041.627.584 ; Région wallonne ; Hainaut ; Charleroi"
    )
    csv_text = "\n".join([HEADER, *ROWS, extra_row])
    ds_loaded = PolicyDataset.from_csv_text(csv_text)

    reader = csv.DictReader(io.StringIO(csv_text), delimiter=";")
    expected = [PolicyRecord.from_csv_row(row) for row in reader]
    assert list(ds_loaded) == expected
    assert ds_loaded._rep_ok()

    # Vérifie le maintien exact des diagnostics de ligne sur données invalides et doublons
    with pytest.raises(DataQualityError, match=r"<text>:3: duplicate policy id 3093186 \(first at line 2\)"):
        PolicyDataset.from_csv_text("\n".join([HEADER, ROWS[0], ROWS[0]]))
    bad_partial = ROWS[0].split(";")
    bad_partial[5] = "NA"
    with pytest.raises(DataQualityError, match=r"<text>:2: policy id=3093186: partially missing claim block"):
        PolicyDataset.from_csv_text("\n".join([HEADER, ";".join(bad_partial)]))
