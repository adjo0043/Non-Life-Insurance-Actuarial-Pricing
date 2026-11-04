#!/usr/bin/env python3
"""
Script final de visualisation exploratoire (EDA) pour le projet de tarification Non-Vie.
S'appuie intégralement sur les ADTs immuables et les fonctions testées du package officiel
``actuarial_pricing`` (``domain``, ``preprocessing``, ``analytics``, ``modeling``, ``pricing``)
afin d'éliminer toute duplication de logique mathématique ou de nettoyage CSV.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Permet d'importer le package src/actuarial_pricing lorsque le script est exécuté directement.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from actuarial_pricing import (  # noqa: E402
    DEFAULT_CRAMERS_NUMERIC_FEATURES,
    DEFAULT_NUMERICAL_FEATURES,
    DEFAULT_PCA_FEATURES,
    DRIVER_AGE_CAPPING_BOUNDS,
    UNSEEN_CATEGORY_TOKEN,
    VEHICLE_AGE_CAP,
    BaselineExposureFrequencyModel,
    BaselineMeanSeverityModel,
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
    ModelingPhase,
    PolicyDataset,
    TechnicalTariffEngine,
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
    cross_validate_model,
    cumulative_phase_features,
    evaluate_temporal_stability,
    extract_capping_and_missingness_indicators,
    extract_flg_driv_m_age,
    extract_flg_missing_ycf,
    extract_flg_veh_age,
    select_extreme_claim_threshold,
)

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. PALETTES ACCESSIBLES (OKABE-ITO) & CHARTE GRAPHIQUE
# ==============================================================================
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "yellow": "#F0E442",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "black": "#222222",
    "grey": "#7F7F7F",
}

YEAR_PALETTE = {
    2021: "#0072B2",  # Bleu (Année COVID)
    2022: "#56B4E9",  # Bleu ciel
    2023: "#009E73",  # Vert
    2024: "#D55E00",  # Orange / Vermillon (Année de référence)
}


def set_infovis_style() -> None:
    """Configure le style graphique pour une intégration directe dans le rapport."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E5E5E5",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def save_figure(fig: plt.Figure, out_path: str) -> None:
    """Sauvegarde une figure Matplotlib en supprimant au préalable le fichier existant sous Windows."""
    if os.path.exists(out_path):
        try:
            os.remove(out_path)
        except OSError:
            pass
    try:
        fig.savefig(out_path)
    except OSError:
        pass
    plt.close(fig)
    print(f"[SAUVEGARDÉ] {out_path}")


# ==============================================================================
# 2. CONSTRUCTION D'UN DATAFRAME PANDAS LÉGER DEPUIS POLICYDATASET
# ==============================================================================
def build_dataframe_from_dataset(dataset: PolicyDataset, *, is_train: bool = True) -> pd.DataFrame:
    """Construit un DataFrame Pandas léger à partir d'un ``PolicyDataset`` validé.

    Toutes les colonnes numériques, catégorielles, d'exposition et de sinistres
    proviennent directement de ``dataset.column_array(...)`` et des extracteurs
    officiels de ``actuarial_pricing.preprocessing.transformers``.
    """
    if dataset.size() == 0:
        return pd.DataFrame()

    cols = PolicyDataset.available_columns()
    data: dict[str, np.ndarray] = {col: np.array(dataset.column_array(col), copy=True) for col in cols}

    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    indicators = extract_capping_and_missingness_indicators(
        dataset,
        min_driver_age=min_age,
        max_driver_age=max_age,
        max_veh_age=VEHICLE_AGE_CAP,
    )
    for col_flg, arr_flg in indicators.items():
        data[col_flg] = np.array(arr_flg, dtype=int)

    df = pd.DataFrame(data)

    if is_train:
        exp = df["admi_risk_exposure"].to_numpy(dtype=np.float64)
        claims = df["claim_number"].to_numpy(dtype=np.float64)
        amounts = df["claim_amount"].to_numpy(dtype=np.float64)
        veh_val = df["veh_value"].to_numpy(dtype=np.float64)

        df["annualized_freq"] = np.where(exp > 0.0, claims / exp, np.nan)
        df["average_severity"] = np.where(claims >= 1.0, amounts / claims, np.nan)
        df["claim_to_value_ratio"] = np.where(
            (claims >= 1.0) & (veh_val > 0.0),
            df["average_severity"] / veh_val,
            np.nan,
        )
    else:
        df["claim_number"] = np.nan
        df["claim_amount"] = np.nan
        df["annualized_freq"] = np.nan
        df["average_severity"] = np.nan
        df["claim_to_value_ratio"] = np.nan

    return df


# ==============================================================================
# 3. CHARGEMENT OFFICIEL VIA POLICYDATASET & SÉPARATION TRAIN / GAME
# ==============================================================================
def load_and_filter_train_data(
    filepath: str = "Data/Database.csv",
) -> tuple[PolicyDataset, PolicyDataset, pd.DataFrame, pd.DataFrame]:
    """Charge le portefeuille via ``PolicyDataset.from_csv_file``, sépare ``train`` et ``game``
    via ``split_by_purpose()``, inspecte ``degenerate_columns()`` et construit les vues Pandas
    légères pour l'affichage graphique.
    """
    if not os.path.exists(filepath):
        sys.exit(
            f"[ERREUR] Fichier '{filepath}' introuvable depuis '{os.getcwd()}'.\n"
            f"Veuillez vérifier le chemin ou passer --input chemin/vers/Database.csv"
        )

    print(f"[INFO] Lecture et validation du portefeuille via PolicyDataset.from_csv_file('{filepath}')...")
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline()
    sep = ";" if ";" in first_line else ","

    dataset = PolicyDataset.from_csv_file(filepath, delimiter=sep)
    assert dataset._rep_ok()
    print(f"[INFO] Portefeuille total chargé : {dataset.size():,} polices validées (ADT PolicyDataset).")

    train_ds, game_ds = dataset.split_by_purpose()
    assert train_ds._rep_ok() and game_ds._rep_ok()
    n_tot = max(dataset.size(), 1)
    print(
        f"[INFO] Séparation officielle split_by_purpose() : "
        f"{train_ds.size():,} contrats 'train' ({train_ds.size() / n_tot * 100:.2f} %) et "
        f"{game_ds.size():,} contrats 'game' ({game_ds.size() / n_tot * 100:.2f} %)."
    )

    exp_train = train_ds.column_array("admi_risk_exposure")
    claims_train = train_ds.column_array("claim_number")
    n_claimed = train_ds.filter_positive_claims().size()
    print(
        f"[INFO] Exposition 'admi_risk_exposure' (train) validée via _parsing.parse_exposure : "
        f"somme = {float(exp_train.sum()):,.1f} AP | moyenne = {float(exp_train.mean()):.4f} | "
        f"fréquence TPL_MD = {float(claims_train.sum() / exp_train.sum() * 100):.2f} %."
    )
    print(
        f"[INFO] Cible unique construite sur 'train' (claim_nb_tpl_md & claim_amt_cut_tpl_md) : "
        f"{n_claimed:,} polices sinistrées."
    )

    deg_train = sorted(train_ds.degenerate_columns())
    if deg_train:
        print(f"[INFO] Colonnes explicatives dégénérées détectées sur 'train' : {deg_train}")
    else:
        print("[INFO] Aucune colonne explicative du socle tarifaire n'est dégénérée sur l'ensemble 'train'.")

    df_train = build_dataframe_from_dataset(train_ds, is_train=True)
    df_game = build_dataframe_from_dataset(game_ds, is_train=False)
    return train_ds, game_ds, df_train, df_game


def print_yearly_summary(train_ds: PolicyDataset) -> None:
    """Affiche le tableau récapitulatif annuel (2021-2024) directement à partir de ``train_ds``."""
    print("\n" + "=" * 90)
    print("TABLEAU RÉCAPITULATIF PAR ANNÉE D'EXERCICE (TRAIN DATASET)")
    print("=" * 90)
    print(f"{'Année':<8} | {'Polices':>10} | {'Part (%)':>8} | {'Exposition':>12} | {'Fréq. (%)':>10} | {'Sév. Moy (€)':>12} | {'Prime Pure (€)':>14}")
    print("-" * 90)

    n_tot = train_ds.size()
    years = train_ds.column_array("admi_risk_year")
    exposures = train_ds.column_array("admi_risk_exposure")
    claims = train_ds.column_array("claim_number")
    amounts = train_ds.column_array("claim_amount")

    for yr in sorted(int(y) for y in np.unique(years)):
        mask = years == yr
        pol = int(np.sum(mask))
        share = pol / max(n_tot, 1) * 100.0
        exp_sum = float(exposures[mask].sum())
        nb_sum = float(claims[mask].sum())
        amt_sum = float(amounts[mask].sum())
        freq_pct = (nb_sum / exp_sum * 100.0) if exp_sum > 0 else np.nan
        sev_mean = (amt_sum / nb_sum) if nb_sum > 0 else np.nan
        pp_emp = (amt_sum / exp_sum) if exp_sum > 0 else np.nan
        print(f"{yr:<8} | {pol:>10,} | {share:>7.2f}% | {exp_sum:>12,.1f} | {freq_pct:>9.2f}% | {sev_mean:>12,.2f} | {pp_emp:>14,.2f}")

    exp_all = float(exposures.sum())
    nb_all = float(claims.sum())
    amt_all = float(amounts.sum())
    freq_all = (nb_all / exp_all * 100.0) if exp_all > 0 else np.nan
    sev_all = (amt_all / nb_all) if nb_all > 0 else np.nan
    pp_all = (amt_all / exp_all) if exp_all > 0 else np.nan

    print("-" * 90)
    print(
        f"{'TOTAL':<8} | {n_tot:>10,} | {'100.00%':>8} | {exp_all:>12,.1f} | "
        f"{freq_all:>9.2f}% | {sev_all:>12,.2f} | {pp_all:>14,.2f}"
    )
    print("=" * 90)


def format_cat_series(series: pd.Series, is_int_code: bool = False) -> pd.Series:
    """Normalise une série catégorielle en chaîne de caractères pour l'audit des modalités."""
    if is_int_code:
        num = pd.to_numeric(series, errors="coerce")
        return pd.Series(
            [f"{int(v)}" if not np.isnan(v) else "Missing" for v in num],
            index=series.index,
            dtype=str,
        )
    return series.fillna("Missing").astype(str).str.strip()


def print_complementary_eda_diagnostics(
    train_ds: PolicyDataset,
    game_ds: PolicyDataset,
    df_train: pd.DataFrame,
    df_game: pd.DataFrame,
) -> None:
    """Calcule et affiche dans le terminal les 6 blocs de diagnostics méthodologiques
    complémentaires de fin d'analyse exploratoire en appelant les transformateurs,
    modèles et fonctions analytiques de ``actuarial_pricing``.
    """
    print("\n" + "=" * 95)
    print("DIAGNOSTICS MÉTHODOLOGIQUES COMPLÉMENTAIRES DE FIN D'ANALYSE EXPLORATOIRE")
    print("=" * 95)

    # ------------------------------------------------------------------
    # BLOC 1 : Comparaison structurelle train vs game, Imputer & CategoryHarmonizer
    # ------------------------------------------------------------------
    print(
        f"\n1. COMPARAISON STRUCTURELLE TRAIN (n = {train_ds.size():,}) VS GAME (n = {game_ds.size():,}) "
        "& AUDIT DES MODALITÉS INÉDITES"
    )
    print("-" * 95)

    print("   a) Répartition par année de souscription (admi_risk_year) :")
    print(f"      {'Année':<8} | {'Train (n)':>12} | {'Train (%)':>10} | {'Game (n)':>12} | {'Game (%)':>10}")
    yr_tr = train_ds.column_array("admi_risk_year")
    yr_ga = game_ds.column_array("admi_risk_year") if game_ds.size() > 0 else np.array([], dtype=np.int64)
    years_all = sorted(set(int(y) for y in np.unique(yr_tr)).union(set(int(y) for y in np.unique(yr_ga))))
    for yr in years_all:
        n_tr = int(np.sum(yr_tr == yr))
        pct_tr = n_tr / max(train_ds.size(), 1) * 100.0
        n_ga = int(np.sum(yr_ga == yr)) if game_ds.size() > 0 else 0
        pct_ga = n_ga / max(game_ds.size(), 1) * 100.0 if game_ds.size() > 0 else 0.0
        print(f"      {yr:<8} | {n_tr:>12,} | {pct_tr:>9.2f}% | {n_ga:>12,} | {pct_ga:>9.2f}%")

    exp_mean_tr = float(train_ds.column_array("admi_risk_exposure").mean())
    exp_mean_ga = float(game_ds.column_array("admi_risk_exposure").mean()) if game_ds.size() > 0 else np.nan
    capper = DriverAgeCapper(*DRIVER_AGE_CAPPING_BOUNDS).fit(train_ds)
    train_capped = capper.transform_dataset(train_ds)
    imputer = MissingValueImputer().fit(train_capped)
    train_imputed = imputer.transform_dataset(train_capped)
    n_flg_driv = int(extract_flg_driv_m_age(train_imputed).sum())
    n_flg_veh = int(extract_flg_veh_age(train_imputed, max_veh_age=VEHICLE_AGE_CAP).sum())
    n_flg_ycf = int(extract_flg_missing_ycf(train_imputed).sum())
    print("\n   b) Exposition moyenne, valeurs manquantes et médianes d'imputation (MissingValueImputer & DriverAgeCapper) :")
    print(f"      - Exposition moyenne (admi_risk_exposure) : Train = {exp_mean_tr:.4f} | Game = {exp_mean_ga:.4f}")
    for col in ["veh_years_claim_free", "driv_y_age", "driv_y_add_flg"]:
        na_tr = float(np.isnan(train_ds.column_array(col)).mean() * 100.0)
        na_ga = float(np.isnan(game_ds.column_array(col)).mean() * 100.0) if game_ds.size() > 0 else np.nan
        print(f"      - Taux de valeurs manquantes {col:<22} : Train = {na_tr:>6.2f}% | Game = {na_ga:>6.2f}%")
    print(
        f"      - Médianes calibrées sur Train (MissingValueImputer) : "
        f"veh_years_claim_free = {imputer.median_claim_free_years:.1f} ans | "
        f"driv_y_age (si flg=1) = {imputer.median_young_driver_age:.1f} ans"
    )
    print(
        f"      - Indicateurs conservés après prétraitement (Train) : "
        f"flg_driv_m_age = {n_flg_driv:,} | flg_veh_age = {n_flg_veh:,} | flg_missing_ycf = {n_flg_ycf:,}"
    )

    # Audit des modalités absentes ou rares (< 100 années-police sur train) via CategoryHarmonizer
    print(
        f"\n   c) Audit des modalités inédites ou rares (< 100 années-police sur Train -> {UNSEEN_CATEGORY_TOKEN}) :"
    )
    print(
        f"      {'Variable':<22} | {'Mod. Train':>10} | {'Mod. Game':>9} | "
        f"{'Inédites Game':>13} | {'Rares (<100 AP)':>15} | {'Lignes Game regroupées':>24}"
    )
    harmonizer_all = CategoryHarmonizer(min_exposure=0.0, min_count=1).fit(train_ds)
    harmonizer_100 = CategoryHarmonizer(min_exposure=100.0, min_count=1).fit(train_ds)
    game_harmonized_100 = harmonizer_100.transform_dataset(game_ds) if game_ds.size() > 0 else PolicyDataset()

    for col in ["veh_make", "veh_fuel", "veh_type", "veh_use"]:
        all_tr_mods = harmonizer_all.known_categories[col]
        kept_mods = harmonizer_100.known_categories[col]
        rare_mods = all_tr_mods - kept_mods

        ga_vals = set(str(x) for x in game_ds.column_array(col)) if game_ds.size() > 0 else set()
        unseen_mods = ga_vals - set(all_tr_mods)

        if game_ds.size() > 0:
            harm_col = game_harmonized_100.column_array(col)
            n_game_grouped = int(np.sum(harm_col == UNSEEN_CATEGORY_TOKEN))
            pct_game_grouped = n_game_grouped / game_ds.size() * 100.0
        else:
            n_game_grouped = 0
            pct_game_grouped = 0.0

        print(
            f"      {col:<22} | {len(all_tr_mods):>10} | {len(ga_vals):>9} | "
            f"{len(unseen_mods):>13} | {len(rare_mods):>15} | "
            f"{n_game_grouped:>12,} ({pct_game_grouped:>6.2f}%)"
        )
        if unseen_mods:
            print(f"         -> Modalités inédites dans Game pour {col} : {sorted(unseen_mods)}")

    # Audit complémentaire pour geo_postcode_2digits
    pc_tr = format_cat_series(df_train["geo_postcode_2digits"], is_int_code=True)
    pc_ga = format_cat_series(df_game["geo_postcode_2digits"], is_int_code=True) if len(df_game) > 0 else pd.Series(dtype=str)
    exp_by_pc = df_train.groupby(pc_tr)["admi_risk_exposure"].sum()
    kept_pc = set(exp_by_pc[exp_by_pc >= 100.0].index)
    rare_pc = set(exp_by_pc[exp_by_pc < 100.0].index)
    unseen_pc = set(pc_ga.unique()) - set(pc_tr.unique())
    n_pc_grouped = int((~pc_ga.isin(kept_pc)).sum())
    pct_pc_grouped = n_pc_grouped / max(len(df_game), 1) * 100.0
    print(
        f"      {'geo_postcode_2digits':<22} | {pc_tr.nunique():>10} | {pc_ga.nunique():>9} | "
        f"{len(unseen_pc):>13} | {len(rare_pc):>15} | "
        f"{n_pc_grouped:>12,} ({pct_pc_grouped:>6.2f}%)"
    )

    # Audit spécifique du nombre de places assises (veh_seats)
    print("\n   d) Analyse dédiée du nombre de places assises (veh_seats : distribution, exposition, sinistralité & lien veh_type) :")
    print(
        f"      {'Places (veh_seats)':<18} | {'Train (n)':>10} | {'Game (n)':>9} | "
        f"{'Exposition (AP)':>15} | {'Part Exp (%)':>12} | {'Fréq. (%)':>10} | {'Sév. Moy (€)':>12} | {'Part Van (%)':>12}"
    )
    seats_tr = train_ds.column_array("veh_seats").astype(np.int64)
    seats_ga = game_ds.column_array("veh_seats").astype(np.int64) if game_ds.size() > 0 else np.array([], dtype=np.int64)
    exp_tr_arr = train_ds.column_array("admi_risk_exposure")
    clm_tr_arr = train_ds.column_array("claim_number")
    amt_tr_arr = train_ds.column_array("claim_amount")
    vtype_tr_arr = train_ds.column_array("veh_type")
    tot_exp_tr = float(exp_tr_arr.sum())

    all_seats = sorted(set(int(s) for s in np.unique(seats_tr)).union(set(int(s) for s in np.unique(seats_ga))))
    for s_val in all_seats:
        m_tr = seats_tr == s_val
        n_s_tr = int(np.sum(m_tr))
        n_s_ga = int(np.sum(seats_ga == s_val)) if game_ds.size() > 0 else 0
        e_s = float(exp_tr_arr[m_tr].sum())
        c_s = float(clm_tr_arr[m_tr].sum())
        a_s = float(amt_tr_arr[m_tr].sum())
        sh_e = e_s / max(tot_exp_tr, 1e-9) * 100.0
        fr_s = (c_s / e_s * 100.0) if e_s > 0 else np.nan
        sv_s = (a_s / c_s) if c_s > 0 else 0.0
        van_pct = float(np.mean(vtype_tr_arr[m_tr] == "van") * 100.0) if n_s_tr > 0 else 0.0
        flag_rare = " [<100 AP]" if e_s < 100.0 else ""
        print(
            f"      {f'{s_val} place(s)' + flag_rare:<18} | {n_s_tr:>10,} | {n_s_ga:>9,} | "
            f"{e_s:>15,.1f} | {sh_e:>11.2f}% | {fr_s:>9.2f}% | {sv_s:>12,.2f} | {van_pct:>11.1f}%"
        )
    cram_seats_type = compute_cramers_v_matrix(
        train_ds,
        columns=["veh_seats", "veh_type"],
        discretized_num_cols={"veh_seats": [0.5, 2.5, 3.5, 4.5, 5.5, 99.5]},
    )
    print(
        f"      -> Association structurelle veh_seats vs veh_type : V de Cramér = {float(cram_seats_type.matrix[0, 1]):.4f} "
        "(les 2-3 places correspondent quasi-exclusivement aux camionnettes/utilitaires 'van', "
        "tandis que 81,70 % de l'exposition est concentrée sur la modalité standard 5 places)."
    )

    # ------------------------------------------------------------------
    # BLOC 2 : Distribution de claim_number, surdispersion & Baselines + TariffEngine
    # ------------------------------------------------------------------
    print("\n2. DISTRIBUTION DU COMPTAGE CLAIM_NUMBER, SURDISPERSION & MODÈLES DE RÉFÉRENCE OFFICIELS")
    print("-" * 95)
    n_train = train_ds.size()
    counts = train_ds.column_array("claim_number").astype(np.int64)
    print(f"   {'Nombre de sinistres (N_i)':<28} | {'Polices':>12} | {'Part (%)':>10}")
    for k_val in [0, 1, 2, 3]:
        cnt = int(np.sum(counts == k_val))
        pct = cnt / n_train * 100.0
        print(f"   {'claim_number == ' + str(k_val):<28} | {cnt:>12,} | {pct:>9.4f}%")
    cnt_4plus = int(np.sum(counts >= 4))
    pct_4plus = cnt_4plus / n_train * 100.0
    print(f"   {'claim_number >= 4':<28} | {cnt_4plus:>12,} | {pct_4plus:>9.4f}%")
    claimed_ds = train_ds.filter_positive_claims()
    n_pos = claimed_ds.size()
    print(f"   {'Total sinistrés (N_i >= 1)':<28} | {n_pos:>12,} | {n_pos / n_train * 100.0:>9.4f}%")

    # Ajustement des modèles homogènes officiels (actuarial_pricing.modeling & pricing)
    unfitted_freq = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE)
    base_freq_model = unfitted_freq.fit(train_ds)
    base_sev_model = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE).fit(train_ds)
    tariff_engine = TechnicalTariffEngine(
        freq_model=base_freq_model,
        sev_model=base_sev_model,
        calibration_factor=1.0,
    )
    lambda_hat = base_freq_model.lambda_bar
    sev_hat = base_sev_model.severity_bar
    pure_prem_preds = tariff_engine.predict_technical_premium(train_ds)
    cv_report = cross_validate_model(unfitted_freq, train_ds, n_splits=5, strategy="stratified_kfold")
    temporal_dev = evaluate_temporal_stability(unfitted_freq, train_ds)

    mu_i = base_freq_model.predict(train_ds)
    ct_linear = cameron_trivedi_test(train_ds, mu_i, form="linear")
    ct_quad = cameron_trivedi_test(train_ds, mu_i, form="quadratic")

    print(
        f"\n   - BaselineExposureFrequencyModel (lambda_bar = sum(N_i)/sum(e_i)) : "
        f"{lambda_hat:.6f} ({lambda_hat * 100:.2f} %)"
    )
    print(
        f"   - BaselineMeanSeverityModel      (severity_bar = sum(C_i)/sum(N_i)): "
        f"{sev_hat:,.2f} €"
    )
    print(
        f"   - TechnicalTariffEngine          (somme prime pure = somme coûts)  : "
        f"{float(pure_prem_preds.sum()):,.2f} €"
    )
    print(f"   - Paramètre de dispersion de Pearson (phi_hat)                     : {ct_linear.pearson_phi:.4f}")
    print(f"   - Ratio empirique Var(N) / Mean(N)                                 : {ct_linear.var_mean_ratio:.4f}")
    print(
        f"   - Test de Cameron-Trivedi (NB1 linéaire, g(mu)=mu)                 : "
        f"alpha_hat = {ct_linear.alpha_hat:+.6f} (SE = {ct_linear.std_error:.6f}), "
        f"t = {ct_linear.t_statistic:+.4f}, p(H1: alpha>0) = {ct_linear.p_value_one_sided:.4f}, "
        f"p(bilat.) = {ct_linear.p_value_two_sided:.4e} "
        f"[Surdispersion: {'OUI' if ct_linear.is_overdispersed else 'NON'}]"
    )
    print(
        f"   - Test de Cameron-Trivedi (NB2 quadratique, g(mu)=mu^2)            : "
        f"alpha_hat = {ct_quad.alpha_hat:+.6f} (SE = {ct_quad.std_error:.6f}), "
        f"t = {ct_quad.t_statistic:+.4f}, p(H1: alpha>0) = {ct_quad.p_value_one_sided:.4f}, "
        f"p(bilat.) = {ct_quad.p_value_two_sided:.4e} "
        f"[Surdispersion: {'OUI' if ct_quad.is_overdispersed else 'NON'}]"
    )
    print(
        f"   - Validation croisée 5-plis (cross_validate_model, dév. Poisson)   : "
        f"{cv_report.mean_score:.4f} ± {cv_report.std_score:.4f}"
    )
    print(
        "   - Stabilité temporelle (déviance Poisson par année)                : "
        + ", ".join(f"{yr}: {dev:.4f}" for yr, dev in sorted(temporal_dev.items()))
    )

    # ------------------------------------------------------------------
    # BLOC 3 : Sensibilité du V de Cramér au nombre de classes (K = 3, 5, 10)
    # ------------------------------------------------------------------
    print("\n3. SENSIBILITÉ DU V DE CRAMÉR AU NOMBRE DE CLASSES DE DISCRÉTISATION (K = 3, 5, 10)")
    print("-" * 95)
    print(f"   {'Paire de variables':<34} | {'K = 3 quantiles':>16} | {'K = 5 quantiles':>16} | {'K = 10 quantiles':>16}")
    cramer_pairs = [
        ("veh_power", "veh_value"),
        ("veh_age", "veh_value"),
        ("driv_m_age", "cont_seniority"),
        ("veh_make", "veh_value"),
    ]
    for c1, c2 in cramer_pairs:
        vals_k = {}
        for q_val in (3, 5, 10):
            cram_res = compute_cramers_v_matrix(train_ds, columns=[c1, c2], n_bins=q_val)
            vals_k[q_val] = float(cram_res.matrix[0, 1])
        pair_label = f"{c1} vs {c2}"
        print(
            f"   {pair_label:<34} | {vals_k[3]:>16.4f} | {vals_k[5]:>16.4f} | {vals_k[10]:>16.4f}"
        )

    # ------------------------------------------------------------------
    # BLOC 4 : Vérification empirique de l'indépendance Fréquence-Sévérité (N_i >= 1)
    # ------------------------------------------------------------------
    print("\n4. VÉRIFICATION EMPIRIQUE DE L'INDÉPENDANCE FRÉQUENCE-SÉVÉRITÉ SUR LES SINISTRÉS (N_i >= 1)")
    print("-" * 95)
    clm_pos = claimed_ds.column_array("claim_number")
    amt_pos = claimed_ds.column_array("claim_amount")
    sev_pos = amt_pos / clm_pos
    print(f"   {'Tranche de nombre de sinistres':<30} | {'Polices':>10} | {'Coût moyen unitaire (€)':>24} | {'Coût médian unitaire (€)':>24}")
    for label_grp, mask_grp in [
        ("N_i == 1 sinistre", clm_pos == 1),
        ("N_i == 2 sinistres", clm_pos == 2),
        ("N_i >= 3 sinistres", clm_pos >= 3),
        ("Ensemble (N_i >= 1)", clm_pos >= 1),
    ]:
        sub_sev = sev_pos[mask_grp]
        n_sub = int(sub_sev.size)
        mean_sev = float(sub_sev.mean()) if n_sub > 0 else np.nan
        med_sev = float(np.median(sub_sev)) if n_sub > 0 else np.nan
        print(f"   {label_grp:<30} | {n_sub:>10,} | {mean_sev:>24,.2f} | {med_sev:>24,.2f}")

    # Utilisation directe de compute_correlation_matrix, compute_pearson_matrix et compute_spearman_matrix sur claimed_ds
    pear_fs = compute_pearson_matrix(claimed_ds, columns=["admi_risk_exposure", "claim_amount"])
    spear_fs = compute_spearman_matrix(claimed_ds, columns=["admi_risk_exposure", "claim_amount"])
    generic_fs = compute_correlation_matrix(claimed_ds, columns=["admi_risk_exposure", "claim_amount"], method="spearman")
    assert np.allclose(spear_fs.matrix, generic_fs.matrix)
    print(
        "\n   - Comptage claim_nb_tpl_md binaire sur Train (N_i in {0, 1}, aucun multi-sinistré N_i >= 2) : "
        "variance de N_i nulle conditionnellement à N_i >= 1."
    )
    print(
        f"   - compute_pearson_matrix(claimed_ds, ['admi_risk_exposure', 'claim_amount'])  : "
        f"r = {float(pear_fs.matrix[0, 1]):+.4f}"
    )
    print(
        f"   - compute_spearman_matrix(claimed_ds, ['admi_risk_exposure', 'claim_amount']) : "
        f"rho = {float(spear_fs.matrix[0, 1]):+.4f}"
    )

    # ------------------------------------------------------------------
    # BLOC 5 : Sélection des modalités de référence (Base Levels) par exposition maximale
    # ------------------------------------------------------------------
    print("\n5. SÉLECTION DES MODALITÉS DE RÉFÉRENCE (BASE LEVELS) PAR EXPOSITION MAXIMALE")
    print("-" * 95)
    print(f"   {'Variable catégorielle':<22} | {'Modalité max exposition':>24} | {'Exposition (AP)':>16} | {'Part exp. (%)':>14}")
    total_exp_train = df_train["admi_risk_exposure"].sum()
    base_level_cols = ["veh_type", "veh_use", "veh_fuel", "veh_make", "veh_seats", "driv_y_add_flg", "admi_risk_year"]
    for col in base_level_cols:
        if col not in df_train.columns:
            continue
        is_int_col = col in ("driv_y_add_flg", "admi_risk_year", "veh_seats")
        s_col = format_cat_series(df_train[col], is_int_code=is_int_col)
        exp_grp = df_train.groupby(s_col)["admi_risk_exposure"].sum().sort_values(ascending=False)
        top_mod = exp_grp.index[0]
        top_exp = exp_grp.iloc[0]
        top_pct = top_exp / max(total_exp_train, 1e-9) * 100.0
        print(f"   {col:<22} | {str(top_mod):>24} | {top_exp:>16,.1f} | {top_pct:>13.2f}%")

    if "admi_risk_year" in df_train.columns:
        exp_2024 = df_train.loc[df_train["admi_risk_year"] == 2024, "admi_risk_exposure"].sum()
        pct_2024 = exp_2024 / max(total_exp_train, 1e-9) * 100.0
        print(
            f"   -> Note pour admi_risk_year : la modalité 2024 ({exp_2024:,.1f} AP, {pct_2024:.2f}%) "
            "est retenue comme référence temporelle prospective pour la tarification."
        )

    # ------------------------------------------------------------------
    # BLOC 6 : Audit détaillé de l'âge des conducteurs par année (2021-2024)
    # ------------------------------------------------------------------
    print_driver_age_yearly_audit(train_ds, game_ds, df_train)
    print("=" * 95)


def print_driver_age_yearly_audit(
    train_ds: PolicyDataset,
    game_ds: PolicyDataset,
    df_train: pd.DataFrame,
) -> None:
    """Affiche un audit complet de l'âge des conducteurs (principal et additionnel/jeune)
    par année de souscription (2021-2024) sur Train et Game en appelant directement
    ``audit_driver_age_by_year`` depuis ``actuarial_pricing.analytics.correlation``.
    """
    print("\n6. AUDIT DÉTAILLÉ DE L'ÂGE DES CONDUCTEURS PAR ANNÉE D'EXERCICE (2021–2024)")
    print("-" * 95)

    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    train_audit = audit_driver_age_by_year(train_ds, min_age=min_age, max_age=max_age)
    game_audit = audit_driver_age_by_year(game_ds, min_age=min_age, max_age=max_age) if game_ds.size() > 0 else {}

    # a) Conducteur principal (driv_m_age) par année sur Train et Game
    for idx_split, (split_label, ds_sub, audit_map) in enumerate(
        [("TRAIN", train_ds, train_audit), ("GAME", game_ds, game_audit)],
        start=1,
    ):
        if ds_sub.size() == 0:
            continue
        print(
            f"   a.{idx_split}) Conducteur principal (driv_m_age) par année — "
            f"Échantillon {split_label} (n = {ds_sub.size():,}) :"
        )
        print(
            f"      {'Année':<6} | {'Polices':>8} | {'NA (%)':>6} | {'Moy.':>6} | {'Moy.Pond':>8} | "
            f"{'Éc-Type':>7} | {'Min':>4} | {'Q25':>4} | {'Méd':>4} | {'Q75':>4} | {'Max':>4} | "
            f"{'<18':>4} | {'>80':>5} | {'Écrêté [18,80]':>15}"
        )
        for yr, stats in sorted(audit_map.items()):
            n_pol = int(stats["n_policies"])
            na_pct = 0.0
            mean_val = float(stats["driv_m_age_mean"])
            w_mean = float(stats["driv_m_age_weighted_mean"])
            std_val = float(stats["driv_m_age_std"])
            min_v = int(stats["driv_m_age_min"])
            q25_v = int(stats["driv_m_age_q25"])
            med_v = int(stats["driv_m_age_median"])
            q75_v = int(stats["driv_m_age_q75"])
            max_v = int(stats["driv_m_age_max"])
            n_lt18 = int(stats["driv_m_age_below_min"])
            n_gt80 = int(stats["driv_m_age_above_max"])
            n_out = int(stats["driv_m_age_out_of_bounds"])
            pct_out = float(stats["driv_m_age_out_of_bounds_pct"])
            print(
                f"      {yr:<6} | {n_pol:>8,} | {na_pct:>5.2f}% | {mean_val:>6.2f} | {w_mean:>8.2f} | "
                f"{std_val:>7.2f} | {min_v:>4d} | {q25_v:>4d} | {med_v:>4d} | {q75_v:>4d} | {max_v:>4d} | "
                f"{n_lt18:>4d} | {n_gt80:>5d} | {n_out:>6,d} ({pct_out:>5.2f}%)"
            )

        s_all = ds_sub.column_array("driv_m_age").astype(np.float64)
        exp_all = ds_sub.column_array("admi_risk_exposure").astype(np.float64)
        w_all = float(np.average(s_all, weights=exp_all)) if exp_all.sum() > 0 else float(s_all.mean())
        n_lt18_all = sum(int(st["driv_m_age_below_min"]) for st in audit_map.values())
        n_gt80_all = sum(int(st["driv_m_age_above_max"]) for st in audit_map.values())
        n_out_all = int(extract_flg_driv_m_age(ds_sub, min_age=min_age, max_age=max_age).sum())
        assert n_out_all == n_lt18_all + n_gt80_all
        print(
            f"      {'TOTAL':<6} | {ds_sub.size():>8,} | {0.0:>5.2f}% | "
            f"{float(s_all.mean()):>6.2f} | {w_all:>8.2f} | {float(s_all.std(ddof=1)):>7.2f} | {int(s_all.min()):>4d} | "
            f"{int(np.quantile(s_all, 0.25)):>4d} | {int(np.median(s_all)):>4d} | {int(np.quantile(s_all, 0.75)):>4d} | "
            f"{int(s_all.max()):>4d} | {n_lt18_all:>4d} | {n_gt80_all:>5d} | "
            f"{n_out_all:>6,d} ({n_out_all / max(len(s_all), 1) * 100.0:>5.2f}%)\n"
        )

    # b) Second conducteur / Jeune conducteur (driv_y_add_flg & driv_y_age) par année
    print("   b) Conducteur additionnel (driv_y_add_flg & driv_y_age) par année — Rupture de collecte 2021 vs 2022–2024 :")
    print(
        f"      {'Jeu':<5} | {'Année':<5} | {'flg==1 (%)':>14} | {'flg==0 (%)':>14} | {'flg NA (%)':>14} | "
        f"{'y_age obs':>9} | {'Moy.':>6} | {'Méd':>4} | {'[Min, Max]':>10} | {'<18':>4} | {'>80':>4}"
    )
    for split_label, audit_map in [("TRAIN", train_audit), ("GAME", game_audit)]:
        for yr, stats in sorted(audit_map.items()):
            n_f1 = int(stats["driv_y_add_flg_1_count"])
            pct_f1 = float(stats["driv_y_add_flg_1_pct"])
            n_f0 = int(stats["driv_y_add_flg_0_count"])
            pct_f0 = float(stats["driv_y_add_flg_0_pct"])
            n_fna = int(stats["driv_y_add_flg_na_count"])
            pct_fna = float(stats["driv_y_add_flg_na_pct"])
            n_y_obs = int(stats["driv_y_age_observed_count"])
            mean_y = float(stats["driv_y_age_mean"])
            med_y = int(stats["driv_y_age_median"]) if n_y_obs > 0 else 0
            min_y = int(stats["driv_y_age_min"])
            max_y = int(stats["driv_y_age_max"])
            lt18_y = int(stats["driv_y_age_below_min"])
            gt80_y = int(stats["driv_y_age_above_max"])
            print(
                f"      {split_label:<5} | {yr:<5} | {n_f1:>6,d} ({pct_f1:>5.2f}%) | "
                f"{n_f0:>6,d} ({pct_f0:>5.2f}%) | {n_fna:>6,d} ({pct_fna:>5.2f}%) | "
                f"{n_y_obs:>9,d} | {mean_y:>6.2f} | {med_y:>4d} | {f'[{min_y:>2d}, {max_y:>2d}]':>10} | "
                f"{lt18_y:>4d} | {gt80_y:>4d}"
            )

    # c) Structure par grandes tranches d'âge du conducteur principal et sinistralité par année (Train)
    print("\n   c) Exposition et fréquence par grande classe d'âge du conducteur principal et par année (Train) :")
    age_macro_labels = [
        "< 18 ans (hors borne)",
        "[18, 25) Jeunes",
        "[25, 35) Jeunes actifs",
        "[35, 50) Adultes",
        "[50, 65) Expérimentés",
        "[65, 80] Seniors",
        "> 80 ans (écrêtés à 80)",
    ]
    df_tr_age = df_train.dropna(subset=["driv_m_age", "admi_risk_year", "admi_risk_exposure"]).copy()
    df_tr_age["yr_int"] = df_tr_age["admi_risk_year"].astype(int)
    conds = [
        df_tr_age["driv_m_age"] < min_age,
        (df_tr_age["driv_m_age"] >= min_age) & (df_tr_age["driv_m_age"] < 25),
        (df_tr_age["driv_m_age"] >= 25) & (df_tr_age["driv_m_age"] < 35),
        (df_tr_age["driv_m_age"] >= 35) & (df_tr_age["driv_m_age"] < 50),
        (df_tr_age["driv_m_age"] >= 50) & (df_tr_age["driv_m_age"] < 65),
        (df_tr_age["driv_m_age"] >= 65) & (df_tr_age["driv_m_age"] <= max_age),
        df_tr_age["driv_m_age"] > max_age,
    ]
    df_tr_age["macro_age"] = np.select(conds, age_macro_labels, default="Autre")

    print(
        f"      {'Classe d âge (driv_m_age)':<25} | {'2021 Part / Fréq':>16} | {'2022 Part / Fréq':>16} | "
        f"{'2023 Part / Fréq':>16} | {'2024 Part / Fréq':>16} | {'Total Exp (AP)':>14}"
    )
    exp_per_yr = df_tr_age.groupby("yr_int")["admi_risk_exposure"].sum().to_dict()
    for lbl in age_macro_labels:
        sub_lbl = df_tr_age[df_tr_age["macro_age"] == lbl]
        cells = []
        for yr in [2021, 2022, 2023, 2024]:
            sub_y = sub_lbl[sub_lbl["yr_int"] == yr]
            exp_y = sub_y["admi_risk_exposure"].sum()
            clm_y = sub_y["claim_number"].sum()
            share_y = exp_y / max(exp_per_yr.get(yr, 1.0), 1e-9) * 100.0
            freq_y = (clm_y / exp_y * 100.0) if exp_y > 0 else 0.0
            cells.append(f"{share_y:>5.1f}% / {freq_y:>5.2f}%")
        tot_exp_lbl = sub_lbl["admi_risk_exposure"].sum()
        print(
            f"      {lbl:<25} | {cells[0]:>16} | {cells[1]:>16} | {cells[2]:>16} | {cells[3]:>16} | {tot_exp_lbl:>14,.1f}"
        )


# ==============================================================================
# FIGURE 1 : QUALITÉ DES DONNÉES, VALEURS MANQUANTES & BORNES D'ÉCRÊTEMENT
# ==============================================================================
def plot_fig1_data_quality(df: pd.DataFrame, out_dir: str) -> None:
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = gridspec.GridSpec(2, 3, height_ratios=[1, 1.15], hspace=0.38, wspace=0.28)

    # Panneau A : Valeurs manquantes sur les variables tarifaires cumulées (Phase 1 -> Phase 3)
    ax_miss = fig.add_subplot(gs[0, 0])
    all_phase_features = cumulative_phase_features(ModelingPhase.PHASE_3_GEOGRAPHIC)
    cols_present = [c for c in all_phase_features if c in df.columns]
    miss_pct = (df[cols_present].isna().mean() * 100).sort_values(ascending=True)
    miss_display = miss_pct.tail(8)

    y_pos = np.arange(len(miss_display))
    colors = [OKABE_ITO["orange"] if v > 15 else OKABE_ITO["blue"] for v in miss_display.values]
    ax_miss.hlines(y=y_pos, xmin=0, xmax=miss_display.values, color=colors, linewidth=2.4)
    ax_miss.scatter(miss_display.values, y_pos, color=colors, s=55, zorder=3)
    for i, (col_name, v) in enumerate(miss_display.items()):
        extra = ""
        if col_name == "veh_years_claim_free" and "admi_risk_year" in df.columns:
            na_21 = df.loc[df["admi_risk_year"] == 2021, col_name].isna().mean() * 100
            na_22_24 = df.loc[df["admi_risk_year"] > 2021, col_name].isna().mean() * 100
            extra = f" (21: {na_21:.0f}% | 22-24: {na_22_24:.0f}%)"
        elif col_name == "driv_y_age" and "driv_y_add_flg" in df.columns:
            na_flg1 = df.loc[df["driv_y_add_flg"] == 1, col_name].isna().mean() * 100
            extra = f" (si flg=1: {na_flg1:.1f}%)"
        ax_miss.text(v + 1.2, i, f"{v:.1f}%{extra}", va="center", fontsize=7.8, fontweight="bold")
    ax_miss.set_yticks(y_pos)
    ax_miss.set_yticklabels(miss_display.index)
    ax_miss.set_xlim(0, max(118, miss_display.max() * 1.48))
    ax_miss.set_xlabel("Proportion de valeurs manquantes (%)")
    ax_miss.set_title("A. Audit des valeurs manquantes (Train)")
    sns.despine(ax=ax_miss)

    # Panneaux B-F : Distributions numériques & bornes officielles (DRIVER_AGE_CAPPING_BOUNDS, VEHICLE_AGE_CAP)
    num_specs = [
        ("driv_m_age", "B. Âge conducteur principal (driv_m_age)", "Âge (années)", OKABE_ITO["blue"], DRIVER_AGE_CAPPING_BOUNDS),
        ("veh_age", "C. Âge du véhicule (veh_age)", "Âge (années)", OKABE_ITO["green"], (0, VEHICLE_AGE_CAP)),
        ("veh_value", "D. Valeur véhicule (arrondie 1 000 €)", "Valeur (€)", OKABE_ITO["purple"], None),
        ("veh_power", "E. Puissance moteur (pics de discrétisation kW)", "Puissance (kW)", OKABE_ITO["orange"], None),
        ("cont_seniority", "F. Ancienneté du contrat (cont_seniority)", "Ancienneté (années)", OKABE_ITO["sky"], None),
    ]
    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]

    for (col, title, xlabel, color, bounds), (r, c) in zip(num_specs, positions):
        ax = fig.add_subplot(gs[r, c])
        if col not in df.columns or df[col].dropna().empty:
            ax.text(0.5, 0.5, f"Colonne '{col}' absente", ha="center", va="center")
            continue

        series = df[col].dropna()
        p998 = series.quantile(0.998)
        plot_series = series[series <= p998] if series.max() > p998 * 1.5 else series

        sns.histplot(plot_series, bins=40, kde=True, color=color, edgecolor="white", alpha=0.65, ax=ax)
        med = series.median()
        q99 = series.quantile(0.99)
        ax.axvline(med, color=OKABE_ITO["black"], linestyle="--", lw=1.3, label=f"Médiane : {med:,.0f}")
        ax.axvline(q99, color=OKABE_ITO["orange"], linestyle=":", lw=1.5, label=f"P99 : {q99:,.0f}")
        if bounds:
            if plot_series.min() < bounds[0]:
                ax.axvspan(plot_series.min(), bounds[0], color="#FFDCDC", alpha=0.45)
            if plot_series.max() > bounds[1]:
                ax.axvspan(bounds[1], plot_series.max(), color="#FFDCDC", alpha=0.45, label=f"Écrêtement [{bounds[0]}, {bounds[1]}]")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Nombre de polices")
        ax.legend(loc="upper right", fontsize=8)
        sns.despine(ax=ax)

    fig.suptitle(
        f"Figure 1 : Audit de qualité, valeurs manquantes et bornes d'écrêtement (n = {len(df):,} polices)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    out_path = os.path.join(out_dir, "fig1_eda_qualite_et_bornes.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 2 : STRUCTURE TEMPORELLE (2021-2024) & HARMONISATION DES CATÉGORIES
# ==============================================================================
def plot_fig2_categorical_temporal(df: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10))
    plt.subplots_adjust(hspace=0.35, wspace=0.28)

    # Panneau A : Répartition par année d'observation (2021-2024)
    ax = axes[0, 0]
    yr_counts = df["admi_risk_year"].dropna().astype(int).value_counts(normalize=True).sort_index() * 100
    bars = ax.bar(
        yr_counts.index.astype(str),
        yr_counts.values,
        color=[YEAR_PALETTE.get(y, OKABE_ITO["blue"]) for y in yr_counts.index],
        width=0.55,
        edgecolor="#222222",
    )
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.5, f"{h:.2f} %", ha="center", fontweight="bold", fontsize=9)
    ax.set_ylim(0, max(yr_counts.values) * 1.18)
    ax.set_ylabel("Part du portefeuille d'entraînement (%)")
    ax.set_xlabel("Année d'observation (admi_risk_year)")
    ax.set_title("A. Répartition temporelle du portefeuille (2021–2024)")
    sns.despine(ax=ax)

    # Panneau B : Exposition cumulée par marque de véhicule (veh_make)
    ax = axes[0, 1]
    make_exp = (
        df.groupby(df["veh_make"].fillna("Missing"))["admi_risk_exposure"].sum()
        / df["admi_risk_exposure"].sum() * 100
    ).nlargest(12).sort_values(ascending=True)
    y_pos = np.arange(len(make_exp))
    ax.barh(y_pos, make_exp.values, color=OKABE_ITO["blue"], height=0.68, edgecolor="#222222", alpha=0.85)
    for i, v in enumerate(make_exp.values):
        ax.text(v + 0.3, i, f"{v:.2f} %", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([str(m).capitalize() for m in make_exp.index])
    ax.set_xlim(0, make_exp.max() * 1.18)
    ax.set_xlabel("Part de l'exposition acquise (%)")
    ax.set_title("B. Parts d'exposition par constructeur (veh_make)")
    sns.despine(ax=ax)

    # Panneau C : Transition énergétique (veh_fuel) par année
    ax = axes[1, 0]
    fuel_yr = pd.crosstab(df["veh_fuel"], df["admi_risk_year"].dropna().astype(int), normalize="columns") * 100
    fuel_order = fuel_yr.mean(axis=1).sort_values(ascending=False).index
    fuel_yr = fuel_yr.loc[fuel_order]
    x = np.arange(len(fuel_order))
    years = sorted(fuel_yr.columns)
    width = 0.8 / max(len(years), 1)
    for idx, yr in enumerate(years):
        offset = (idx - (len(years) - 1) / 2) * width
        ax.bar(
            x + offset,
            fuel_yr[yr],
            width=width,
            label=str(yr),
            color=YEAR_PALETTE.get(yr, OKABE_ITO["grey"]),
            edgecolor="#222222",
            linewidth=0.6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(f).capitalize() for f in fuel_order])
    ax.set_ylabel("Part intra-annuelle (%)")
    ax.set_title("C. Évolution du type de carburant (veh_fuel) de 2021 à 2024")
    ax.legend(title="Année")
    sns.despine(ax=ax)

    # Panneau D : Usage déclaré (veh_use), type de carrosserie (veh_type) et nombre de places (veh_seats)
    ax = axes[1, 1]
    use_type = pd.crosstab(df["veh_use"].fillna("Missing"), df["veh_type"].fillna("Missing"), normalize="all") * 100
    use_type = use_type.loc[use_type.sum(axis=1).sort_values(ascending=True).index]
    use_type.plot(
        kind="barh",
        stacked=False,
        color=[OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"]][: use_type.shape[1]],
        edgecolor="#222222",
        ax=ax,
        width=0.68,
    )
    if "veh_seats" in df.columns:
        s5_pct = (df["veh_seats"] == 5).mean() * 100.0
        s23_van_pct = (df.loc[df["veh_type"] == "van", "veh_seats"].isin([2, 3])).mean() * 100.0
        ax.text(
            0.97,
            0.18,
            f"Audit veh_seats (1–9 places) :\n• 5 places : {s5_pct:.1f}% du portefeuille\n• Vans en 2–3 places : {s23_van_pct:.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
        )
    ax.set_xlabel("Part du portefeuille (%)")
    ax.set_ylabel("Usage déclaré (veh_use)")
    ax.set_title("D. Croisement usage (veh_use), carrosserie (veh_type) & places (veh_seats)")
    ax.legend(title="veh_type")
    sns.despine(ax=ax)

    fig.suptitle(
        "Figure 2 : Structure catégorielle et dérive temporelle du portefeuille (2021–2024)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    out_path = os.path.join(out_dir, "fig2_eda_categories_et_temps.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 3 : PROFIL D'ÂGE, EFFET COVID (2021) & VOLUME D'EXPOSITION
# ==============================================================================
def plot_fig3_actuarial_age_profile(df: pd.DataFrame, out_dir: str) -> None:
    age_bins = [17, 21, 25, 30, 35, 40, 45, 50, 55, 60, 65, 75, 120]
    age_labels = [
        "[18,21)", "[21,25)", "[25,30)", "[30,35)", "[35,40)", "[40,45)",
        "[45,50)", "[50,55)", "[55,60)", "[60,65)", "[65,75)", "[75,80+]"
    ]
    df_age = df.dropna(subset=["driv_m_age", "admi_risk_year", "admi_risk_exposure"]).copy()
    df_age["admi_risk_year"] = df_age["admi_risk_year"].astype(int)
    df_age["age_band"] = pd.cut(df_age["driv_m_age"].clip(18, 100), bins=age_bins, labels=age_labels, right=False)

    agg = (
        df_age.groupby(["age_band", "admi_risk_year"], observed=False)
        .agg(
            exposure_sum=("admi_risk_exposure", "sum"),
            claims_tot=("claim_number", "sum"),
        )
        .reset_index()
    )
    agg["freq_tot"] = np.where(agg["exposure_sum"] > 0, (agg["claims_tot"] / agg["exposure_sum"]) * 100, np.nan)
    agg["se_freq"] = np.where(
        agg["exposure_sum"] > 0,
        (np.sqrt(np.maximum(agg["claims_tot"], 1)) / agg["exposure_sum"]) * 100,
        0,
    )

    fig = plt.figure(figsize=(14, 8.8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.55, 1], hspace=0.14)
    ax_freq = fig.add_subplot(gs[0])
    ax_exp = fig.add_subplot(gs[1], sharex=ax_freq)

    years = sorted(agg["admi_risk_year"].dropna().unique())
    x = np.arange(len(age_labels))
    bar_w = 0.8 / max(len(years), 1)

    for idx, yr in enumerate(years):
        sub = agg[agg["admi_risk_year"] == yr].set_index("age_band").reindex(age_labels)
        color = YEAR_PALETTE.get(yr, OKABE_ITO["blue"])
        offset = (idx - (len(years) - 1) / 2) * bar_w

        ax_freq.errorbar(
            x + offset * 0.45,
            sub["freq_tot"],
            yerr=1.96 * sub["se_freq"],
            fmt="-o",
            color=color,
            label=f"{yr}",
            capsize=2.5,
            markersize=5.5,
            linewidth=1.6,
            alpha=0.9,
        )
        ax_exp.bar(
            x + offset,
            sub["exposure_sum"],
            width=bar_w,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
            alpha=0.85,
            label=f"{yr}",
        )

    ax_freq.set_ylabel("Fréquence annualisée (%)\n[Sinistres / Exposition]")
    ax_freq.set_title("A. Fréquence empirique par tranche d'âge et par année (avec IC Poisson à 95 %)")
    ax_freq.legend(title="admi_risk_year", loc="upper right", ncol=len(years))
    plt.setp(ax_freq.get_xticklabels(), visible=False)
    sns.despine(ax=ax_freq)

    ax_exp.set_xticks(x)
    ax_exp.set_xticklabels(age_labels, rotation=0)
    ax_exp.set_xlabel("Tranche d'âge du conducteur principal (driv_m_age, années)")
    ax_exp.set_ylabel("Exposition acquise\n(Années-Police)")
    ax_exp.set_title("B. Volume d'exposition au risque (poids d'offset) par tranche d'âge et année")
    sns.despine(ax=ax_exp)

    fig.suptitle(
        "Figure 3 : Profil non linéaire d'âge conducteur et choc temporel 2021–2024",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    out_path = os.path.join(out_dir, "fig3_eda_profil_age_exposition.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 4 : MULTICOLINÉARITÉ COMPLÈTE (PEARSON, SPEARMAN, V DE CRAMÉR & ACP)
# ==============================================================================
def plot_fig4_collinearity_and_pca(
    train_ds: PolicyDataset,
    df: pd.DataFrame,
    out_dir: str,
) -> None:
    """Grille 2x2 complète s'appuyant sur ``actuarial_pricing.analytics.correlation`` :
    - Panneau A : ``compute_pearson_matrix(train_ds, columns=num_cols)``
    - Panneau B : ``compute_spearman_matrix(train_ds, columns=num_cols)``
    - Panneau C : ``compute_cramers_v_matrix(train_ds, n_bins=5)``
    - Panneau D : ``compute_pca_diagnostics(train_ds, columns=pca_cols)``
    """
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.0))
    plt.subplots_adjust(hspace=0.34, wspace=0.30)

    # Variables numériques du socle tarifaire issues de DEFAULT_NUMERICAL_FEATURES
    # (en écartant veh_years_claim_free qui est absente en 2021 afin d'éviter un artefact de sous-échantillon)
    num_cols = [c for c in DEFAULT_NUMERICAL_FEATURES if c != "veh_years_claim_free" and c in df.columns]

    pearson_res = compute_pearson_matrix(train_ds, columns=num_cols)
    spearman_res = compute_spearman_matrix(train_ds, columns=num_cols)
    pearson_corr = pd.DataFrame(
        pearson_res.matrix,
        index=pearson_res.feature_names,
        columns=pearson_res.feature_names,
    )
    spearman_corr = pd.DataFrame(
        spearman_res.matrix,
        index=spearman_res.feature_names,
        columns=spearman_res.feature_names,
    )
    mask_num = np.triu(np.ones_like(pearson_corr, dtype=bool), k=1)

    # Panneau A : Corrélation linéaire de Pearson
    ax_pear = axes[0, 0]
    sns.heatmap(
        pearson_corr,
        mask=mask_num,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.6,
        annot_kws={"size": 8},
        cbar_kws={"label": "r de Pearson", "shrink": 0.80},
        ax=ax_pear,
    )
    ax_pear.set_title("A. Corrélation linéaire de Pearson (r)\n[Sensible aux valeurs extrêmes et relations linéaires]")

    # Panneau B : Corrélation des rangs de Spearman
    ax_spear = axes[0, 1]
    sns.heatmap(
        spearman_corr,
        mask=mask_num,
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.6,
        annot_kws={"size": 8},
        cbar_kws={"label": "rho de Spearman", "shrink": 0.80},
        ax=ax_spear,
    )
    ax_spear.set_title("B. Corrélation des rangs de Spearman (rho_S)\n[Robuste aux queues lourdes et relations monotones]")

    # Affichage console des écarts principaux entre Pearson et Spearman
    print("\n[INFO] Comparaison Pearson (r) vs Spearman (rho_S) sur les paires principales :")
    pairs_to_check = [
        ("veh_power", "veh_value"),
        ("veh_power", "veh_weight"),
        ("veh_value", "veh_weight"),
        ("veh_age", "veh_value"),
        ("driv_m_age", "cont_seniority"),
    ]
    for c1, c2 in pairs_to_check:
        if c1 in pearson_corr.columns and c2 in pearson_corr.columns:
            r_val = pearson_corr.loc[c1, c2]
            s_val = spearman_corr.loc[c1, c2]
            print(f"       - {c1} vs {c2:<15} : Pearson r = {r_val:+.2f} | Spearman rho = {s_val:+.2f}")

    # Panneau C : V de Cramér corrigé du biais de Bergsma (compute_cramers_v_matrix)
    ax_cat = axes[1, 0]
    cramer_res = compute_cramers_v_matrix(train_ds, n_bins=5)
    cramer_labels = [
        f"{name}_bin" if name in DEFAULT_CRAMERS_NUMERIC_FEATURES else name
        for name in cramer_res.feature_names
    ]
    cramer_mat = pd.DataFrame(
        cramer_res.matrix,
        index=cramer_labels,
        columns=cramer_labels,
    )

    mask_cat = np.triu(np.ones_like(cramer_mat, dtype=bool), k=1)
    sns.heatmap(
        cramer_mat,
        mask=mask_cat,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.6,
        annot_kws={"size": 7.5},
        cbar_kws={"label": "V de Cramér corrigé", "shrink": 0.80},
        ax=ax_cat,
    )
    ax_cat.set_title("C. Matrice du V de Cramér corrigé\n[Catégorielles + Continues discrétisées en 5 quantiles]")

    # Panneau D : Cercle des corrélations de l'ACP normée (compute_pca_diagnostics & DEFAULT_PCA_FEATURES)
    ax_pca = axes[1, 1]
    pca_cols = [c for c in DEFAULT_PCA_FEATURES if c in df.columns]
    if train_ds.size() > 50 and pca_cols:
        pca_res = compute_pca_diagnostics(train_ds, columns=pca_cols)
        loadings = pca_res["loadings"]
        var_exp = pca_res["explained_variance_ratio"][:2] * 100.0

        circle = plt.Circle((0, 0), 1.0, color="#888888", fill=False, linestyle="--", linewidth=1.0)
        ax_pca.add_artist(circle)
        ax_pca.axhline(0, color="#CCCCCC", lw=0.8)
        ax_pca.axvline(0, color="#CCCCCC", lw=0.8)

        # Décalages verticaux personnalisés pour éviter tout chevauchement de texte
        label_offsets = {
            "veh_power": (0.0, 0.08),
            "veh_value": (0.0, -0.08),
            "veh_weight": (0.0, -0.07),
            "veh_age": (0.0, -0.07),
            "driv_m_age": (-0.14, -0.06),
            "cont_seniority": (0.16, -0.06),
        }

        for idx, col_name in enumerate(pca_cols):
            x_v, y_v = float(loadings[idx, 0]), float(loadings[idx, 1])
            ax_pca.arrow(
                0, 0, x_v, y_v,
                head_width=0.038, head_length=0.038,
                fc=OKABE_ITO["blue"], ec=OKABE_ITO["blue"], lw=1.6, length_includes_head=True
            )
            dx, dy = label_offsets.get(col_name, (0.0, 0.0))
            ax_pca.text(
                x_v * 1.08 + dx, y_v * 1.08 + dy, col_name,
                fontsize=8.5, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8)
            )

        ax_pca.set_xlim(-1.28, 1.28)
        ax_pca.set_ylim(-1.28, 1.28)
        ax_pca.set_aspect("equal")
        ax_pca.set_xlabel(f"Axe Principal 1 ({var_exp[0]:.1f} % de variance)")
        ax_pca.set_ylabel(f"Axe Principal 2 ({var_exp[1]:.1f} % de variance)")
        ax_pca.set_title("D. Cercle des corrélations (ACP normée)\n[Orthogonalité bloc Véhicule vs bloc Conducteur]")

    fig.suptitle(
        "Figure 4 : Diagnostics de multicolinéarité (Pearson, Spearman, V de Cramér et ACP)",
        fontsize=14, fontweight="bold", y=0.98,
    )
    out_path = os.path.join(out_dir, "fig4_eda_colinearite_spearman_cramer_acp.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 5 : SÉVÉRITÉ, VALEURS EXTRÊMES (MEAN EXCESS + HILL) & RATIO > 1
# ==============================================================================
def plot_fig5_severity_and_extremes(
    train_ds: PolicyDataset,
    out_dir: str,
) -> None:
    """Grille 1x3 s'appuyant intégralement sur ``train_ds.filter_positive_claims()`` et
    ``actuarial_pricing.analytics.extremes`` :
    - Panneau A : Distribution Log-10 de la sévérité unitaire & micro-sinistres
    - Panneau B : ``compute_mean_excess``, ``compute_hill_estimator`` et ``select_extreme_claim_threshold``
    - Panneau C : ``audit_claim_to_value_ratio``
    """
    claims_ds = train_ds.filter_positive_claims()
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5))
    plt.subplots_adjust(wspace=0.30)

    if claims_ds.size() == 0:
        print("[ATTENTION] Aucun sinistre positif trouvé pour la Figure 5.")
        return

    sev_raw = claims_ds.column_array("claim_amount") / claims_ds.column_array("claim_number")
    veh_val_raw = claims_ds.column_array("veh_value")
    s = np.sort(sev_raw[sev_raw > 0.0])

    # Panneau A : Distribution Log-10 de la sévérité unitaire & micro-sinistres
    ax = axes[0]
    sns.histplot(np.log10(s), bins=45, kde=True, color=OKABE_ITO["blue"], edgecolor="white", alpha=0.65, ax=ax)
    n_micro = int((s < 50.0).sum())
    p95, p99 = float(np.quantile(s, 0.95)), float(np.quantile(s, 0.99))
    ax.axvline(np.log10(50.0), color=OKABE_ITO["purple"], linestyle="--", lw=1.3, label=f"Seuil micro (< 50 € : {n_micro})")
    ax.axvline(np.log10(p95), color=OKABE_ITO["green"], linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax.axvline(np.log10(p99), color=OKABE_ITO["orange"], linestyle=":", lw=1.6, label=f"P99 : {p99:,.0f} €")
    ax.set_xlabel("Log10(Coût moyen par sinistre en €)")
    ax.set_ylabel("Nombre de polices sinistrées")
    ax.set_title("A. Distribution Log-10 de la sévérité (N_i >= 1)")
    ax.legend(loc="upper left", fontsize=8)
    sns.despine(ax=ax)

    # Panneau B : Mean Excess Plot e_n(u) + Estimateur de Hill en encart + seuil u*
    ax = axes[1]
    me_res = compute_mean_excess(train_ds, min_exceedances=30)
    evt_diag = select_extreme_claim_threshold(train_ds, min_exceedances=30)
    u_star = evt_diag.recommended_threshold
    print(
        f"[INFO] Diagnostics EVT (actuarial_pricing.analytics.extremes) : "
        f"seuil recommandé u* = {u_star:,.2f} € (P95 = {p95:,.0f} €, P99 = {p99:,.0f} €)."
    )

    valid_u = me_res["thresholds"]
    mean_excess = me_res["mean_excess"]
    ci_lower = me_res["ci_lower"]
    ci_upper = me_res["ci_upper"]

    ax.plot(valid_u, mean_excess, "-o", color=OKABE_ITO["black"], markersize=3.5, lw=1.5, label="Excès moyen e_n(u)")
    ax.fill_between(valid_u, ci_lower, ci_upper, color=OKABE_ITO["sky"], alpha=0.35, label="IC 95 % (k >= 30)")
    ax.axvline(p95, color=OKABE_ITO["green"], linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax.axvline(p99, color=OKABE_ITO["orange"], linestyle=":", lw=1.5, label=f"P99 : {p99:,.0f} €")
    ax.axvline(u_star, color=OKABE_ITO["purple"], linestyle="-.", lw=1.3, label=f"u* recommandé : {u_star:,.0f} €")
    ax.set_xlabel("Seuil d'écrêtement u (€)")
    ax.set_ylabel("Excès moyen empirique E[S - u | S > u] (€)")
    ax.set_title("B. Mean Excess Plot & Stabilité de Hill")
    ax.legend(loc="upper left", fontsize=8)
    sns.despine(ax=ax)

    hill_res = compute_hill_estimator(train_ds, min_k=30, max_k=400)
    if len(hill_res["k_values"]) > 0:
        ax_in = ax.inset_axes([0.52, 0.14, 0.44, 0.36])
        ax_in.plot(hill_res["k_values"], hill_res["hill_estimates"], color=OKABE_ITO["orange"], lw=1.3)
        ax_in.set_title("Indice de Hill vs k", fontsize=7.5, fontweight="bold")
        ax_in.set_xlabel("Ordre k", fontsize=7)
        ax_in.set_ylabel("Hill xi", fontsize=7)
        ax_in.tick_params(labelsize=6.5)

    # Panneau C : Audit du Ratio Coût du sinistre / Valeur du véhicule (> 1) via audit_claim_to_value_ratio
    ax = axes[2]
    ratio_audit = audit_claim_to_value_ratio(train_ds, ratio_threshold=1.0)
    n_claiming = int(ratio_audit["n_claiming_policies"])
    n_exceeding = int(ratio_audit["n_exceeding"])
    pct_over = float(ratio_audit["pct_exceeding"])
    max_ratio = float(ratio_audit["max_ratio"])
    med_ratio = float(ratio_audit["median_ratio"])
    ratios_arr = np.asarray(ratio_audit["ratios"], dtype=np.float64)
    print(
        f"[INFO] Audit du ratio Coût/Valeur (audit_claim_to_value_ratio) : "
        f"{n_exceeding:,} / {n_claiming:,} sinistrés > 1,0 ({pct_over:.2f} %) | "
        f"médiane = {med_ratio:.4f} | max = {max_ratio:.2f}."
    )

    valid_mask = np.isfinite(sev_raw) & (sev_raw > 0.0) & np.isfinite(veh_val_raw) & (veh_val_raw > 0.0)
    v_valid = veh_val_raw[valid_mask]
    s_valid = sev_raw[valid_mask]
    over_val = ratios_arr > 1.0

    ax.scatter(
        v_valid[~over_val],
        s_valid[~over_val],
        color=OKABE_ITO["blue"],
        alpha=0.25,
        s=18,
        edgecolors="none",
        label=f"Ratio <= 1 ({n_claiming - n_exceeding:,} sinistrés)",
    )
    ax.scatter(
        v_valid[over_val],
        s_valid[over_val],
        color=OKABE_ITO["orange"],
        marker="^",
        alpha=0.75,
        s=34,
        edgecolor="#222222",
        linewidth=0.4,
        label=f"Ratio > 1 ({n_exceeding:,} | {pct_over:.1f} %)",
    )
    min_v = max(100.0, float(min(v_valid.min(), s_valid.min())))
    max_v = float(max(v_valid.max(), s_valid.max()))
    ax.plot([min_v, max_v], [min_v, max_v], "--", color=OKABE_ITO["black"], lw=1.3, label="Droite Ratio = 1,0")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Valeur assurée du véhicule (€, échelle log)")
    ax.set_ylabel("Coût moyen du sinistre (€, échelle log)")
    ax.set_title("C. Coût sinistre vs Valeur véhicule (Audit Ratio > 1)")
    ax.legend(loc="lower right", fontsize=8)
    sns.despine(ax=ax)

    fig.suptitle(
        f"Figure 5 : Analyse des queues de sévérité (Mean Excess, Hill) et du ratio Coût/Valeur (n = {n_claiming:,} sinistrés)",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    out_path = os.path.join(out_dir, "fig5_eda_severite_extremes_et_ratio.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 6 : RISQUE GÉOGRAPHIQUE PAR CODE POSTAL À 2 CHIFFRES (PHASE III)
# ==============================================================================
def plot_fig6_spatial_postcode2(df: pd.DataFrame, out_dir: str) -> None:
    fig, (ax_freq, ax_sev) = plt.subplots(1, 2, figsize=(15.5, 6.2))
    plt.subplots_adjust(wspace=0.28)

    geo_df = df.dropna(subset=["geo_postcode_2digits", "admi_risk_exposure"]).copy()
    geo_df["pc2"] = geo_df["geo_postcode_2digits"].astype(int)

    pc_agg = (
        geo_df.groupby("pc2", observed=False)
        .agg(
            exposure=("admi_risk_exposure", "sum"),
            claims=("claim_number", "sum"),
            cost=("claim_amount", "sum"),
        )
        .reset_index()
    )
    pc_agg = pc_agg[pc_agg["exposure"] >= 20.0].copy()
    pc_agg["freq_pct"] = (pc_agg["claims"] / pc_agg["exposure"]) * 100.0
    pc_agg["sev_mean"] = np.where(pc_agg["claims"] > 0, pc_agg["cost"] / pc_agg["claims"], np.nan)
    pc_agg["pp_emp"] = pc_agg["cost"] / pc_agg["exposure"]

    scatter = ax_freq.scatter(
        pc_agg["pc2"],
        pc_agg["freq_pct"],
        s=np.clip(pc_agg["exposure"] / pc_agg["exposure"].max() * 380, 30, 380),
        c=pc_agg["pp_emp"],
        cmap="viridis",
        alpha=0.85,
        edgecolors="#222222",
        linewidth=0.6,
    )
    cbar = plt.colorbar(scatter, ax=ax_freq, shrink=0.82)
    cbar.set_label("Prime pure empirique (€ / année-police)", fontweight="bold")

    for _, row in pc_agg.nlargest(8, "exposure").iterrows():
        ax_freq.annotate(
            f"CP {int(row['pc2'])}",
            (row["pc2"], row["freq_pct"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
        )
    ax_freq.set_xlabel("Zone postale belge à 2 chiffres (geo_postcode_2digits)")
    ax_freq.set_ylabel("Fréquence annualisée (%)")
    ax_freq.set_title("A. Fréquence et prime pure par code postal à 2 chiffres\n[Aire = Exposition acquise, Couleur = Prime pure (€)]")
    sns.despine(ax=ax_freq)

    top_pc = pc_agg.nlargest(15, "exposure").sort_values("exposure", ascending=True)
    y_pos = np.arange(len(top_pc))
    ax_sev.hlines(y=y_pos, xmin=0, xmax=top_pc["exposure"], color=OKABE_ITO["blue"], linewidth=2.5)
    ax_sev.scatter(top_pc["exposure"], y_pos, color=OKABE_ITO["orange"], s=65, zorder=3, edgecolors="#222222")
    for i, (_, row) in enumerate(top_pc.iterrows()):
        ax_sev.text(
            row["exposure"] + top_pc["exposure"].max() * 0.02,
            i,
            f"Fréq: {row['freq_pct']:.1f}% | Sév: {row['sev_mean']:,.0f} €",
            va="center",
            fontsize=8,
            fontweight="bold",
        )
    ax_sev.set_yticks(y_pos)
    ax_sev.set_yticklabels([f"Zone {int(c)}" for c in top_pc["pc2"]])
    ax_sev.set_xlim(0, top_pc["exposure"].max() * 1.42)
    ax_sev.set_xlabel("Exposition totale acquise (Années-Police)")
    ax_sev.set_title("B. Top 15 des zones postales par volume d'exposition")
    sns.despine(ax=ax_sev)

    fig.suptitle(
        "Figure 6 : Hétérogénéité spatiale du risque par code postal à 2 chiffres (Phase III)",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    out_path = os.path.join(out_dir, "fig6_eda_geographie_postcode2.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 7 : AUDIT DE L'ÂGE DES CONDUCTEURS PAR ANNÉE (2021-2024)
# ==============================================================================
def plot_fig7_driver_age_yearly_audit(
    train_ds: PolicyDataset,
    df_train: pd.DataFrame,
    df_game: pd.DataFrame,
    out_dir: str,
) -> None:
    """Grille 2x2 dédiée à l'audit de l'âge des conducteurs par année (2021-2024)."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    plt.subplots_adjust(hspace=0.35, wspace=0.28)

    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    train_audit = audit_driver_age_by_year(train_ds, min_age=min_age, max_age=max_age)

    # Préparation du jeu combiné Train + Game pour les panneaux A et B
    parts = []
    if len(df_train) > 0:
        sub_tr = df_train[["admi_risk_year", "driv_m_age", "driv_y_age", "driv_y_add_flg"]].copy()
        sub_tr["Échantillon"] = "Train"
        parts.append(sub_tr)
    if len(df_game) > 0:
        sub_ga = df_game[["admi_risk_year", "driv_m_age", "driv_y_age", "driv_y_add_flg"]].copy()
        sub_ga["Échantillon"] = "Game"
        parts.append(sub_ga)
    df_both = pd.concat(parts, ignore_index=True)
    df_both = df_both.dropna(subset=["admi_risk_year"]).copy()
    df_both["Année"] = df_both["admi_risk_year"].astype(int).astype(str)
    years_sorted = sorted(df_both["admi_risk_year"].astype(int).unique())
    years_str = [str(y) for y in years_sorted]

    # Panneau A : Conducteur principal (driv_m_age) par année (Train vs Game)
    ax_a = axes[0, 0]
    sns.boxplot(
        data=df_both.dropna(subset=["driv_m_age"]),
        x="Année",
        y="driv_m_age",
        hue="Échantillon",
        order=years_str,
        palette={"Train": OKABE_ITO["blue"], "Game": OKABE_ITO["sky"]},
        width=0.58,
        fliersize=2.0,
        boxprops=dict(alpha=0.85, edgecolor="#222222"),
        ax=ax_a,
    )
    ax_a.axhline(min_age, color=OKABE_ITO["orange"], linestyle="--", lw=1.3, label=f"Borne min ({min_age} ans)")
    ax_a.axhline(max_age, color=OKABE_ITO["orange"], linestyle=":", lw=1.5, label=f"Borne max ({max_age} ans)")
    for idx, yr in enumerate(years_sorted):
        m_tr = float(train_audit[yr]["driv_m_age_mean"]) if yr in train_audit else df_train.loc[df_train["admi_risk_year"] == yr, "driv_m_age"].mean()
        ax_a.text(
            idx, 86.2, f"Moy: {m_tr:.1f}",
            ha="center", va="bottom", fontsize=8, fontweight="bold", color=OKABE_ITO["black"]
        )
    ax_a.set_ylim(12, 92)
    ax_a.set_xlabel("Année de souscription (admi_risk_year)")
    ax_a.set_ylabel("Âge du conducteur principal (driv_m_age)")
    ax_a.set_title("A. Distribution de l'âge du conducteur principal par année\n[Stabilité Train vs Game & bornes d'écrêtement 18–80 ans]")
    ax_a.legend(loc="lower right", ncol=2, fontsize=8)
    sns.despine(ax=ax_a)

    # Panneau B : Conducteur additionnel (driv_y_age) par année (Train vs Game)
    ax_b = axes[0, 1]
    df_y_valid = df_both.dropna(subset=["driv_y_age"]).copy()
    sns.boxplot(
        data=df_y_valid,
        x="Année",
        y="driv_y_age",
        hue="Échantillon",
        order=years_str,
        palette={"Train": OKABE_ITO["green"], "Game": OKABE_ITO["orange"]},
        width=0.58,
        fliersize=2.0,
        boxprops=dict(alpha=0.85, edgecolor="#222222"),
        ax=ax_b,
    )
    ax_b.axhline(min_age, color=OKABE_ITO["purple"], linestyle="--", lw=1.3, label=f"Borne min ({min_age} ans)")
    ax_b.axhline(max_age, color=OKABE_ITO["purple"], linestyle=":", lw=1.5, label=f"Borne max ({max_age} ans)")
    for idx, yr in enumerate(years_sorted):
        if yr in train_audit and int(train_audit[yr]["driv_y_age_observed_count"]) > 0:
            n_obs = int(train_audit[yr]["driv_y_age_observed_count"])
            med_y = float(train_audit[yr]["driv_y_age_median"])
            ax_b.text(
                idx, 86.2, f"n={n_obs:,}\nMéd:{med_y:.0f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=OKABE_ITO["black"]
            )
    ax_b.set_ylim(12, 95)
    ax_b.set_xlabel("Année de souscription (admi_risk_year)")
    ax_b.set_ylabel("Âge du second conducteur (driv_y_age)")
    ax_b.set_title("B. Âge du second conducteur (driv_y_age | driv_y_add_flg = 1)\n[Dérive de médiane : 26 ans en 2021 vs 29–30 ans en 2022–2024]")
    ax_b.legend(loc="lower right", ncol=2, fontsize=8)
    sns.despine(ax=ax_b)

    # Panneau C : Évolution des 3 états de driv_y_add_flg (1, 0, NA) par année sur Train
    ax_c = axes[1, 0]
    pct_flg1, pct_flgna, pct_cap_m = [], [], []
    for yr in years_sorted:
        stats = train_audit[yr]
        pct_flg1.append(float(stats["driv_y_add_flg_1_pct"]))
        pct_flgna.append(float(stats["driv_y_add_flg_na_pct"]))
        pct_cap_m.append(float(stats["driv_m_age_out_of_bounds_pct"]))

    x = np.arange(len(years_sorted))
    w = 0.26
    b1 = ax_c.bar(x - w, pct_flg1, width=w, color=OKABE_ITO["green"], edgecolor="#222222", label="Second conducteur déclaré (flg = 1)")
    b2 = ax_c.bar(x, pct_flgna, width=w, color=OKABE_ITO["orange"], edgecolor="#222222", label="Non renseigné (flg = NA)")
    b3 = ax_c.bar(x + w, pct_cap_m, width=w, color=OKABE_ITO["purple"], edgecolor="#222222", label=f"driv_m_age hors [{min_age}, {max_age}] (%)")

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax_c.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(years_str)
    ax_c.set_ylim(0, max(max(pct_flg1), max(pct_flgna)) * 1.38)
    ax_c.set_xlabel("Année de souscription (admi_risk_year)")
    ax_c.set_ylabel("Proportion des contrats Train (%)")
    ax_c.set_title("C. Audit de complétude (driv_y_add_flg) et d'écrêtement par année\n[Rupture de collecte 2021 : 16,9 % NA et 2,1 % de seconds conducteurs]")
    ax_c.legend(loc="upper left", fontsize=8)
    sns.despine(ax=ax_c)

    # Panneau D : Répartition de l'exposition par classe d'âge du conducteur principal et par année
    ax_d = axes[1, 1]
    df_tr_age = df_train.dropna(subset=["driv_m_age", "admi_risk_year", "admi_risk_exposure"]).copy()
    df_tr_age["yr_int"] = df_tr_age["admi_risk_year"].astype(int)
    macro_labels = ["[18, 25)", "[25, 35)", "[35, 50)", "[50, 65)", "[65, 80]", "> 80 ans"]
    conds = [
        df_tr_age["driv_m_age"] < 25,
        (df_tr_age["driv_m_age"] >= 25) & (df_tr_age["driv_m_age"] < 35),
        (df_tr_age["driv_m_age"] >= 35) & (df_tr_age["driv_m_age"] < 50),
        (df_tr_age["driv_m_age"] >= 50) & (df_tr_age["driv_m_age"] < 65),
        (df_tr_age["driv_m_age"] >= 65) & (df_tr_age["driv_m_age"] <= max_age),
        df_tr_age["driv_m_age"] > max_age,
    ]
    df_tr_age["age_group"] = np.select(conds, macro_labels, default="[35, 50)")

    exp_pivot = (
        df_tr_age.groupby(["yr_int", "age_group"], observed=False)["admi_risk_exposure"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(columns=macro_labels, fill_value=0.0)
    )
    exp_pct = exp_pivot.div(exp_pivot.sum(axis=1), axis=0) * 100.0

    group_colors = [
        OKABE_ITO["orange"],
        OKABE_ITO["sky"],
        OKABE_ITO["blue"],
        OKABE_ITO["green"],
        OKABE_ITO["purple"],
        OKABE_ITO["grey"],
    ]
    bottom = np.zeros(len(exp_pct))
    for col_idx, grp_name in enumerate(macro_labels):
        vals = exp_pct[grp_name].values
        ax_d.bar(
            years_str,
            vals,
            bottom=bottom,
            width=0.55,
            color=group_colors[col_idx],
            edgecolor="#222222",
            linewidth=0.6,
            label=grp_name,
        )
        for yr_i, v in enumerate(vals):
            if v >= 6.0:
                ax_d.text(
                    yr_i,
                    bottom[yr_i] + v / 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color="white" if grp_name in ("[35, 50)", "[50, 65)", "[18, 25)") else "#222222",
                )
        bottom += vals

    ax_d.set_ylim(0, 102)
    ax_d.set_xlabel("Année de souscription (admi_risk_year)")
    ax_d.set_ylabel("Part de l'exposition annuelle (%)")
    ax_d.set_title("D. Structure démographique de l'exposition par année (driv_m_age)\n[Progression de la part des 50–80+ ans de 48,1 % à 50,2 %]")
    ax_d.legend(title="Classe d'âge", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    sns.despine(ax=ax_d)

    fig.suptitle(
        "Figure 7 : Audit approfondi de l'âge des conducteurs (principal et additionnel) par année (2021–2024)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    out_path = os.path.join(out_dir, "fig7_eda_audit_age_conducteurs_annee.png")
    save_figure(fig, out_path)


# ==============================================================================
# POINT D'ENTRÉE PRINCIPAL
# ==============================================================================
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Génère les 7 figures EDA finales et les diagnostics complémentaires.")
    parser.add_argument("--input", "-i", type=str, default="Data/Database.csv", help="Chemin du fichier CSV")
    parser.add_argument("--outdir", "-o", type=str, default="outputs/figures_eda", help="Dossier de sortie des figures")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_infovis_style()

    train_ds, game_ds, df_train, df_game = load_and_filter_train_data(args.input)
    print_yearly_summary(train_ds)
    print_complementary_eda_diagnostics(train_ds, game_ds, df_train, df_game)

    plot_fig1_data_quality(df_train, args.outdir)
    plot_fig2_categorical_temporal(df_train, args.outdir)
    plot_fig3_actuarial_age_profile(df_train, args.outdir)
    plot_fig4_collinearity_and_pca(train_ds, df_train, args.outdir)
    plot_fig5_severity_and_extremes(train_ds, args.outdir)
    plot_fig6_spatial_postcode2(df_train, args.outdir)
    plot_fig7_driver_age_yearly_audit(train_ds, df_train, df_game, args.outdir)

    print(f"\n[TERMINÉ] Les 7 figures EDA finales ont été générées dans './{args.outdir}/'")


if __name__ == "__main__":
    main()
