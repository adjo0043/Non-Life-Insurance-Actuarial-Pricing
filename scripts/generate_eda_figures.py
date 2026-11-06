#!/usr/bin/env python3
"""Script de visualisation exploratoire (EDA) pour le projet de tarification Non-Vie.

S'appuie sur les structures immuables et les fonctions testées du package ``actuarial_pricing``
(``domain``, ``preprocessing``, ``analytics``, ``modeling``, ``pricing``).
"""

from __future__ import annotations

import argparse
import os
import sys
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
from actuarial_pricing.analytics.exposure import (  # noqa: E402
    GroupedClaimsTable,
    audit_exposure_proportionality,
    claims_by_year_and_level,
    one_way_claims_table,
    severity_inflation_index,
)

# ==============================================================================
# 0. PARAMÈTRES DE L'ANALYSE
# ==============================================================================
REFERENCE_YEAR: int = 2024            # année de référence prospective (indexation des sévérités)
MIN_EXCEEDANCES: int = 30             # contrainte k(u) >= 30 du projet
RARE_LEVEL_MIN_EXPOSURE: float = 100.0
N_QUANTILE_BINS: int = 8              # classes des analyses univariées des variables continues

# Variables des analyses univariées : (colonne, discrétisation par quantiles ?)
ONE_WAY_VARIABLES: tuple[tuple[str, bool], ...] = (
    ("veh_power", True),
    ("veh_value", True),
    ("veh_weight", True),
    ("veh_age", True),
    ("cont_seniority", True),
    ("veh_years_claim_free", True),
    ("veh_fuel", False),
    ("veh_use", False),
    ("veh_type", False),
    ("veh_make", False),
    ("veh_seats", False),
    ("driv_y_add_flg", False),
)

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
        df["average_severity"] = np.divide(amounts, claims, out=np.full_like(amounts, np.nan), where=claims >= 1.0)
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
    print(f"[INFO] Portefeuille total chargé : {dataset.size():,} polices validées (PolicyDataset).")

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


# ==============================================================================
# 4. DIAGNOSTICS COMPLÉMENTAIRES
# ==============================================================================
def _quantile_edges(values: np.ndarray, n_bins: int) -> list[float]:
    """Bornes [a, b) de classes quantiles d'une variable continue (NaN ignorés)."""
    v = values[np.isfinite(values)]
    q = np.unique(np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1)))
    edges = [float(x) for x in q]
    edges[-1] = float(np.nextafter(edges[-1], np.inf)) + 1e-9 * max(abs(edges[-1]), 1.0)
    if len(edges) < 2:
        edges = [float(v.min()), float(v.min()) + 1.0]
    return edges


def _print_grouped_table(table: GroupedClaimsTable, *, extra: dict[str, np.ndarray] | None = None) -> None:
    """Affiche un GroupedClaimsTable dans le terminal."""
    head = (
        f"   {'Groupe':<26} | {'Polices':>9} | {'Expo (AP)':>10} | {'Sin.':>6} | {'Fréq. (%)':>9} | "
        f"{'IC 95 % (%)':>15} | {'Sév. moy (€)':>12} | {'Sév. méd (€)':>12}"
    )
    extra = extra or {}
    for name in extra:
        head += f" | {name:>10}"
    print(head)
    for i, lab in enumerate(table.labels):
        line = (
            f"   {lab:<26} | {int(table.n_policies[i]):>9,} | {table.exposure[i]:>10,.1f} | "
            f"{int(table.claims[i]):>6,} | {100 * table.frequency[i]:>9.2f} | "
            f"[{100 * table.freq_ci_low[i]:>5.2f} ; {100 * table.freq_ci_high[i]:>5.2f}] | "
            f"{table.severity_mean[i]:>12,.0f} | {table.severity_median[i]:>12,.0f}"
        )
        for arr in extra.values():
            line += f" | {arr[i]:>10.4f}"
        print(line)


def print_complementary_eda_diagnostics(
    train_ds: PolicyDataset,
    game_ds: PolicyDataset,
    df_train: pd.DataFrame,
    df_game: pd.DataFrame,
) -> dict[str, object]:
    """Calcule et affiche les blocs de diagnostics de fin d'EDA.

    Returns:
        Dictionnaire des objets calculés réutilisés par les figures et l'export CSV.
    """
    results: dict[str, object] = {}
    print("\n" + "=" * 95)
    print("DIAGNOSTICS MÉTHODOLOGIQUES COMPLÉMENTAIRES DE FIN D'ANALYSE EXPLORATOIRE")
    print("=" * 95)

    # ------------------------------------------------------------------
    # BLOC 1 : Comparaison train / game, imputation, modalités rares
    # ------------------------------------------------------------------
    print(
        f"\n1. COMPARAISON STRUCTURELLE TRAIN (n = {train_ds.size():,}) VS GAME (n = {game_ds.size():,}) "
        "& AUDIT DES MODALITÉS"
    )
    print("-" * 95)
    print("   a) Répartition par année de souscription (admi_risk_year) :")
    print(f"      {'Année':<8} | {'Train (n)':>12} | {'Train (%)':>10} | {'Game (n)':>12} | {'Game (%)':>10}")
    yr_tr = train_ds.column_array("admi_risk_year")
    yr_ga = game_ds.column_array("admi_risk_year") if game_ds.size() > 0 else np.array([], dtype=np.int64)
    for yr in sorted({int(y) for y in np.unique(yr_tr)} | {int(y) for y in np.unique(yr_ga)}):
        n_tr = int(np.sum(yr_tr == yr))
        n_ga = int(np.sum(yr_ga == yr))
        print(
            f"      {yr:<8} | {n_tr:>12,} | {n_tr / max(train_ds.size(), 1) * 100:>9.2f}% | "
            f"{n_ga:>12,} | {n_ga / max(game_ds.size(), 1) * 100:>9.2f}%"
        )

    exp_tr = train_ds.column_array("admi_risk_exposure")
    exp_ga = game_ds.column_array("admi_risk_exposure") if game_ds.size() > 0 else np.array([np.nan])
    capper = DriverAgeCapper(*DRIVER_AGE_CAPPING_BOUNDS).fit(train_ds)
    train_capped = capper.transform_dataset(train_ds)
    imputer = MissingValueImputer().fit(train_capped)
    train_imputed = imputer.transform_dataset(train_capped)
    print("\n   b) Exposition, valeurs manquantes et médianes d'imputation (calibrées sur train) :")
    print(
        f"      - Exposition : moyenne train = {exp_tr.mean():.4f} | game = {np.nanmean(exp_ga):.4f} ; "
        f"min = {exp_tr.min():.6f} | max = {exp_tr.max():.6f}"
    )
    for col in ["veh_years_claim_free", "driv_y_age", "driv_y_add_flg"]:
        na_tr = float(np.isnan(train_ds.column_array(col)).mean() * 100.0)
        na_ga = float(np.isnan(game_ds.column_array(col)).mean() * 100.0) if game_ds.size() > 0 else np.nan
        print(f"      - Valeurs manquantes {col:<22} : train = {na_tr:>6.2f}% | game = {na_ga:>6.2f}%")
    print(
        f"      - Médianes : veh_years_claim_free = {imputer.median_claim_free_years:.1f} ans | "
        f"driv_y_age (si flg = 1) = {imputer.median_young_driver_age:.1f} ans"
    )
    print(
        f"      - Indicatrices (train) : flg_driv_m_age = {int(extract_flg_driv_m_age(train_imputed).sum()):,} | "
        f"flg_veh_age = {int(extract_flg_veh_age(train_imputed, max_veh_age=VEHICLE_AGE_CAP).sum()):,} | "
        f"flg_missing_ycf = {int(extract_flg_missing_ycf(train_imputed).sum()):,}"
    )

    print(
        f"\n   c) Modalités inédites ou rares (< {RARE_LEVEL_MIN_EXPOSURE:.0f} AP sur train -> {UNSEEN_CATEGORY_TOKEN}) :"
    )
    print(
        f"      {'Variable':<22} | {'Mod. train':>10} | {'Mod. game':>9} | {'Inédites':>8} | "
        f"{'Rares':>5} | {'Min. sin./mod.':>14} | {'Lignes game regroupées':>24}"
    )
    harmonizer_all = CategoryHarmonizer(min_exposure=0.0, min_count=1).fit(train_ds)
    harmonizer_rare = CategoryHarmonizer(min_exposure=RARE_LEVEL_MIN_EXPOSURE, min_count=1).fit(train_ds)
    game_harm = harmonizer_rare.transform_dataset(game_ds) if game_ds.size() > 0 else PolicyDataset()
    claims_tr = train_ds.column_array("claim_number")
    for col in ["veh_make", "veh_fuel", "veh_type", "veh_use"]:
        all_mods = harmonizer_all.known_categories[col]
        kept = harmonizer_rare.known_categories[col]
        vals_tr = np.asarray(train_ds.column_array(col)).astype(str)
        min_claims = min(int(claims_tr[vals_tr == m].sum()) for m in all_mods)
        ga_vals = set(str(x) for x in game_ds.column_array(col)) if game_ds.size() > 0 else set()
        unseen = ga_vals - set(all_mods)
        n_grouped = int(np.sum(game_harm.column_array(col) == UNSEEN_CATEGORY_TOKEN)) if game_ds.size() > 0 else 0
        print(
            f"      {col:<22} | {len(all_mods):>10} | {len(ga_vals):>9} | {len(unseen):>8} | "
            f"{len(all_mods - kept):>5} | {min_claims:>14,} | "
            f"{n_grouped:>12,} ({n_grouped / max(game_ds.size(), 1) * 100:>6.2f}%)"
        )
        if unseen:
            print(f"         -> Modalités inédites dans game pour {col} : {sorted(unseen)}")

    pc_tr = format_cat_series(df_train["geo_postcode_2digits"], is_int_code=True)
    pc_ga = format_cat_series(df_game["geo_postcode_2digits"], is_int_code=True) if len(df_game) > 0 else pd.Series(dtype=str)
    grp_pc = df_train.groupby(pc_tr).agg(expo=("admi_risk_exposure", "sum"), sin=("claim_number", "sum"))
    kept_pc = set(grp_pc.index[grp_pc["expo"] >= RARE_LEVEL_MIN_EXPOSURE])
    n_pc_grouped = int((~pc_ga.isin(kept_pc)).sum())
    print(
        f"      {'geo_postcode_2digits':<22} | {pc_tr.nunique():>10} | {pc_ga.nunique():>9} | "
        f"{len(set(pc_ga.unique()) - set(pc_tr.unique())):>8} | {int((grp_pc['expo'] < RARE_LEVEL_MIN_EXPOSURE).sum()):>5} | "
        f"{int(grp_pc['sin'].min()):>14,} | {n_pc_grouped:>12,} ({n_pc_grouped / max(len(df_game), 1) * 100:>6.2f}%)"
    )

    seats_tab = one_way_claims_table(train_ds, "veh_seats")
    van_share = (
        df_train.assign(seats=format_cat_series(df_train["veh_seats"], is_int_code=True))
        .groupby("seats")["veh_type"].apply(lambda s: float((s == "van").mean() * 100.0))
    )
    print("\n   d) Nombre de places (veh_seats) :")
    _print_grouped_table(seats_tab, extra={"Part van": np.array([van_share.get(l, np.nan) / 100 for l in seats_tab.labels])})
    cram_seats = compute_cramers_v_matrix(
        train_ds, columns=["veh_seats", "veh_type"],
        discretized_num_cols={"veh_seats": [0.5, 2.5, 3.5, 4.5, 5.5, 99.5]},
    )
    top = int(np.argmax(seats_tab.exposure))
    print(
        f"      -> V de Cramér veh_seats vs veh_type = {float(cram_seats.matrix[0, 1]):.4f} ; modalité la plus exposée : "
        f"{seats_tab.labels[top]} places ({seats_tab.exposure[top] / seats_tab.exposure.sum() * 100:.2f} % de l'exposition)."
    )

    # ------------------------------------------------------------------
    # BLOC 2 : Loi de N, modèles de référence, dispersion du modèle homogène
    # ------------------------------------------------------------------
    print("\n2. DISTRIBUTION DE CLAIM_NUMBER, MODÈLES DE RÉFÉRENCE ET DISPERSION DU MODÈLE HOMOGÈNE")
    print("-" * 95)
    counts = claims_tr.astype(np.int64)
    max_n = int(counts.max())
    for k_val in range(0, max(max_n, 1) + 1):
        cnt = int(np.sum(counts == k_val))
        print(f"   claim_number == {k_val:<10} | {cnt:>12,} | {cnt / counts.size * 100:>9.4f}%")
    print(f"   -> max N_i = {max_n} : réponse {'BINAIRE' if max_n <= 1 else 'de comptage (multi-sinistrés présents)'}.")
    results["max_claim_number"] = max_n

    unfitted_freq = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE)
    base_freq = unfitted_freq.fit(train_ds)
    base_sev = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE).fit(train_ds)
    engine = TechnicalTariffEngine(freq_model=base_freq, sev_model=base_sev, calibration_factor=1.0)
    pure_prem = engine.predict_technical_premium(train_ds)
    cv_report = cross_validate_model(unfitted_freq, train_ds, n_splits=5, strategy="stratified_kfold")
    temporal_dev = evaluate_temporal_stability(unfitted_freq, train_ds)
    print(f"   - lambda_bar = sum(N) / sum(e)                : {base_freq.lambda_bar:.6f} ({base_freq.lambda_bar * 100:.2f} %)")
    print(f"   - severity_bar = sum(C) / sum(N)              : {base_sev.severity_bar:,.2f} €")
    print(f"   - Somme des primes pures = somme des coûts    : {float(pure_prem.sum()):,.2f} € "
          f"(charge observée {float(train_ds.column_array('claim_amount').sum()):,.2f} €)")
    print(f"   - Validation croisée 5 plis (déviance Poisson): {cv_report.mean_score:.4f} ± {cv_report.std_score:.4f}")
    print("   - Déviance Poisson par année                  : "
          + ", ".join(f"{yr}: {dev:.4f}" for yr, dev in sorted(temporal_dev.items())))

    # ------------------------------------------------------------------
    # BLOC 3 : Proportionnalité de la fréquence à l'exposition
    # ------------------------------------------------------------------
    print("\n3. PROPORTIONNALITÉ DE LA FRÉQUENCE À L'EXPOSITION (OFFSET ln e_i À COEFFICIENT 1)")
    print("-" * 95)
    audit = audit_exposure_proportionality(train_ds)
    results["exposure_audit"] = audit
    _print_grouped_table(audit.table, extra={"Part X2": audit.pearson_share})
    print(
        f"   - phi de Pearson du modèle homogène mu_i = lambda_bar * e_i : {audit.phi_pearson:.4f} "
        "(~ 1 attendu si la fréquence est proportionnelle à e_i et N_i binaire)"
    )
    print(
        f"   - N ~ Poisson(exp(a + b ln e)) : b = {audit.beta_log_exposure:.4f} "
        f"(SE {audit.se_beta_log_exposure:.4f}) ; test b = 1 : Delta D = {audit.lr_statistic:.1f} (1 ddl), "
        f"p = {audit.lr_p_value:.2e}"
    )

    # ------------------------------------------------------------------
    # BLOC 4 : Année d'exercice x indicatrices de collecte
    # ------------------------------------------------------------------
    print("\n4. CONFUSION ENTRE ANNÉE D'EXERCICE ET COLLECTE DES DONNÉES")
    print("-" * 95)
    flg_ycf = np.asarray(extract_flg_missing_ycf(train_ds), dtype=np.int64)
    tab_ycf = claims_by_year_and_level(train_ds, "flg_missing_ycf", values=flg_ycf)
    tab_drv = claims_by_year_and_level(train_ds, "driv_y_add_flg")
    results["year_x_flg_missing_ycf"] = tab_ycf
    results["year_x_driv_y_add_flg"] = tab_drv
    print("   a) admi_risk_year x flg_missing_ycf (1 = veh_years_claim_free manquant) :")
    _print_grouped_table(tab_ycf)
    print("\n   b) admi_risk_year x driv_y_add_flg (0 / 1 / Missing) :")
    _print_grouped_table(tab_drv)

    # ------------------------------------------------------------------
    # BLOC 5 : Sensibilité du V de Cramér au nombre de classes
    # ------------------------------------------------------------------
    print("\n5. SENSIBILITÉ DU V DE CRAMÉR AU NOMBRE DE CLASSES (K = 3, 5, 10)")
    print("-" * 95)
    for c1, c2 in [("veh_power", "veh_value"), ("veh_age", "veh_value"), ("driv_m_age", "cont_seniority"), ("veh_make", "veh_value")]:
        vals = [float(compute_cramers_v_matrix(train_ds, columns=[c1, c2], n_bins=k).matrix[0, 1]) for k in (3, 5, 10)]
        print(f"   {c1 + ' vs ' + c2:<34} | " + " | ".join(f"K={k}: {v:.4f}" for k, v in zip((3, 5, 10), vals)))

    # ------------------------------------------------------------------
    # BLOC 6 : Décomposition fréquence x sévérité et inflation des sévérités
    # ------------------------------------------------------------------
    print("\n6. DÉCOMPOSITION FRÉQUENCE x SÉVÉRITÉ ET INFLATION DES SÉVÉRITÉS")
    print("-" * 95)
    if max_n <= 1:
        print(
            "   - max N_i = 1 sur train : E[C | X] = P(N = 1 | X) * E[S | X, N = 1] est une identité ; "
            "l'hypothèse d'indépendance fréquence-sévérité n'est pas requise."
        )
    else:
        print("   - Des multi-sinistrés existent : l'indépendance conditionnelle de N et des coûts est requise.")
    print("   - Le produit pi_f x pi_S reste biaisé si E[S | X] dépend de e_i : voir la sévérité par tranche "
          "d'exposition au bloc 3 (colonnes Sév. moy / Sév. méd).")
    index = severity_inflation_index(train_ds, base_year=REFERENCE_YEAR)
    results["inflation_index"] = index
    print(f"   - Indice d'indexation des sévérités (niveau {REFERENCE_YEAR}) : "
          + ", ".join(f"{y}: x{f:.4f}" for y, f in sorted(index.items())))

    # ------------------------------------------------------------------
    # BLOC 7 : Modalités de référence
    # ------------------------------------------------------------------
    print("\n7. MODALITÉS DE RÉFÉRENCE (EXPOSITION MAXIMALE)")
    print("-" * 95)
    total_exp = df_train["admi_risk_exposure"].sum()
    for col in ["veh_type", "veh_use", "veh_fuel", "veh_make", "veh_seats", "driv_y_add_flg", "admi_risk_year"]:
        s_col = format_cat_series(df_train[col], is_int_code=col in ("driv_y_add_flg", "admi_risk_year", "veh_seats"))
        grp = df_train.groupby(s_col)["admi_risk_exposure"].sum().sort_values(ascending=False)
        print(f"   {col:<22} | {str(grp.index[0]):>12} | {grp.iloc[0]:>12,.1f} AP | {grp.iloc[0] / total_exp * 100:>6.2f} %")
    print(f"   -> admi_risk_year : la référence tarifaire retenue est {REFERENCE_YEAR} (choix prospectif, "
          "et non la modalité la plus exposée si elles diffèrent).")
    print("=" * 95)
    return results


# ==============================================================================
# FIGURE 1 : QUALITÉ DES DONNÉES, VALEURS MANQUANTES & BORNES D'ÉCRÊTEMENT
# ==============================================================================
_INTEGER_HIST_COLUMNS = frozenset({"driv_m_age", "veh_age", "cont_seniority"})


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
        elif col_name == "driv_y_add_flg" and "admi_risk_year" in df.columns:
            na_21 = df.loc[df["admi_risk_year"] == 2021, col_name].isna().mean() * 100
            na_24 = df.loc[df["admi_risk_year"] == 2024, col_name].isna().mean() * 100
            extra = f" (21: {na_21:.0f}% | 24: {na_24:.0f}%)"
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

        # Variables entières : une barre par valeur (discrete=True) afin d'éviter l'artefact
        # de largeur de classe non entière de bins=40 (barres alternant 1 et 2 valeurs entières).
        if col in _INTEGER_HIST_COLUMNS:
            sns.histplot(plot_series, discrete=True, kde=True, color=color, edgecolor="white", alpha=0.65, ax=ax)
        else:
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

    out_path = os.path.join(out_dir, "fig1_eda_qualite_et_bornes.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 2 : STRUCTURE TEMPORELLE (2021-2024) & CATÉGORIES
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
        seats = df["veh_seats"].dropna()
        s5_pct = (df["veh_seats"] == 5).mean() * 100.0
        s23_van_pct = (df.loc[df["veh_type"] == "van", "veh_seats"].isin([2, 3])).mean() * 100.0
        ax.text(
            0.97,
            0.18,
            f"Audit veh_seats ({int(seats.min())}–{int(seats.max())} places) :\n"
            f"• 5 places : {s5_pct:.1f}% des polices\n• Vans en 2–3 places : {s23_van_pct:.1f}%",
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

    out_path = os.path.join(out_dir, "fig3_eda_profil_age_exposition.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 4 : COLINÉARITÉ (PEARSON, SPEARMAN PONDÉRÉS, V DE CRAMÉR & ACP)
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

    # Pondération par l'exposition : la structure décrite est celle du portefeuille en
    # années-police (celle que voient les modèles via l'offset), pas en nombre de lignes.
    pearson_res = compute_pearson_matrix(train_ds, columns=num_cols, weights="exposure")
    spearman_res = compute_spearman_matrix(train_ds, columns=num_cols, weights="exposure")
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
    ax_pear.set_title("A. Pearson (r), pondéré par l'exposition\n[Sensible aux valeurs extrêmes et relations linéaires]")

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
    ax_spear.set_title("B. Spearman (rho_S), pondéré par l'exposition\n[Robuste aux queues lourdes et relations monotones]")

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

    # Panneau C : V de Cramér (compute_cramers_v_matrix)
    ax_cat = axes[1, 0]
    # L'année d'exercice (incluse par défaut) et les indicatrices de collecte sont ajoutées :
    # la confusion entre année et données manquantes doit apparaître dans la matrice.
    flag_cols = [c for c in ("flg_missing_ycf", "flg_driv_m_age", "flg_veh_age") if c in df.columns]
    cramer_res = compute_cramers_v_matrix(
        train_ds,
        n_bins=5,
        extra_arrays={c: df[c].to_numpy() for c in flag_cols},
    )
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
        cbar_kws={"label": "V de Cramér", "shrink": 0.80},
        ax=ax_cat,
    )
    ax_cat.set_title("C. V de Cramér\n[Catégorielles, année, indicatrices + continues en 5 quantiles]")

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

    out_path = os.path.join(out_dir, "fig4_eda_colinearite_spearman_cramer_acp.png")
    save_figure(fig, out_path)


# ==============================================================================
# FIGURE 5 : SÉVÉRITÉ, VALEURS EXTRÊMES (SÉVÉRITÉS INDEXÉES) & RATIO COÛT/VALEUR
# ==============================================================================
def plot_fig5_severity_and_extremes(
    train_ds: PolicyDataset,
    out_dir: str,
    inflation_index: dict[int, float] | None,
) -> None:
    """Sévérité, valeurs extrêmes (Mean Excess + Hill) sur sévérités indexées, et ratio coût/valeur.

    Les sévérités sont indexées au niveau de ``REFERENCE_YEAR`` : sans indexation, la queue
    mélange des exercices dont le coût moyen diffère de plusieurs dizaines de pourcents.
    """
    claims_ds = train_ds.filter_positive_claims()
    if claims_ds.size() == 0:
        print("[ATTENTION] Aucun sinistre positif : figure 5 non produite.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5))
    plt.subplots_adjust(wspace=0.30)

    sev_raw = claims_ds.column_array("claim_amount") / claims_ds.column_array("claim_number")
    years = claims_ds.column_array("admi_risk_year").astype(np.int64)
    factors = np.array([inflation_index[int(y)] for y in years]) if inflation_index else np.ones_like(sev_raw)
    s_idx = np.sort((sev_raw * factors)[sev_raw > 0.0])
    tag = f"indexée {REFERENCE_YEAR}" if inflation_index else "non indexée"

    # Panneau A : distribution log10 de la sévérité indexée
    ax = axes[0]
    sns.histplot(np.log10(s_idx), bins=45, kde=True, color=OKABE_ITO["blue"], edgecolor="white", alpha=0.65, ax=ax)
    n_micro = int((s_idx < 50.0).sum())
    p95, p99 = float(np.quantile(s_idx, 0.95)), float(np.quantile(s_idx, 0.99))
    ax.axvline(np.log10(50.0), color=OKABE_ITO["purple"], linestyle="--", lw=1.3, label=f"< 50 € : {n_micro}")
    ax.axvline(np.log10(p95), color=OKABE_ITO["green"], linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax.axvline(np.log10(p99), color=OKABE_ITO["orange"], linestyle=":", lw=1.6, label=f"P99 : {p99:,.0f} €")
    ax.set_xlabel(f"log10(coût moyen par sinistre, € {tag})")
    ax.set_ylabel("Nombre de polices sinistrées")
    ax.set_title(f"A. Distribution de la sévérité ({tag})")
    ax.legend(loc="upper left", fontsize=8)
    sns.despine(ax=ax)

    # Panneau B : Mean Excess Plot + Hill
    ax = axes[1]
    me = compute_mean_excess(train_ds, min_exceedances=MIN_EXCEEDANCES, inflation_index=inflation_index)
    evt = select_extreme_claim_threshold(train_ds, min_exceedances=MIN_EXCEEDANCES, inflation_index=inflation_index)
    u_star = evt.recommended_threshold
    k_star = evt.exceedance_counts[evt.candidate_thresholds.index(u_star)]
    u, e_u = me["thresholds"], me["mean_excess"]
    reliable = me["ci_reliable"]
    print(
        f"[INFO] Valeurs extrêmes ({tag}) : u* = {u_star:,.2f} € (k = {k_star}) | P95 = {p95:,.0f} € | "
        f"P99 = {p99:,.0f} € | IC du Mean Excess valide sur {int(reliable.sum())}/{reliable.size} seuils (Hill < 1/2)."
    )
    ax.plot(u, e_u, "-o", color=OKABE_ITO["black"], markersize=3.5, lw=1.5, label="Excès moyen e_n(u)")
    ax.fill_between(
        u, me["ci_lower"], me["ci_upper"], where=reliable, color=OKABE_ITO["sky"], alpha=0.35,
        label="IC 95 % (k >= 30, Hill < 1/2)",
    )
    ax.axvline(p95, color=OKABE_ITO["green"], linestyle="--", lw=1.3, label=f"P95 : {p95:,.0f} €")
    ax.axvline(p99, color=OKABE_ITO["orange"], linestyle=":", lw=1.5, label=f"P99 : {p99:,.0f} €")
    ax.axvline(u_star, color=OKABE_ITO["purple"], linestyle="-.", lw=1.3, label=f"u* (heuristique) : {u_star:,.0f} €")
    ax.set_xlabel(f"Seuil u (€ {tag})")
    ax.set_ylabel("E[S - u | S > u] (€)")
    ax.set_title("B. Mean Excess Plot et estimateur de Hill")
    ax.legend(loc="upper left", fontsize=8)
    sns.despine(ax=ax)
    hill = compute_hill_estimator(train_ds, min_k=MIN_EXCEEDANCES, max_k=400, inflation_index=inflation_index)
    if len(hill["k_values"]) > 0:
        ax_in = ax.inset_axes([0.52, 0.14, 0.44, 0.36])
        ax_in.plot(hill["k_values"], hill["hill_estimates"], color=OKABE_ITO["orange"], lw=1.3)
        ax_in.axhline(0.5, color=OKABE_ITO["grey"], lw=0.8, linestyle="--")
        ax_in.set_title("Hill xi vs k", fontsize=7.5, fontweight="bold")
        ax_in.set_xlabel("k", fontsize=7)
        ax_in.tick_params(labelsize=6.5)

    # Panneau C : ratio coût / valeur (montants nominaux, tableaux alignés renvoyés par l'audit)
    ax = axes[2]
    ra = audit_claim_to_value_ratio(train_ds, ratio_threshold=1.0)
    ratios = np.asarray(ra["ratios"])
    v_val, s_val = np.asarray(ra["veh_values"]), np.asarray(ra["severities"])
    over = ratios > 1.0
    print(
        f"[INFO] Ratio coût/valeur : {ra['n_exceeding']:,} / {ra['n_claiming_policies']:,} sinistrés > 1 "
        f"({ra['pct_exceeding']:.2f} %) | médiane = {ra['median_ratio']:.4f} | max = {ra['max_ratio']:.2f}."
    )
    ax.scatter(v_val[~over], s_val[~over], color=OKABE_ITO["blue"], alpha=0.25, s=18, edgecolors="none",
               label=f"Ratio <= 1 ({int((~over).sum()):,})")
    ax.scatter(v_val[over], s_val[over], color=OKABE_ITO["orange"], marker="^", alpha=0.75, s=34,
               edgecolor="#222222", linewidth=0.4, label=f"Ratio > 1 ({int(over.sum()):,})")
    lo = max(100.0, float(min(v_val.min(), s_val.min())))
    hi = float(max(v_val.max(), s_val.max()))
    ax.plot([lo, hi], [lo, hi], "--", color=OKABE_ITO["black"], lw=1.3, label="Ratio = 1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Valeur du véhicule (€, échelle log)")
    ax.set_ylabel("Coût moyen du sinistre (€ nominaux, échelle log)")
    ax.set_title("C. Coût du sinistre vs valeur du véhicule")
    ax.legend(loc="lower right", fontsize=8)
    sns.despine(ax=ax)

    save_figure(fig, os.path.join(out_dir, "fig5_eda_severite_extremes_et_ratio.png"))


# ==============================================================================
# FIGURE 6 : ENTONNOIR GÉOGRAPHIQUE PAR CODE POSTAL À 2 CHIFFRES
# ==============================================================================
def plot_fig6_spatial_postcode2(train_ds: PolicyDataset, out_dir: str) -> None:
    """Graphique en entonnoir : fréquence par zone postale en fonction de son exposition.

    Sous l'hypothèse d'homogénéité, la fréquence d'une zone d'exposition E suit
    approximativement N(lambda, lambda / E) : les bandes lambda +/- 1.96 sqrt(lambda / E)
    séparent le bruit d'échantillonnage d'un effet géographique.
    """
    tab = one_way_claims_table(train_ds, "geo_postcode_2digits")
    lam = float(tab.claims.sum() / tab.exposure.sum())
    fig, (ax_f, ax_s) = plt.subplots(1, 2, figsize=(15.5, 6.2))
    plt.subplots_adjust(wspace=0.28)

    e_grid = np.geomspace(max(tab.exposure.min(), 1.0), tab.exposure.max() * 1.05, 200)
    for z, ls in ((1.96, "--"), (3.0, ":")):
        band = z * np.sqrt(lam / e_grid)
        ax_f.plot(e_grid, 100 * (lam + band), ls, color=OKABE_ITO["grey"], lw=1.1, label=f"lambda ± {z:g} sqrt(lambda/E)")
        ax_f.plot(e_grid, 100 * np.maximum(lam - band, 0.0), ls, color=OKABE_ITO["grey"], lw=1.1)
    z_scores = (tab.frequency - lam) / np.sqrt(lam / tab.exposure)
    colors = np.where(np.abs(z_scores) > 1.96, OKABE_ITO["orange"], OKABE_ITO["blue"])
    ax_f.scatter(tab.exposure, 100 * tab.frequency, c=colors, s=36, edgecolors="#222222", linewidths=0.5, zorder=3)
    for j, i in enumerate(np.argsort(-np.abs(z_scores))[:6]):
        ax_f.annotate(f"Zone {tab.labels[i]}", (tab.exposure[i], 100 * tab.frequency[i]),
                      xytext=(5, 4 if j % 2 == 0 else -11), textcoords="offset points", fontsize=8, fontweight="bold")
    ax_f.axhline(100 * lam, color=OKABE_ITO["black"], lw=1.2, label=f"lambda = {100 * lam:.2f} %")
    if tab.exposure.min() < RARE_LEVEL_MIN_EXPOSURE:
        ax_f.axvline(RARE_LEVEL_MIN_EXPOSURE, color=OKABE_ITO["purple"], lw=1.0, linestyle="-.",
                     label=f"Seuil de regroupement ({RARE_LEVEL_MIN_EXPOSURE:.0f} AP)")
    ax_f.set_xscale("log")
    ax_f.set_xlabel("Exposition de la zone (années-police, échelle log)")
    ax_f.set_ylabel("Fréquence annualisée (%)")
    ax_f.set_title("A. Entonnoir de fréquence par zone postale à 2 chiffres\n[orange : |z| > 1,96]")
    ax_f.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    sns.despine(ax=ax_f)

    order = np.argsort(tab.exposure)[-15:]
    y_pos = np.arange(order.size)
    ax_s.errorbar(100 * tab.frequency[order], y_pos,
                  xerr=[100 * (tab.frequency[order] - tab.freq_ci_low[order]), 100 * (tab.freq_ci_high[order] - tab.frequency[order])],
                  fmt="o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["grey"], capsize=3)
    ax_s.axvline(100 * lam, color=OKABE_ITO["black"], lw=1.0)
    ax_s.set_yticks(y_pos)
    ax_s.set_yticklabels([f"Zone {tab.labels[i]} ({tab.exposure[i]:,.0f} AP)" for i in order])
    ax_s.set_xlabel("Fréquence annualisée (%) et IC exact à 95 %")
    ax_s.set_title("B. Les 15 zones les plus exposées")
    sns.despine(ax=ax_s)

    save_figure(fig, os.path.join(out_dir, "fig6_eda_geographie_postcode2.png"))


# ==============================================================================
# FIGURE 7 : PROPORTIONNALITÉ DE LA FRÉQUENCE À L'EXPOSITION
# ==============================================================================
def plot_fig7_exposure_proportionality(audit, out_dir: str) -> None:
    """Fréquence, part de la statistique de Pearson et sévérité par tranche d'exposition."""
    tab = audit.table
    x = np.arange(len(tab.labels))
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    plt.subplots_adjust(wspace=0.32)

    ax = axes[0]
    ax.errorbar(x, 100 * tab.frequency,
                yerr=[100 * (tab.frequency - tab.freq_ci_low), 100 * (tab.freq_ci_high - tab.frequency)],
                fmt="-o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["grey"], capsize=3)
    ax.axhline(100 * audit.lambda_hat, color=OKABE_ITO["orange"], linestyle="--",
               label=f"Fréquence homogène {100 * audit.lambda_hat:.2f} %")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax.set_xlabel("Tranche d'exposition e_i (années-police)")
    ax.set_ylabel("sum N / sum e (%, échelle log)")
    ax.set_title(
        f"A. Fréquence annualisée par tranche (IC exact 95 %)\n"
        f"[b(log(e)) = {audit.beta_log_exposure:.3f} ± {1.96 * audit.se_beta_log_exposure:.3f} ; offset : b = 1]"
    )
    ax.legend(fontsize=8)
    sns.despine(ax=ax)

    ax = axes[1]
    share_pol = tab.n_policies / tab.n_policies.sum()
    w = 0.38
    ax.bar(x - w / 2, 100 * audit.pearson_share, width=w, color=OKABE_ITO["orange"], label="Part de X2 (modèle homogène)")
    ax.bar(x + w / 2, 100 * share_pol, width=w, color=OKABE_ITO["sky"], label="Part des polices (attendu si phi = 1)")
    ax.set_xticks(x)
    ax.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("%")
    ax.set_title(f"B. Origine de phi_P = {audit.phi_pearson:.3f}")
    ax.legend(fontsize=8)
    sns.despine(ax=ax)

    ax = axes[2]
    ax.plot(x, tab.severity_mean, "-o", color=OKABE_ITO["purple"], label="Sévérité moyenne sum C / sum N")
    ax.plot(x, tab.severity_median, "-s", color=OKABE_ITO["green"], label="Sévérité médiane")
    ax.set_xticks(x)
    ax.set_xticklabels(tab.labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("€ (nominaux)")
    ax.set_title("C. Sévérité par tranche d'exposition")
    ax.legend(fontsize=8)
    sns.despine(ax=ax)
    save_figure(fig, os.path.join(out_dir, "fig7_eda_exposition_offset.png"))


# ==============================================================================
# FIGURE 8 : ANALYSES UNIVARIÉES DE FRÉQUENCE
# ==============================================================================
def compute_one_way_tables(train_ds: PolicyDataset) -> list[GroupedClaimsTable]:
    """Analyses univariées des variables tarifaires et des indicatrices de collecte."""
    tables: list[GroupedClaimsTable] = []
    for col, continuous in ONE_WAY_VARIABLES:
        if continuous:
            vals = np.asarray(train_ds.column_array(col), dtype=np.float64)
            tables.append(one_way_claims_table(train_ds, col, bin_edges=_quantile_edges(vals, N_QUANTILE_BINS)))
        else:
            tables.append(one_way_claims_table(train_ds, col))
    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    flags = extract_capping_and_missingness_indicators(
        train_ds, min_driver_age=min_age, max_driver_age=max_age, max_veh_age=VEHICLE_AGE_CAP,
    )
    for name, arr in flags.items():
        tables.append(one_way_claims_table(train_ds, name, values=np.asarray(arr, dtype=np.int64)))
    return tables


def plot_fig8_one_way(tables: list[GroupedClaimsTable], lambda_hat: float, out_dir: str) -> None:
    """Grille des fréquences univariées (IC exact 95 %) avec l'exposition en barres."""
    n = len(tables)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.6 * nrow), squeeze=False)
    plt.subplots_adjust(hspace=0.95, wspace=0.42, top=0.93)
    for idx, tab in enumerate(tables):
        ax = axes[idx // ncol, idx % ncol]
        x = np.arange(len(tab.labels))
        ax2 = ax.twinx()
        ax2.bar(x, tab.exposure, color=OKABE_ITO["sky"], alpha=0.35, width=0.7)
        ax2.set_yticks([])
        ax.errorbar(x, 100 * tab.frequency,
                    yerr=[100 * (tab.frequency - tab.freq_ci_low), 100 * (tab.freq_ci_high - tab.frequency)],
                    fmt="-o", color=OKABE_ITO["blue"], ecolor=OKABE_ITO["grey"], capsize=2, markersize=4, zorder=3)
        ax.axhline(100 * lambda_hat, color=OKABE_ITO["orange"], lw=1.0, linestyle="--")
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(tab.labels, rotation=55, ha="right", fontsize=6.8)
        ax.set_title(tab.variable, fontsize=9.5)
        ax.set_ylabel("Fréq. (%)", fontsize=8)
    for idx in range(n, nrow * ncol):
        axes[idx // ncol, idx % ncol].set_visible(False)
    save_figure(fig, os.path.join(out_dir, "fig8_eda_frequence_univariee.png"))


# ==============================================================================
# EXPORT DES TABLEAUX
# ==============================================================================
def export_tables(results: dict[str, object], one_way: list[GroupedClaimsTable], out_dir: str) -> None:
    """Exporte les tableaux de diagnostics en CSV (séparateur ';', décimale '.') pour le rapport."""
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(tab_dir, exist_ok=True)
    audit = results["exposure_audit"]
    df_exp = pd.DataFrame(audit.table.to_records())
    df_exp["pearson_share"] = audit.pearson_share
    df_exp.to_csv(os.path.join(tab_dir, "exposure_bands.csv"), sep=";", index=False, encoding="utf-8")
    pd.DataFrame([{
        "lambda_hat": audit.lambda_hat, "phi_pearson_homogeneous": audit.phi_pearson,
        "beta_log_exposure": audit.beta_log_exposure, "se_beta_log_exposure": audit.se_beta_log_exposure,
        "deviance_offset": audit.deviance_offset, "deviance_free": audit.deviance_free,
        "lr_statistic": audit.lr_statistic, "lr_p_value": audit.lr_p_value,
    }]).to_csv(os.path.join(tab_dir, "exposure_test.csv"), sep=";", index=False, encoding="utf-8")
    for key in ("year_x_flg_missing_ycf", "year_x_driv_y_add_flg"):
        pd.DataFrame(results[key].to_records()).to_csv(os.path.join(tab_dir, f"{key}.csv"), sep=";", index=False, encoding="utf-8")
    pd.DataFrame([r for t in one_way for r in t.to_records()]).to_csv(
        os.path.join(tab_dir, "one_way_frequency_severity.csv"), sep=";", index=False, encoding="utf-8"
    )
    pd.Series(dict(results["inflation_index"]), name="factor").rename_axis("admi_risk_year").to_csv(
        os.path.join(tab_dir, "severity_inflation_index.csv"), sep=";", encoding="utf-8"
    )
    print(f"[SAUVEGARDÉ] tableaux CSV dans {tab_dir}")


# ==============================================================================
# POINT D'ENTRÉE
# ==============================================================================
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Génère les 8 figures EDA, les diagnostics et les tableaux CSV.")
    parser.add_argument("--input", "-i", type=str, default="Data/Database.csv", help="Chemin du fichier CSV")
    parser.add_argument("--outdir", "-o", type=str, default="outputs/figures_eda", help="Dossier de sortie")
    parser.add_argument("--no-index", action="store_true",
                        help="Ne pas indexer les sévérités pour l'analyse des valeurs extrêmes")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_infovis_style()

    train_ds, game_ds, df_train, df_game = load_and_filter_train_data(args.input)
    print_yearly_summary(train_ds)
    results = print_complementary_eda_diagnostics(train_ds, game_ds, df_train, df_game)
    one_way = compute_one_way_tables(train_ds)

    plot_fig1_data_quality(df_train, args.outdir)
    plot_fig2_categorical_temporal(df_train, args.outdir)
    plot_fig3_actuarial_age_profile(df_train, args.outdir)
    plot_fig4_collinearity_and_pca(train_ds, df_train, args.outdir)
    plot_fig5_severity_and_extremes(train_ds, args.outdir, None if args.no_index else dict(results["inflation_index"]))
    plot_fig6_spatial_postcode2(train_ds, args.outdir)
    plot_fig7_exposure_proportionality(results["exposure_audit"], args.outdir)
    plot_fig8_one_way(one_way, results["exposure_audit"].lambda_hat, args.outdir)
    export_tables(results, one_way, args.outdir)

    print(f"\n[TERMINÉ] 8 figures et tableaux CSV générés dans './{args.outdir}/'")


if __name__ == "__main__":
    main()