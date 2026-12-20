"""Chargement via `PolicyDataset`, contrôles d'intégrité et audits statistiques de l'EDA."""

from __future__ import annotations

from collections.abc import Sequence
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

from actuarial_pricing import (
    DRIVER_AGE_CAPPING_BOUNDS,
    UNSEEN_CATEGORY_TOKEN,
    VEHICLE_AGE_CAP,
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
    PolicyDataset,
    extract_capping_and_missingness_indicators,
    extract_flg_driv_m_age,
    extract_flg_missing_ycf,
    extract_flg_veh_age,
)
from actuarial_pricing.analytics import (
    GroupedClaimsTable,
    audit_claim_to_value_ratio,
    audit_exposure_proportionality,
    claims_by_year_and_level,
    one_way_claims_table,
    severity_inflation_index,
)
from actuarial_pricing.analytics.correlation import (
    DEFAULT_PCA_FEATURES,
    audit_driver_age_by_year,
    compute_pca_diagnostics,
)
from actuarial_pricing.preprocessing import QuantileClipper

from _eda_style import (
    ACCOMPANIED_DRIVING_MIN_AGE,
    B_LICENCE_MAX_MASS_KG,
    B_LICENCE_MIN_AGE,
    CAR_MAX_PLAUSIBLE_WEIGHT_KG,
    INFLATION_CAP_QUANTILE,
    MICRO_CLAIM_EUR,
    N_QUANTILE_BINS,
    ONE_WAY_VARIABLES,
    RARE_LEVEL_MIN_EXPOSURE,
    REFERENCE_YEAR,
    SUPERCAR_POWER_TO_WEIGHT_KW_PER_KG,
    VEHICLE_QUANTILE_COLUMNS,
    _print_grouped_table,
    _quantile_edges,
)

_TRAIN_GAME_NUMERIC_COLS: tuple[str, ...] = (
    "admi_risk_exposure",
    "driv_m_age",
    "veh_age",
    "veh_power",
    "veh_value",
    "veh_weight",
    "cont_seniority",
)

def build_dataframe_from_dataset(dataset: PolicyDataset) -> pd.DataFrame:
    """Construit un DataFrame complet à partir d'un `PolicyDataset` validé.

    Args:
        dataset: Portefeuille de polices validé.

    Returns:
        DataFrame contenant toutes les colonnes du portefeuille ainsi que les
        indicatrices d'écrêtement et de valeurs manquantes.
    """
    if dataset.size() == 0:
        return pd.DataFrame()
    data: dict[str, np.ndarray] = {
        col: np.array(dataset.column_array(col), copy=True) for col in PolicyDataset.available_columns()
    }
    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    indicators = extract_capping_and_missingness_indicators(
        dataset, min_driver_age=min_age, max_driver_age=max_age, max_veh_age=VEHICLE_AGE_CAP,
    )
    for col_flg, arr_flg in indicators.items():
        data[col_flg] = np.array(arr_flg, dtype=int)
    return pd.DataFrame(data)

def _verify_csv_integrity(filepath: str, sep: str, train_ds: PolicyDataset, game_ds: PolicyDataset) -> None:
    """Vérifie que `PolicyDataset` préserve l'exposition et les cibles MD et BI du CSV."""
    checked = ("admi_risk_exposure", "claim_number_md", "claim_amount_md", "claim_number_bi", "claim_amount_bi")
    for col in checked:
        if not bool(np.all(np.isfinite(train_ds.column_array(col)))):
            sys.exit(f"[ERREUR] Valeurs manquantes ou non finies détectées dans '{col}' sur train.")
    for col in checked[1:]:
        if game_ds.size() > 0 and not bool(np.all(np.isnan(game_ds.column_array(col)))):
            sys.exit(f"[ERREUR] Cible '{col}' non manquante sur game dans PolicyDataset.")
    csv_cols = ("admi_risk_exposure", "claim_nb_tpl_md", "claim_amt_cut_tpl_md", "claim_nb_tpl_bi", "claim_amt_cut_tpl_bi")
    raw = pd.read_csv(filepath, sep=sep, usecols=["purpose", *csv_cols], encoding="utf-8", low_memory=False)
    purpose = raw["purpose"].astype(str).str.strip().str.lower()
    raw_tr, raw_ga = raw.loc[purpose == "train"], raw.loc[purpose == "game"]
    for col in csv_cols[1:]:
        if int(raw_ga[col].notna().sum()) > 0:
            sys.exit(f"[ERREUR] Cible '{col}' non manquante sur game dans le CSV brut.")
    gaps = {
        col: abs(float(train_ds.column_array(col).sum()) - float(pd.to_numeric(raw_tr[col], errors="coerce").sum()))
        for col in csv_cols  # les noms bruts sont des alias des colonnes de PolicyDataset
    }
    if max(gaps.values()) > 1e-6:
        sys.exit(f"[ERREUR] Écart CSV vs PolicyDataset : {gaps}")
    print(
        "[INFO] Contrôle d'intégrité CSV vs PolicyDataset réussi : exposition et cibles MD/BI identiques sur train "
        f"(écart max = {max(gaps.values()):.2e}), cibles game 100 % manquantes."
    )

def load_and_filter_train_data(
    filepath: str = "Data/sample_auto_ulb.csv",
) -> tuple[PolicyDataset, PolicyDataset, pd.DataFrame]:
    """Charge le portefeuille, sépare les jeux train et game et vérifie leur intégrité.

    Args:
        filepath: Chemin du fichier CSV source (relatif au dossier courant ou à la
            racine du projet).

    Returns:
        Triplet `(train_ds, game_ds, df_train)` contenant les jeux train et game
        validés ainsi que le DataFrame d'entraînement enrichi d'indicatrices.
    """
    if not os.path.exists(filepath):
        candidate = _PROJECT_ROOT / filepath
        if not os.path.isabs(filepath) and candidate.exists():
            filepath = str(candidate)
        else:
            sys.exit(f"[ERREUR] Fichier '{filepath}' introuvable depuis '{os.getcwd()}'.")
    print(f"[INFO] Lecture et validation du portefeuille via PolicyDataset.from_csv_file('{filepath}')...")
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        sep = ";" if ";" in f.readline() else ","
    dataset = PolicyDataset.from_csv_file(filepath, delimiter=sep)
    assert dataset._rep_ok()
    print(f"[INFO] Portefeuille total chargé : {dataset.size():,} polices validées (PolicyDataset).")
    train_ds, game_ds = dataset.split_by_purpose()
    assert train_ds._rep_ok() and game_ds._rep_ok()
    _verify_csv_integrity(filepath, sep, train_ds, game_ds)
    n_tot = max(dataset.size(), 1)
    print(
        f"[INFO] Séparation officielle split_by_purpose() : "
        f"{train_ds.size():,} contrats 'train' ({train_ds.size() / n_tot * 100:.2f} %) et "
        f"{game_ds.size():,} contrats 'game' ({game_ds.size() / n_tot * 100:.2f} %)."
    )
    exp_train = train_ds.column_array("admi_risk_exposure")
    claims_train = train_ds.column_array("claim_number")
    print(
        f"[INFO] Exposition 'admi_risk_exposure' (train) : somme = {float(exp_train.sum()):,.1f} AP | "
        f"moyenne = {float(exp_train.mean()):.4f} | fréquence TPL_MD = {float(claims_train.sum() / exp_train.sum() * 100):.2f} %."
    )
    print(f"[INFO] Cible unique sur 'train' : {train_ds.filter_positive_claims().size():,} polices sinistrées.")
    return train_ds, game_ds, build_dataframe_from_dataset(train_ds)

def print_yearly_summary(train_ds: PolicyDataset) -> None:
    """Affiche le tableau récapitulatif annuel des sinistres MD, BI et totaux.

    Args:
        train_ds: Jeu d'entraînement validé.
    """
    sep_line = "=" * 134
    sub_line = "-" * 134
    print("\n" + sep_line)
    print("TABLEAU RÉCAPITULATIF PAR ANNÉE D'EXERCICE — MATÉRIEL (MD), CORPOREL (BI) & TOTAL (MD + BI) [TRAIN]")
    print(sep_line)
    print(
        f"{'Année':<6} | {'Polices':>8} | {'Expo (AP)':>10} | "
        f"{'Sin.MD':>6} | {'Fréq.MD':>7} | {'Sév.MD (€)':>10} | {'PP MD (€)':>9} | "
        f"{'Sin.BI':>6} | {'Fréq.BI':>7} | {'Sév.BI (€)':>10} | {'PP BI (€)':>9} | "
        f"{'PP Tot. (€)':>11}"
    )
    print(sub_line)
    n_tot = train_ds.size()
    years = train_ds.column_array("admi_risk_year")
    exposures = train_ds.column_array("admi_risk_exposure")
    claims_md = train_ds.column_array("claim_number_md")
    amounts_md = train_ds.column_array("claim_amount_md")
    claims_bi = train_ds.column_array("claim_number_bi")
    amounts_bi = train_ds.column_array("claim_amount_bi")
    for yr in sorted(int(y) for y in np.unique(years)):
        m = years == yr
        pol = int(np.sum(m))
        exp_s = float(exposures[m].sum())
        nb_md, amt_md = float(claims_md[m].sum()), float(amounts_md[m].sum())
        nb_bi, amt_bi = float(claims_bi[m].sum()), float(amounts_bi[m].sum())
        f_md = nb_md / exp_s * 100.0 if exp_s > 0 else np.nan
        s_md = amt_md / nb_md if nb_md > 0 else np.nan
        pp_md = amt_md / exp_s if exp_s > 0 else np.nan
        f_bi = nb_bi / exp_s * 100.0 if exp_s > 0 else np.nan
        s_bi = amt_bi / nb_bi if nb_bi > 0 else np.nan
        pp_bi = amt_bi / exp_s if exp_s > 0 else np.nan
        pp_tot = (amt_md + amt_bi) / exp_s if exp_s > 0 else np.nan
        print(
            f"{yr:<6} | {pol:>8,} | {exp_s:>10,.1f} | "
            f"{int(nb_md):>6,} | {f_md:>6.2f}% | {s_md:>10,.2f} | {pp_md:>9,.2f} | "
            f"{int(nb_bi):>6,} | {f_bi:>6.2f}% | {s_bi:>10,.2f} | {pp_bi:>9,.2f} | "
            f"{pp_tot:>11,.2f}"
        )
    exp_a = float(exposures.sum())
    nb_md_a, amt_md_a = float(claims_md.sum()), float(amounts_md.sum())
    nb_bi_a, amt_bi_a = float(claims_bi.sum()), float(amounts_bi.sum())
    pp_md_a = amt_md_a / exp_a
    pp_bi_a = amt_bi_a / exp_a
    pp_tot_a = (amt_md_a + amt_bi_a) / exp_a
    print(sub_line)
    print(
        f"{'TOTAL':<6} | {n_tot:>8,} | {exp_a:>10,.1f} | "
        f"{int(nb_md_a):>6,} | {nb_md_a / exp_a * 100.0:>6.2f}% | {amt_md_a / nb_md_a:>10,.2f} | {pp_md_a:>9,.2f} | "
        f"{int(nb_bi_a):>6,} | {nb_bi_a / exp_a * 100.0:>6.2f}% | {amt_bi_a / nb_bi_a:>10,.2f} | {pp_bi_a:>9,.2f} | "
        f"{pp_tot_a:>11,.2f}"
    )
    print(
        f"   Part de la prime pure totale ({pp_tot_a:,.2f} €) : "
        f"MD = {pp_md_a / pp_tot_a * 100.0:.1f} % ({pp_md_a:,.2f} €) | "
        f"BI = {pp_bi_a / pp_tot_a * 100.0:.1f} % ({pp_bi_a:,.2f} €)"
    )
    print(sep_line)

def audit_train_vs_game(train_ds: PolicyDataset, game_ds: PolicyDataset) -> dict[str, object]:
    """Audite la dérive de distribution des covariables entre train et game.

    Args:
        train_ds: Jeu d'entraînement validé.
        game_ds: Jeu d'évaluation validé.

    Returns:
        Dictionnaire contenant le tableau de synthèse sous la clé
        `train_vs_game_audit`.
    """
    print(f"\n1. COMPARAISON STRUCTURELLE TRAIN (n = {train_ds.size():,}) VS GAME (n = {game_ds.size():,})")
    print("-" * 95)

    has_game = game_ds.size() > 0
    rows: list[dict[str, float | str]] = []

    # Détection d'un éventuel décalage temporel entre train et game.
    yr_tr = train_ds.column_array("admi_risk_year").astype(np.int64)
    yr_ga = game_ds.column_array("admi_risk_year").astype(np.int64) if has_game else np.array([], dtype=np.int64)
    all_years = sorted(set(yr_tr.tolist()) | set(yr_ga.tolist()))
    print("   Répartition annuelle des polices (train vs game) :")
    for yr in all_years:
        pct_tr = float(np.mean(yr_tr == yr) * 100.0)
        pct_ga = float(np.mean(yr_ga == yr) * 100.0) if has_game else float("nan")
        print(f"     - Exercice {yr} : train = {pct_tr:>6.2f}% | game = {pct_ga:>6.2f}% (écart = {pct_ga - pct_tr:+6.2f} pp)")
        rows.append({"section": "year_share_pct", "metric": str(yr), "train": pct_tr, "game": pct_ga, "diff_game_minus_train": pct_ga - pct_tr})

    print("   Distribution des variables numériques clés (moyenne | P10 / P50 / P90) :")
    for col in _TRAIN_GAME_NUMERIC_COLS:
        v_tr = np.asarray(train_ds.column_array(col), dtype=np.float64)
        v_tr = v_tr[np.isfinite(v_tr)]
        if v_tr.size > 0:
            m_tr = float(np.mean(v_tr))
            q10_tr, q50_tr, q90_tr = (float(x) for x in np.quantile(v_tr, [0.10, 0.50, 0.90]))
        else:
            m_tr, q10_tr, q50_tr, q90_tr = float("nan"), float("nan"), float("nan"), float("nan")

        if has_game:
            v_ga = np.asarray(game_ds.column_array(col), dtype=np.float64)
            v_ga = v_ga[np.isfinite(v_ga)]
            if v_ga.size > 0:
                m_ga = float(np.mean(v_ga))
                q10_ga, q50_ga, q90_ga = (float(x) for x in np.quantile(v_ga, [0.10, 0.50, 0.90]))
            else:
                m_ga, q10_ga, q50_ga, q90_ga = float("nan"), float("nan"), float("nan"), float("nan")
        else:
            m_ga, q10_ga, q50_ga, q90_ga = float("nan"), float("nan"), float("nan"), float("nan")

        print(
            f"     - {col:<20} : train moy={m_tr:>9.2f} [{q10_tr:.1f} / {q50_tr:.1f} / {q90_tr:.1f}] | "
            f"game moy={m_ga:>9.2f} [{q10_ga:.1f} / {q50_ga:.1f} / {q90_ga:.1f}]"
        )
        for stat_name, val_tr, val_ga in (
            ("mean", m_tr, m_ga),
            ("p10", q10_tr, q10_ga),
            ("p50", q50_tr, q50_ga),
            ("p90", q90_tr, q90_ga),
        ):
            rows.append({
                "section": "numeric",
                "metric": f"{col}_{stat_name}",
                "train": val_tr,
                "game": val_ga,
                "diff_game_minus_train": val_ga - val_tr,
            })

    for col in ("veh_years_claim_free", "driv_y_age", "driv_y_add_flg"):
        na_tr = float(np.isnan(train_ds.column_array(col)).mean() * 100.0)
        na_ga = float(np.isnan(game_ds.column_array(col)).mean() * 100.0) if has_game else float("nan")
        print(f"   - Valeurs manquantes {col:<22} : train = {na_tr:>6.2f}% | game = {na_ga:>6.2f}%")
        rows.append({"section": "missing_pct", "metric": col, "train": na_tr, "game": na_ga, "diff_game_minus_train": na_ga - na_tr})

    ycf_tr = np.asarray(train_ds.column_array("veh_years_claim_free"), dtype=np.float64)
    vage_tr = np.asarray(train_ds.column_array("veh_age"), dtype=np.float64)
    obs_tr = np.isfinite(ycf_tr)
    eq_tr = int(np.sum(obs_tr & (ycf_tr == vage_tr)))
    n_obs_tr = int(np.sum(obs_tr))
    if has_game:
        ycf_ga = np.asarray(game_ds.column_array("veh_years_claim_free"), dtype=np.float64)
        vage_ga = np.asarray(game_ds.column_array("veh_age"), dtype=np.float64)
        obs_ga = np.isfinite(ycf_ga)
        eq_ga = int(np.sum(obs_ga & (ycf_ga == vage_ga)))
        n_obs_ga = int(np.sum(obs_ga))
    else:
        eq_ga, n_obs_ga = 0, 0
    pct_eq_tr = eq_tr / max(n_obs_tr, 1) * 100.0
    pct_eq_ga = eq_ga / max(n_obs_ga, 1) * 100.0 if n_obs_ga > 0 else float("nan")
    print(
        f"   - Identité veh_years_claim_free == veh_age (hors NA) : "
        f"train = {eq_tr:,}/{n_obs_tr:,} ({pct_eq_tr:.2f}%) | "
        f"game = {eq_ga:,}/{n_obs_ga:,} ({pct_eq_ga:.2f}%) | "
        f"total = {eq_tr + eq_ga:,}/{n_obs_tr + n_obs_ga:,}"
    )
    rows.append({
        "section": "identity_check",
        "metric": "ycf_equals_veh_age_pct",
        "train": pct_eq_tr,
        "game": pct_eq_ga,
        "diff_game_minus_train": pct_eq_ga - pct_eq_tr if has_game else float("nan"),
    })

    capper = DriverAgeCapper(*DRIVER_AGE_CAPPING_BOUNDS).fit(train_ds)
    train_capped = capper.transform_dataset(train_ds)
    imputer = MissingValueImputer().fit(train_capped)
    train_imputed = imputer.transform_dataset(train_capped)
    print(
        f"   - Traitement NA (train) : veh_years_claim_free NON imputée (médiane observée = {imputer.median_claim_free_years:.1f} ans, "
        f"NA conservé via flg_missing_ycf = {int(extract_flg_missing_ycf(train_imputed).sum()):,}) | "
        f"driv_y_age (si flg = 1) imputée à la médiane = {imputer.median_young_driver_age:.1f} ans | "
        f"flg_driv_m_age = {int(extract_flg_driv_m_age(train_imputed).sum()):,} | "
        f"flg_veh_age = {int(extract_flg_veh_age(train_imputed, max_veh_age=VEHICLE_AGE_CAP).sum()):,}"
    )
    return {"train_vs_game_audit": pd.DataFrame(rows)}

def audit_categories_and_time(train_ds: PolicyDataset, game_ds: PolicyDataset) -> None:
    """Audite les modalités rares ou inédites et le croisement `veh_type` × `veh_seats`.

    Args:
        train_ds: Jeu d'entraînement validé.
        game_ds: Jeu d'évaluation validé.
    """
    print("\n   Audit des modalités catégorielles (train vs game) :")
    harmonizer_all = CategoryHarmonizer(min_exposure=0.0, min_count=1).fit(train_ds)
    harmonizer_rare = CategoryHarmonizer(min_exposure=RARE_LEVEL_MIN_EXPOSURE, min_count=1).fit(train_ds)
    has_game = game_ds.size() > 0
    game_harm = harmonizer_rare.transform_dataset(game_ds) if has_game else PolicyDataset()
    claims_tr = train_ds.column_array("claim_number")

    for col in ("veh_make", "veh_fuel", "veh_type", "veh_use"):
        all_mods = harmonizer_all.known_categories[col]
        kept = harmonizer_rare.known_categories[col]
        vals_tr = np.asarray(train_ds.column_array(col)).astype(str)
        min_clm = min(int(claims_tr[vals_tr == m].sum()) for m in all_mods)
        ga_unseen = set(str(x) for x in game_ds.column_array(col)) - set(all_mods) if has_game else set()
        n_grp = int(np.sum(game_harm.column_array(col) == UNSEEN_CATEGORY_TOKEN)) if has_game else 0
        print(
            f"   - {col:<12} : {len(all_mods):>2d} mod. train | {len(all_mods - kept):>2d} rares (<{RARE_LEVEL_MIN_EXPOSURE:.0f} AP) | "
            f"min sin={min_clm:>3d} | inédites game={len(ga_unseen)} | polices game regroupées={n_grp:,}"
        )

    print("\n   Répartition détaillée de veh_seats :")
    _print_grouped_table(one_way_claims_table(train_ds, "veh_seats"))

    df_seats = pd.DataFrame({
        "veh_type": np.asarray(train_ds.column_array("veh_type"), dtype=object),
        "veh_seats": np.asarray(train_ds.column_array("veh_seats"), dtype=np.int64),
        "veh_use": np.asarray(train_ds.column_array("veh_use"), dtype=object),
        "veh_make": np.asarray(train_ds.column_array("veh_make"), dtype=object),
        "veh_weight": np.asarray(train_ds.column_array("veh_weight"), dtype=np.float64),
        "veh_power": np.asarray(train_ds.column_array("veh_power"), dtype=np.float64),
        "veh_value": np.asarray(train_ds.column_array("veh_value"), dtype=np.float64),
        "exposure": np.asarray(train_ds.column_array("admi_risk_exposure"), dtype=np.float64),
        "claims_md": np.asarray(train_ds.column_array("claim_number_md"), dtype=np.float64),
    })
    ct_counts = pd.crosstab(df_seats["veh_type"], df_seats["veh_seats"], margins=True, margins_name="Total")
    print("\n   Croisement veh_type x veh_seats (nombre de polices, train) :")
    for line in ct_counts.to_string().splitlines():
        print(f"   {line}")

    non_45 = df_seats[~df_seats["veh_seats"].isin([4, 5])]
    pct_non_45 = len(non_45) / max(len(df_seats), 1) * 100.0
    print(f"\n   Inspection des polices avec veh_seats != 4 et != 5 (n = {len(non_45):,} ; {pct_non_45:.2f} % du train) :")
    print(
        f"   {'veh_type':<8} | {'places':>6} | {'Polices':>8} | {'Part (%)':>8} | {'Expo (AP)':>9} | "
        f"{'Sin.MD':>6} | {'Fréq.(%)':>8} | {'Poids moy':>9} | {'Puiss.moy':>9} | {'Usage dominant'}"
    )
    for (vtype, seats), grp in non_45.groupby(["veh_type", "veh_seats"], sort=True):
        n_g = len(grp)
        exp_g = float(grp["exposure"].sum())
        clm_g = int(grp["claims_md"].sum())
        freq_g = clm_g / exp_g * 100.0 if exp_g > 0 else float("nan")
        top_use = grp["veh_use"].value_counts()
        use_str = f"{top_use.index[0]} ({top_use.iloc[0] / n_g * 100.0:.0f}%)"
        print(
            f"   {str(vtype):<8} | {int(seats):>6d} | {n_g:>8,} | {n_g / len(df_seats) * 100.0:>7.2f}% | "
            f"{exp_g:>9,.1f} | {clm_g:>6d} | {freq_g:>8.2f} | {grp['veh_weight'].mean():>8,.0f}kg | "
            f"{grp['veh_power'].mean():>7,.0f}kW | {use_str}"
        )
    car_1 = non_45[(non_45["veh_type"] == "car") & (non_45["veh_seats"] == 1)]
    if not car_1.empty:
        makes_d = {str(k): int(v) for k, v in car_1["veh_make"].value_counts().items()}
        uses_d = {str(k): int(v) for k, v in car_1["veh_use"].value_counts().items()}
        print(
            f"   -> Zoom 'car' à 1 place (n = {len(car_1)}) : "
            f"marques = {makes_d} | "
            f"usages = {uses_d} | "
            f"poids médian = {car_1['veh_weight'].median():,.0f} kg | "
            f"puissance médiane = {car_1['veh_power'].median():,.0f} kW"
        )

def audit_exposure(train_ds: PolicyDataset) -> dict[str, object]:
    """Calcule la synthèse empirique du portefeuille et teste l'offset d'exposition.

    Args:
        train_ds: Jeu d'entraînement validé.

    Returns:
        Dictionnaire contenant le nombre maximal de sinistres (`max_claim_number`)
        et le résultat de l'audit de proportionnalité (`exposure_audit`).
    """
    counts = train_ds.column_array("claim_number").astype(np.int64)
    amounts = train_ds.column_array("claim_amount").astype(np.float64)
    exposures = train_ds.column_array("admi_risk_exposure").astype(np.float64)
    max_n = int(counts.max())
    total_claims = float(counts.sum())
    total_exp = float(exposures.sum())
    total_amt = float(amounts.sum())
    lambda_bar = total_claims / total_exp
    sev_bar = total_amt / total_claims if total_claims > 0.0 else float("nan")

    print(f"\n2. SYNTHÈSE EMPIRIQUE & TEST D'OFFSET D'EXPOSITION (max N_i = {max_n})")
    print("-" * 95)
    print(
        f"   - Fréquence portefeuille = {lambda_bar * 100:.2f} % | "
        f"Sévérité moyenne = {sev_bar:,.2f} € | Prime pure = {total_amt / total_exp:,.2f} €"
    )
    audit = audit_exposure_proportionality(train_ds)
    _print_grouped_table(audit.table, extra={"Part X2": audit.pearson_share})
    print(
        f"   - phi_P (homogène) = {audit.phi_pearson:.4f} | "
        f"beta_log_e = {audit.beta_log_exposure:.4f} (SE {audit.se_beta_log_exposure:.4f}), "
        f"LR = {audit.lr_statistic:.1f} (p = {audit.lr_p_value:.2e})"
    )
    return {"max_claim_number": max_n, "exposure_audit": audit}

def audit_missingness_by_year(train_ds: PolicyDataset) -> dict[str, object]:
    """Croise l'exercice avec les indicatrices de valeurs manquantes et d'ajout de conducteur.

    Args:
        train_ds: Jeu d'entraînement validé.

    Returns:
        Dictionnaire contenant les tableaux croisés `year_x_flg_missing_ycf` et
        `year_x_driv_y_add_flg`.
    """
    flg_ycf = np.asarray(extract_flg_missing_ycf(train_ds), dtype=np.int64)
    tab_ycf = claims_by_year_and_level(train_ds, "flg_missing_ycf", values=flg_ycf)
    tab_drv = claims_by_year_and_level(train_ds, "driv_y_add_flg")
    print("\n3. CROISEMENTS EXERCICE x INDICATRICES DE COLLECTE")
    print("-" * 95)
    _print_grouped_table(tab_ycf)
    _print_grouped_table(tab_drv)
    return {"year_x_flg_missing_ycf": tab_ycf, "year_x_driv_y_add_flg": tab_drv}

def audit_severity_index_and_scope(train_ds: PolicyDataset) -> dict[str, object]:
    """Calcule l'indice d'inflation attritionnelle des sévérités et vérifie le périmètre RC.

    Args:
        train_ds: Jeu d'entraînement validé.

    Returns:
        Dictionnaire contenant l'indice d'inflation plafonné sous la clé
        `inflation_index`.
    """
    robust_index = severity_inflation_index(
        train_ds, base_year=REFERENCE_YEAR, cap_quantile=INFLATION_CAP_QUANTILE
    )
    raw_index = severity_inflation_index(train_ds, base_year=REFERENCE_YEAR, cap_quantile=None)
    print(f"\n4. INDEXATION DES SÉVÉRITÉS AU NIVEAU {REFERENCE_YEAR} & CONTRÔLE PÉRIMÈTRE RC")
    print("-" * 95)
    print(
        f"   - Indice attritionnel (plafonné au P{int(INFLATION_CAP_QUANTILE * 100)}) : "
        + ", ".join(f"{y}: x{f:.4f}" for y, f in sorted(robust_index.items()))
    )
    print(
        "   - Indice brut (pour comparaison)       : "
        + ", ".join(f"{y}: x{f:.4f}" for y, f in sorted(raw_index.items()))
    )

    ratio = audit_claim_to_value_ratio(train_ds, ratio_threshold=1.0)
    print(
        f"   - Contrôle périmètre RC tiers : {ratio['n_exceeding']:,}/{ratio['n_claiming_policies']:,} sinistrés "
        f"({ratio['pct_exceeding']:.2f} %) ont S_MD > veh_value (médiane du ratio = {ratio['median_ratio']:.4f}, "
        f"max = {ratio['max_ratio']:.2f}) : la RC indemnise les tiers, pas le véhicule assuré."
    )
    return {"inflation_index": robust_index}

def _censoring_row(label: str, costs: np.ndarray) -> dict[str, float | int | str]:
    """Résume la queue haute d'un vecteur de coûts : maximum, effectif au maximum et mode."""
    top = float(costs.max())
    values, counts = np.unique(np.round(costs, 2), return_counts=True)
    mode = int(np.argmax(counts))
    return {
        "garantie": label,
        "n_sinistres": int(costs.size),
        "maximum": top,
        "n_au_maximum": int(np.sum(np.abs(costs - top) <= 1e-6)),
        "part_charge_au_maximum": float(costs[np.abs(costs - top) <= 1e-6].sum() / costs.sum()),
        "n_top_0_1_pct": int(np.sum(costs >= np.quantile(costs, 0.999))),
        "valeur_la_plus_frequente": float(values[mode]),
        "n_valeur_la_plus_frequente": int(counts[mode]),
    }

def _audit_amount_censoring(train_ds: PolicyDataset) -> pd.DataFrame:
    """Détecte une accumulation de coûts au maximum observé, signe d'un écrêtement MD ou BI."""
    rows: list[dict[str, float | int | str]] = []
    for label, peril in (("dommages matériels", "md"), ("dommages corporels", "bi")):
        n = train_ds.column_array(f"claim_number_{peril}")
        c = train_ds.column_array(f"claim_amount_{peril}")
        hit = np.isfinite(n) & np.isfinite(c) & (n >= 1)
        if bool(np.any(hit)):
            rows.append(_censoring_row(label, c[hit] / n[hit]))
    return pd.DataFrame(rows)

def audit_vehicle_quantiles(train_ds: PolicyDataset) -> dict[str, object]:
    """Calcule les quantiles extrêmes [0,5 % ; 99,5 %] des variables véhicule.

    Args:
        train_ds: Jeu d'entraînement validé.

    Returns:
        Dictionnaire contenant le tableau récapitulatif (`vehicle_outliers`) et
        les bornes correspondantes (`vehicle_bounds`) utilisées pour l'écrêtement.
    """
    print("\n5. VALEURS ABERRANTES : QUANTILES EXTRÊMES ET RÈGLES DE COHÉRENCE")
    print("-" * 95)
    rows: list[dict[str, float | int | str]] = []
    bounds: dict[str, tuple[int | float, int | float]] = {}
    for col in VEHICLE_QUANTILE_COLUMNS:
        arr = np.asarray(train_ds.column_array(col), dtype=np.float64)
        q005, q995 = (float(x) for x in np.quantile(arr[np.isfinite(arr)], [0.005, 0.995]))
        bounds[col] = (int(q005) if q005.is_integer() else q005, int(q995) if q995.is_integer() else q995)
        n_low, n_high = int(np.sum(arr < q005)), int(np.sum(arr > q995))
        rows.append({
            "variable": col, "q005_train": q005, "q995_train": q995,
            "n_below_q005_train": n_low, "n_above_q995_train": n_high,
        })
        print(f"   - {col:<12} : Q0,5 % = {q005:>9,.1f} | Q99,5 % = {q995:>9,.1f} | sous/au-dessus : {n_low}/{n_high}")
    return {"vehicle_outliers": pd.DataFrame(rows), "vehicle_bounds": bounds}

def _consistency_rules(ds: PolicyDataset) -> list[tuple[str, str, str, np.ndarray]]:
    """Évalue les règles de cohérence entre variables d'une police et renvoie leurs masques."""
    col = lambda name: np.asarray(ds.column_array(name), dtype=np.float64)  # noqa: E731
    power, weight, seats = col("veh_power"), col("veh_weight"), col("veh_seats")
    m_age, y_age = col("driv_m_age"), col("driv_y_age")
    seniority, ycf = col("cont_seniority"), col("veh_years_claim_free")
    is_car = np.asarray(ds.column_array("veh_type")) == "car"
    licence_years = m_age - B_LICENCE_MIN_AGE
    with np.errstate(divide="ignore", invalid="ignore"):
        power_to_weight = np.where(weight > 0.0, power / weight, np.nan)
    rules = [
        ("R01", "incohérent", "Puissance nulle (veh_power = 0)", power == 0.0),
        ("R02", "incohérent", "Poids nul (veh_weight = 0)", weight == 0.0),
        ("R03", "incohérent", f"Voiture de plus de {CAR_MAX_PLAUSIBLE_WEIGHT_KG:,.0f} kg",
         is_car & (weight > CAR_MAX_PLAUSIBLE_WEIGHT_KG)),
        ("R04", "à vérifier", f"Voiture entre {B_LICENCE_MAX_MASS_KG:,.0f} et {CAR_MAX_PLAUSIBLE_WEIGHT_KG:,.0f} kg",
         is_car & (weight > B_LICENCE_MAX_MASS_KG) & (weight <= CAR_MAX_PLAUSIBLE_WEIGHT_KG)),
        ("R05", "à vérifier", f"Rapport puissance/poids > {SUPERCAR_POWER_TO_WEIGHT_KW_PER_KG} kW/kg",
         power_to_weight > SUPERCAR_POWER_TO_WEIGHT_KW_PER_KG),
        ("R06", "à vérifier", "Voiture à une seule place", is_car & (seats == 1.0)),
        ("R07", "incohérent", f"Conducteur principal de moins de {B_LICENCE_MIN_AGE} ans", m_age < B_LICENCE_MIN_AGE),
        ("R07b", "à vérifier", f"Conducteur principal de plus de {DRIVER_AGE_CAPPING_BOUNDS[1]} ans", m_age > float(DRIVER_AGE_CAPPING_BOUNDS[1])),
        ("R08", "à vérifier", f"Conducteur additionnel de moins de {ACCOMPANIED_DRIVING_MIN_AGE} ans",
         y_age < ACCOMPANIED_DRIVING_MIN_AGE),
        ("R09", "à vérifier", f"Ancienneté du contrat > âge du conducteur principal - {B_LICENCE_MIN_AGE}",
         seniority > licence_years),
        ("R10", "à vérifier", f"Années sans sinistre > âge du conducteur principal - {B_LICENCE_MIN_AGE}",
         ycf > licence_years),
    ]
    if not bool(np.all(np.isnan(col("claim_number_md")))):
        for code, peril, label in (("R11", "md", "matériel"), ("R12", "bi", "corporel")):
            n, c = col(f"claim_number_{peril}"), col(f"claim_amount_{peril}")
            with np.errstate(divide="ignore", invalid="ignore"):
                unit = np.where(n >= 1.0, c / n, np.nan)
            rules.append((code, "à vérifier", f"Sinistre {label} de moins de {MICRO_CLAIM_EUR:.0f} € par sinistre",
                          unit < MICRO_CLAIM_EUR))
    return rules

def audit_record_consistency(train_ds: PolicyDataset, game_ds: PolicyDataset) -> dict[str, object]:
    """Audite les incohérences logiques entre variables d'une même police sur train et game.

    Args:
        train_ds: Jeu d'entraînement validé.
        game_ds: Jeu d'évaluation validé.

    Returns:
        Dictionnaire contenant le tableau de synthèse par règle (statut
        « incohérent » ou « à vérifier ») sous la clé `record_consistency`.
    """
    train_rules = _consistency_rules(train_ds)
    game_counts = {code: int(mask.sum()) for code, _, _, mask in _consistency_rules(game_ds)} if game_ds.size() else {}
    rows = []
    print(f"   {'Règle':<5} | {'Statut':<10} | {'Train':>6} | {'Game':>5} | Description")
    for code, status, label, mask in train_rules:
        n_tr, n_ga = int(mask.sum()), game_counts.get(code, 0)
        rows.append({"regle": code, "statut": status, "description": label, "n_train": n_tr, "n_game": n_ga})
        print(f"   {code:<5} | {status:<10} | {n_tr:>6,} | {n_ga:>5,} | {label}")

    for name, ds in (("train", train_ds), ("game", game_ds)):
        if ds.size() == 0:
            continue
        zero = np.flatnonzero(np.asarray(ds.column_array("veh_power")) == 0.0)
        for i in zero.tolist():
            r = ds[i].vehicle
            print(
                f"   - Puissance nulle ({name}) : {r.veh_type}, {r.veh_seats} places, {r.veh_fuel}, {r.veh_make}, "
                f"{r.veh_age} an(s), {r.veh_weight:,.0f} kg, {r.veh_value:,.0f} €"
            )
    return {"record_consistency": pd.DataFrame(rows)}

_GEO_AUX_COLUMNS: tuple[str, ...] = (
    "geo_region_fr", "geo_province_fr", "geo_munty_fr", "geo_postcode_lng", "geo_postcode_lat",
)

def load_aligned_geo_columns(filepath: str, dataset: PolicyDataset) -> pd.DataFrame | None:
    """Lit les colonnes géographiques auxiliaires du CSV alignées sur `dataset`.

    Args:
        filepath: Chemin du fichier CSV source.
        dataset: Jeu de polices définissant l'ordre et le périmètre d'alignement.

    Returns:
        DataFrame des colonnes géographiques alignées sur les identifiants de
        `dataset`, ou `None` si ces colonnes sont absentes du CSV.
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().lstrip("\ufeff")
    sep = ";" if ";" in header_line else ","
    header_cols = {col.strip().strip('"') for col in header_line.strip().split(sep)}
    if not set(_GEO_AUX_COLUMNS).issubset(header_cols):
        return None
    raw = pd.read_csv(filepath, sep=sep, usecols=["id", *_GEO_AUX_COLUMNS], encoding="utf-8", low_memory=False)
    raw["id"] = pd.to_numeric(raw["id"], errors="coerce").astype(np.int64)
    aligned = raw.set_index("id").loc[dataset.column_array("id").astype(np.int64)].reset_index()
    aligned["geo_postcode_2digits"] = np.asarray(dataset.column_array("geo_postcode_2digits"))
    aligned["geo_coords"] = (
        aligned["geo_postcode_lng"].round(6).astype(str) + " / " + aligned["geo_postcode_lat"].round(6).astype(str)
    )
    return aligned

def audit_geographic_cardinalities(geo: pd.DataFrame | None, train_ds: PolicyDataset) -> dict[str, object]:
    """Audite les cardinalités et l'emboîtement hiérarchique des variables géographiques.

    Args:
        geo: Colonnes géographiques auxiliaires alignées sur `train_ds`, ou `None`.
        train_ds: Jeu d'entraînement validé.

    Returns:
        Dictionnaire contenant le tableau d'emboîtement (`geo_hierarchy`), ou un
        dictionnaire vide si `geo` vaut `None`.
    """
    print("\n6. STRUCTURE DES VARIABLES GÉOGRAPHIQUES (TRAIN)")
    print("-" * 95)
    n_pc2 = int(np.unique(train_ds.column_array("geo_postcode_2digits")).size)
    if geo is None:
        print(f"   - Zones postales (2 chiffres) : {n_pc2} modalités (colonnes géographiques auxiliaires absentes du CSV).")
        return {}

    labels = {
        "geo_region_fr": "régions",
        "geo_province_fr": "provinces",
        "geo_munty_fr": "communes (geo_munty_fr)",
        "geo_postcode_2digits": "zones postales à 2 chiffres",
        "geo_coords": "couples (lng, lat) distincts",
    }
    card = {col: int(geo[col].nunique(dropna=True)) for col in labels}
    print("   - Cardinalités : " + " | ".join(f"{labels[c]} = {n}" for c, n in card.items()))

    pairs = (
        ("geo_postcode_2digits", "geo_province_fr"),
        ("geo_province_fr", "geo_region_fr"),
        ("geo_munty_fr", "geo_province_fr"),
        ("geo_munty_fr", "geo_postcode_2digits"),
        ("geo_postcode_2digits", "geo_munty_fr"),
        ("geo_postcode_2digits", "geo_coords"),
        ("geo_coords", "geo_postcode_2digits"),
    )
    rows: list[dict[str, object]] = []
    for fine, coarse in pairs:
        spread = geo.groupby(fine)[coarse].nunique()
        n_split = int((spread > 1).sum())
        rows.append({
            "variable_fine": fine,
            "variable_large": coarse,
            "n_modalites_fines": int(spread.size),
            "n_modalites_reparties_sur_plusieurs": n_split,
            "emboitement_strict": n_split == 0,
        })
        verdict = "emboîtement strict" if n_split == 0 else f"{n_split}/{spread.size} modalités réparties sur plusieurs"
        print(f"   - {fine} -> {coarse} : {verdict}")
    return {"geo_hierarchy": pd.DataFrame(rows)}

# Bornes [a, b) d'âge du conducteur principal pour l'analyse de fréquence corporelle.
BI_DRIVER_AGE_EDGES: tuple[float, ...] = (16.0, 30.0, 50.0, 60.0, 120.0)

def audit_bi_frequency(train_ds: PolicyDataset, geo: pd.DataFrame | None) -> list[GroupedClaimsTable]:
    """Analyse la fréquence RC corporelle par regroupements grossiers des variables tarifaires.

    Args:
        train_ds: Jeu d'entraînement validé.
        geo: Colonnes géographiques auxiliaires alignées sur `train_ds`, ou `None`.

    Returns:
        Liste des tableaux de sinistralité corporelle par variable.
    """
    bi = train_ds.for_peril("bi")
    tables = [
        one_way_claims_table(bi, "driv_m_age", bin_edges=BI_DRIVER_AGE_EDGES),
        one_way_claims_table(bi, "admi_risk_year"),
        one_way_claims_table(bi, "veh_fuel"),
        one_way_claims_table(bi, "veh_use"),
        one_way_claims_table(bi, "veh_type"),
    ]
    if geo is not None:
        tables.insert(1, one_way_claims_table(bi, "geo_region_fr", values=geo["geo_region_fr"].to_numpy(dtype=object)))
    print("\n7. FRÉQUENCE RC CORPORELLE (BI) PAR REGROUPEMENT")
    print("-" * 95)
    for tab in tables:
        print(f"   [{tab.variable}]")
        _print_grouped_table(tab)
    return tables

def print_complementary_eda_diagnostics(
    train_ds: PolicyDataset,
    game_ds: PolicyDataset,
) -> dict[str, object]:
    """Exécute et affiche l'ensemble des diagnostics statistiques complémentaires de l'EDA.

    Args:
        train_ds: Jeu d'entraînement validé.
        game_ds: Jeu d'évaluation validé.

    Returns:
        Dictionnaire agrégeant les résultats et tableaux produits par chaque audit.
    """
    results: dict[str, object] = {}
    results.update(audit_train_vs_game(train_ds, game_ds))
    audit_categories_and_time(train_ds, game_ds)
    results.update(audit_exposure(train_ds))
    results.update(audit_missingness_by_year(train_ds))
    results.update(audit_severity_index_and_scope(train_ds))
    results.update(audit_vehicle_quantiles(train_ds))
    results.update(audit_record_consistency(train_ds, game_ds))
    return results

def audit_data_dictionary(
    filepath: str,
    train_ds: PolicyDataset,
    game_ds: PolicyDataset,
) -> dict[str, object]:
    """Construit le dictionnaire exhaustif des colonnes du CSV source (train et game).

    Args:
        filepath: Chemin du fichier CSV source (`Data/sample_auto_ulb.csv`).
        train_ds: Jeu d'entraînement filtré et validé.
        game_ds: Jeu d'évaluation validé.

    Returns:
        Dictionnaire contenant le tableau `data_dictionary` (une ligne par colonne CSV).
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().lstrip("\ufeff")
    sep = ";" if ";" in header_line else ","
    raw = pd.read_csv(filepath, sep=sep, encoding="utf-8", low_memory=False)
    raw["id"] = pd.to_numeric(raw["id"], errors="coerce")

    train_ids = set(np.asarray(train_ds.column_array("id"), dtype=np.int64).tolist())
    game_ids = set(np.asarray(game_ds.column_array("id"), dtype=np.int64).tolist()) if game_ds.size() else set()
    df_tr = raw[raw["id"].isin(train_ids)].copy()
    df_ga = raw[raw["id"].isin(game_ids)].copy() if game_ids else raw.iloc[0:0].copy()

    target_cols = {
        "claim_nb_tpl_md", "claim_nb_tpl_bi",
        "claim_amt_cut_tpl_md", "claim_amt_cut_tpl_bi",
    }
    meta_cols = {"id", "purpose", "admi_risk_year", "admi_risk_exposure"}
    geo_aux_cols = {"geo_region_fr", "geo_province_fr", "geo_munty_fr", "geo_postcode_lng", "geo_postcode_lat"}

    def _role(col: str) -> str:
        if col in target_cols:
            return "cible"
        if col == "admi_risk_exposure":
            return "offset_exposition"
        if col == "admi_risk_year":
            return "temporelle"
        if col in meta_cols:
            return "identifiant_split"
        if col in geo_aux_cols:
            return "geo_auxiliaire"
        return "explicative"

    rows: list[dict[str, object]] = []
    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    for col in raw.columns:
        s_tr = df_tr[col]
        s_ga = df_ga[col] if col in df_ga.columns else pd.Series(dtype=object)
        pct_na_tr = float(s_tr.isna().mean() * 100.0) if len(s_tr) else float("nan")
        pct_na_ga = float(s_ga.isna().mean() * 100.0) if len(s_ga) else float("nan")
        n_uniq_tr = int(s_tr.nunique(dropna=True))

        is_num = pd.api.types.is_numeric_dtype(s_tr)
        if is_num:
            valid = pd.to_numeric(s_tr, errors="coerce").dropna()
            min_v = float(valid.min()) if len(valid) else float("nan")
            p50_v = float(valid.median()) if len(valid) else float("nan")
            p99_v = float(valid.quantile(0.99)) if len(valid) else float("nan")
            max_v = float(valid.max()) if len(valid) else float("nan")
        else:
            min_v = p50_v = p99_v = max_v = float("nan")

        notes: list[str] = []
        if col == "driv_m_age" and is_num:
            v = pd.to_numeric(s_tr, errors="coerce")
            n_lt = int((v < min_age).sum())
            n_gt = int((v > max_age).sum())
            notes.append(f"<{min_age}: {n_lt} ; >{max_age}: {n_gt} (max={int(v.max())})")
        elif col == "veh_age" and is_num:
            v = pd.to_numeric(s_tr, errors="coerce")
            notes.append(f">{VEHICLE_AGE_CAP} ans: {int((v > VEHICLE_AGE_CAP).sum())} (max={int(v.max())})")
        elif col == "veh_seats" and is_num:
            vc = pd.to_numeric(s_tr, errors="coerce").dropna().astype(int).value_counts().sort_index()
            rare = [f"{int(k)}={int(cnt)}" for k, cnt in vc.items() if int(cnt) < 500]
            if rare:
                notes.append("modalités rares (<500 polices): " + ", ".join(rare))
            else:
                notes.append("toutes modalités >= 500 polices")
        elif col == "veh_make":
            vals_str = s_tr.dropna().astype(str)
            n_raw = int(vals_str.nunique())
            n_norm = int(vals_str.str.strip().str.lower().nunique())
            n_ws = int((vals_str != vals_str.str.strip()).sum())
            if n_raw == n_norm and n_ws == 0:
                notes.append(f"aucun doublon casse/espace ({n_raw} modalités)")
            else:
                notes.append(f"brut={n_raw}, normalisé={n_norm}, espaces={n_ws}")
        elif col == "veh_years_claim_free":
            notes.append("NA structurel probable (colinéaire à veh_age hors NA)")
        elif col == "driv_y_age" and "driv_y_add_flg" in df_tr.columns:
            na_flg1 = float(df_tr.loc[df_tr["driv_y_add_flg"] == 1, col].isna().mean() * 100.0)
            notes.append(f"conditionnel à driv_y_add_flg=1 (NA si flg=1: {na_flg1:.1f} %)")
        elif col == "admi_risk_exposure":
            n_zero = int((pd.to_numeric(raw.loc[raw["purpose"] == "train", col], errors="coerce") <= 0).sum())
            notes.append(f"exclus expo<=0 dans train brut: {n_zero}")
        elif col in target_cols and col.startswith("claim_amt_cut_"):
            peril_nb_col = col.replace("claim_amt_cut_", "claim_nb_")
            if peril_nb_col in df_tr.columns:
                n_s = pd.to_numeric(df_tr[peril_nb_col], errors="coerce")
                c_s = pd.to_numeric(df_tr[col], errors="coerce")
                mask_p = np.isfinite(n_s) & np.isfinite(c_s) & (n_s >= 1)
                if bool(np.any(mask_p)):
                    unit = c_s[mask_p] / n_s[mask_p]
                    notes.append(f"n_sin={int(n_s[mask_p].sum())}, moy_unit={float(c_s[mask_p].sum()/n_s[mask_p].sum()):,.0f} €, <{MICRO_CLAIM_EUR:.0f}€: {int((unit < MICRO_CLAIM_EUR).sum())}")

        rows.append({
            "variable": str(col),
            "role": _role(str(col)),
            "dtype": str(s_tr.dtype),
            "pct_na_train": round(pct_na_tr, 3),
            "pct_na_game": round(pct_na_ga, 3),
            "n_unique_train": n_uniq_tr,
            "min_train": round(min_v, 4) if np.isfinite(min_v) else np.nan,
            "p50_train": round(p50_v, 4) if np.isfinite(p50_v) else np.nan,
            "p99_train": round(p99_v, 4) if np.isfinite(p99_v) else np.nan,
            "max_train": round(max_v, 4) if np.isfinite(max_v) else np.nan,
            "note_qualite": " ; ".join(notes),
        })

    df_dict = pd.DataFrame(rows)
    print("\n9. DICTIONNAIRE COMPLET DES VARIABLES & CONTRÔLES QUALITÉ")
    print("-" * 95)
    print(f"   - Colonnes CSV auditées : {len(df_dict)} | train = {len(df_tr):,} | game = {len(df_ga):,}")
    for _, r in df_dict[df_dict["note_qualite"] != ""].iterrows():
        print(f"   - {r['variable']:<22} [{r['role']:<17}] : {r['note_qualite']}")
    return {"data_dictionary": df_dict}

def audit_pca_and_collinearity(clipped_ds: PolicyDataset) -> dict[str, object]:
    """Exécute l'ACP normée pondérée par l'exposition sur les variables numériques du portefeuille.

    Args:
        clipped_ds: Jeu d'entraînement écrêté (`QuantileClipper`).

    Returns:
        Dictionnaire contenant le résultat brut ACP, les colonnes, la table de variance
        expliquée (`pca_variance`) et les saturations/cos² (`pca_loadings`).
    """
    pca_cols: tuple[str, ...] = (*DEFAULT_PCA_FEATURES, "admi_risk_exposure")
    pca_res = compute_pca_diagnostics(clipped_ds, columns=pca_cols, weights="exposure")
    eig = np.asarray(pca_res["eigenvalues"], dtype=np.float64)
    evr = np.asarray(pca_res["explained_variance_ratio"], dtype=np.float64) * 100.0
    cvr = np.asarray(pca_res["cumulative_variance_ratio"], dtype=np.float64) * 100.0
    cond = np.asarray(pca_res["condition_indices"], dtype=np.float64)
    load = np.asarray(pca_res["loadings"], dtype=np.float64)
    cos2 = np.asarray(pca_res["cos2"], dtype=np.float64)

    df_var = pd.DataFrame({
        "composante": [f"PC{i + 1}" for i in range(eig.size)],
        "valeur_propre": eig,
        "variance_expliquee_pct": evr,
        "variance_cumulee_pct": cvr,
        "indice_conditionnement": cond,
    })
    df_load = pd.DataFrame({
        "variable": list(pca_cols),
        "PC1": load[:, 0],
        "PC2": load[:, 1],
        "PC3": load[:, 2] if load.shape[1] > 2 else np.nan,
        "cos2_PC1_PC2": cos2[:, 0] + cos2[:, 1],
    })

    print("\n10. ACP PONDÉRÉE PAR L'EXPOSITION (DIAGNOSTIC DE COLINÉARITÉ)")
    print("-" * 95)
    print(df_var.round(3).to_string(index=False))
    print("\n   Saturations (corrélations variables–axes) :")
    print(df_load.round(3).to_string(index=False))
    return {
        "pca_result": pca_res,
        "pca_columns": pca_cols,
        "pca_variance": df_var,
        "pca_loadings": df_load,
    }

def audit_portfolio_temporal_drift(train_ds: PolicyDataset) -> dict[str, object]:
    """Audite la dérive temporelle du mix de portefeuille et de l'âge conducteur (2021–2024).

    Args:
        train_ds: Jeu d'entraînement validé.

    Returns:
        Dictionnaire contenant `portfolio_temporal_drift` et `driver_age_by_year`.
    """
    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    age_audit = audit_driver_age_by_year(train_ds, min_age=min_age, max_age=max_age)
    df_age_yr = pd.DataFrame([
        {"admi_risk_year": int(yr), **dict(stats)}
        for yr, stats in sorted(age_audit.items())
    ])

    years = np.asarray(train_ds.column_array("admi_risk_year"), dtype=np.int64)
    exp = np.asarray(train_ds.column_array("admi_risk_exposure"), dtype=np.float64)
    fuel = pd.Series(np.asarray(train_ds.column_array("veh_fuel"), dtype=object)).fillna("Missing").astype(str)
    num_cols = ("driv_m_age", "veh_value", "veh_age", "veh_power", "veh_weight", "cont_seniority")
    main_fuels = ("gasoil", "petrol", "hybrid", "electricity")

    rows: list[dict[str, float | int]] = []
    for yr in sorted(int(y) for y in np.unique(years)):
        mask = years == yr
        w = exp[mask]
        w_sum = float(np.sum(w))
        row: dict[str, float | int] = {
            "admi_risk_year": yr,
            "n_polices": int(np.sum(mask)),
            "exposition_totale": w_sum,
            "exposition_moyenne": w_sum / max(int(np.sum(mask)), 1),
        }
        for col in num_cols:
            arr = np.asarray(train_ds.column_array(col), dtype=np.float64)[mask]
            ok = np.isfinite(arr) & (w > 0.0)
            row[f"{col}_moy_pond"] = float(np.average(arr[ok], weights=w[ok])) if bool(np.any(ok)) else float("nan")
        fuel_yr = fuel.iloc[np.flatnonzero(mask)]
        for f_name in main_fuels:
            f_mask = (fuel_yr.str.lower() == f_name).to_numpy()
            row[f"part_{f_name}_pct"] = float(np.sum(w[f_mask]) / max(w_sum, 1e-12) * 100.0)
        other_mask = ~fuel_yr.str.lower().isin(main_fuels).to_numpy()
        row["part_autres_carburants_pct"] = float(np.sum(w[other_mask]) / max(w_sum, 1e-12) * 100.0)
        rows.append(row)

    df_drift = pd.DataFrame(rows)
    print("\n11. DÉRIVE TEMPORELLE DU MIX DE PORTEFEUILLE (2021–2024)")
    print("-" * 95)
    print(df_drift.round(2).to_string(index=False))
    return {"portfolio_temporal_drift": df_drift, "driver_age_by_year": df_age_yr}

def audit_micro_claims(train_ds: PolicyDataset) -> dict[str, object]:
    """Quantifie le poids et l'effet des micro-sinistres (< 10 € et <= 1 €) sur MD et BI.

    Args:
        train_ds: Jeu d'entraînement validé.

    Returns:
        Dictionnaire contenant le tableau `micro_claims_audit`.
    """
    rows: list[dict[str, float | int | str]] = []
    for label, peril in (("dommages matériels (MD)", "md"), ("dommages corporels (BI)", "bi")):
        n = np.asarray(train_ds.column_array(f"claim_number_{peril}"), dtype=np.float64)
        c = np.asarray(train_ds.column_array(f"claim_amount_{peril}"), dtype=np.float64)
        hit = np.isfinite(n) & np.isfinite(c) & (n >= 1.0)
        if not bool(np.any(hit)):
            continue
        n_h = n[hit]
        c_h = c[hit]
        s_h = c_h / n_h
        lt10 = s_h < MICRO_CLAIM_EUR
        le1 = s_h <= 1.0
        n_tot = float(np.sum(n_h))
        c_tot = float(np.sum(c_h))
        n_lt10 = float(np.sum(n_h[lt10]))
        c_lt10 = float(np.sum(c_h[lt10]))
        s_floor = np.maximum(s_h, MICRO_CLAIM_EUR)
        rows.append({
            "garantie": label,
            "n_sinistres_tot": int(n_tot),
            "n_lt_10eur": int(n_lt10),
            "pct_sinistres_lt_10eur": float(100.0 * n_lt10 / max(n_tot, 1.0)),
            "part_charge_lt_10eur_pct": float(100.0 * c_lt10 / max(c_tot, 1e-12)),
            "n_le_1eur": int(np.sum(n_h[le1])),
            "severite_moy_brute": float(c_tot / max(n_tot, 1.0)),
            "severite_moy_hors_lt_10eur": float((c_tot - c_lt10) / max(n_tot - n_lt10, 1.0)),
            "severite_moy_plancher_10eur": float(np.sum(n_h * s_floor) / max(n_tot, 1.0)),
        })
    df_micro = pd.DataFrame(rows)
    print("\n12. AUDIT DES MICRO-SINISTRES (< 10 €) MD & BI")
    print("-" * 95)
    print(df_micro.round(4).to_string(index=False))
    return {"micro_claims_audit": df_micro}

def audit_one_way(
    train_ds: PolicyDataset,
    *,
    variables: Sequence[tuple[str, bool]] = ONE_WAY_VARIABLES,
    severity_index: dict[int, float] | None = None,
    clipped_ds: PolicyDataset | None = None,
) -> list[GroupedClaimsTable]:
    """Produit les tableaux univariés sur variables véhicule écrêtées et indicatrices.

    Args:
        train_ds: Jeu d'entraînement validé.
        variables: Couples `(colonne, est_continue)` à analyser.
        severity_index: Indice d'inflation annuel appliqué aux montants, ou `None`.
        clipped_ds: Jeu déjà écrêté par `QuantileClipper`, calculé si `None`.

    Returns:
        Liste des tableaux univariés pour les variables demandées et les
        indicatrices d'écrêtement ou de valeurs manquantes.
    """
    ds_use = clipped_ds if clipped_ds is not None else QuantileClipper().fit(train_ds).transform_dataset(train_ds)
    tables: list[GroupedClaimsTable] = []
    for col, continuous in variables:
        if continuous:
            vals = np.asarray(ds_use.column_array(col), dtype=np.float64)
            edges = _quantile_edges(vals, N_QUANTILE_BINS)
            tables.append(one_way_claims_table(ds_use, col, bin_edges=edges, severity_index=severity_index))
        else:
            tables.append(one_way_claims_table(ds_use, col, severity_index=severity_index))
    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    flags = extract_capping_and_missingness_indicators(
        train_ds, min_driver_age=min_age, max_driver_age=max_age, max_veh_age=VEHICLE_AGE_CAP,
    )
    for name, arr in flags.items():
        tables.append(one_way_claims_table(ds_use, name, values=np.asarray(arr, dtype=np.int64), severity_index=severity_index))
    return tables