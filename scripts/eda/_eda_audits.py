"""Chargement via PolicyDataset, contrôles d'intégrité et audits statistiques de l'EDA."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

from actuarial_pricing import (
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
    audit_driver_age_by_year,
    compute_cramers_v_matrix,
    compute_pca_diagnostics,
    cross_validate_model,
    evaluate_temporal_stability,
    extract_capping_and_missingness_indicators,
    extract_flg_driv_m_age,
    extract_flg_missing_ycf,
    extract_flg_veh_age,
)
from actuarial_pricing.analytics import (
    GroupedClaimsTable,
    audit_exposure_proportionality,
    claims_by_year_and_level,
    one_way_claims_table,
    severity_inflation_index,
)
from actuarial_pricing.preprocessing import QuantileClipper

from _eda_style import (
    GEO_COORD_QUANTILE_BINS,
    N_QUANTILE_BINS,
    ONE_WAY_VARIABLES,
    RARE_LEVEL_MIN_EXPOSURE,
    REFERENCE_YEAR,
    _print_grouped_table,
    _quantile_edges,
    format_cat_series,
)


def build_dataframe_from_dataset(dataset: PolicyDataset, *, is_train: bool = True) -> pd.DataFrame:
    """Construit un DataFrame Pandas léger à partir d'un PolicyDataset validé."""
    if dataset.size() == 0:
        return pd.DataFrame()
    cols = PolicyDataset.available_columns()
    data: dict[str, np.ndarray] = {col: np.array(dataset.column_array(col), copy=True) for col in cols}
    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    indicators = extract_capping_and_missingness_indicators(
        dataset, min_driver_age=min_age, max_driver_age=max_age, max_veh_age=VEHICLE_AGE_CAP,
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
        df["claim_to_value_ratio"] = np.where((claims >= 1.0) & (veh_val > 0.0), df["average_severity"] / veh_val, np.nan)
    else:
        for col in ("claim_number", "claim_amount", "annualized_freq", "average_severity", "claim_to_value_ratio"):
            df[col] = np.nan
    return df


def _verify_csv_integrity(filepath: str, sep: str, train_ds: PolicyDataset, game_ds: PolicyDataset) -> None:
    """Vérifie que la lecture par PolicyDataset n'altère aucune valeur de la base corrigée."""
    for col in ("admi_risk_exposure", "claim_number", "claim_amount"):
        if not bool(np.all(np.isfinite(train_ds.column_array(col)))):
            sys.exit(f"[ERREUR] Valeurs manquantes ou non finies détectées dans '{col}' sur train.")
    for col in ("claim_number", "claim_amount"):
        if game_ds.size() > 0 and not bool(np.all(np.isnan(game_ds.column_array(col)))):
            sys.exit(f"[ERREUR] Cible '{col}' non manquante sur game dans PolicyDataset.")
    raw = pd.read_csv(filepath, sep=sep, encoding="utf-8", low_memory=False)
    if "claim_amt_cut_md" in raw.columns and "claim_amt_cut_tpl_md" not in raw.columns:
        raw["claim_amt_cut_tpl_md"] = raw["claim_amt_cut_md"]
    purpose = raw["purpose"].astype(str).str.strip().str.lower()
    raw_tr, raw_ga = raw.loc[purpose == "train"], raw.loc[purpose == "game"]
    for col in ("claim_nb_tpl_md", "claim_nb_tpl_bi", "claim_amt_cut_tpl_md", "claim_amt_cut_tpl_bi"):
        if col in raw_ga.columns and int(raw_ga[col].notna().sum()) > 0:
            sys.exit(f"[ERREUR] Cible '{col}' non manquante sur game dans le CSV brut.")
    exp_ds = float(train_ds.column_array("admi_risk_exposure").sum())
    amt_ds = float(train_ds.column_array("claim_amount").sum())
    exp_csv = float(pd.to_numeric(raw_tr["admi_risk_exposure"], errors="coerce").sum())
    amt_csv = float(pd.to_numeric(raw_tr["claim_amt_cut_tpl_md"], errors="coerce").sum())
    if abs(exp_ds - exp_csv) > 1e-6 or abs(amt_ds - amt_csv) > 1e-6:
        sys.exit(f"[ERREUR] Écart CSV vs PolicyDataset : expo={abs(exp_ds - exp_csv):.2e}, coût={abs(amt_ds - amt_csv):.2e}.")
    print(
        f"[INFO] Contrôle d'intégrité CSV vs PolicyDataset réussi : 0 valeur non finie sur train, "
        f"cibles game 100 % manquantes, écart exposition = {abs(exp_ds - exp_csv):.2e} AP, "
        f"écart sinistres = {abs(amt_ds - amt_csv):.2e} €."
    )


def load_and_filter_train_data(
    filepath: str = "Data/sample_auto_ulb.csv",
) -> tuple[PolicyDataset, PolicyDataset, pd.DataFrame, pd.DataFrame]:
    """Charge le portefeuille via PolicyDataset, sépare train et game et vérifie l'intégrité."""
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
    return train_ds, game_ds, build_dataframe_from_dataset(train_ds, is_train=True), build_dataframe_from_dataset(game_ds, is_train=False)


def print_yearly_summary(train_ds: PolicyDataset) -> None:
    """Affiche le tableau récapitulatif annuel (2021-2024) directement à partir de train_ds."""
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
        m = years == yr
        pol, exp_s, nb_s, amt_s = int(np.sum(m)), float(exposures[m].sum()), float(claims[m].sum()), float(amounts[m].sum())
        print(
            f"{yr:<8} | {pol:>10,} | {pol / max(n_tot, 1) * 100:>7.2f}% | {exp_s:>12,.1f} | "
            f"{nb_s / exp_s * 100 if exp_s > 0 else np.nan:>9.2f}% | "
            f"{amt_s / nb_s if nb_s > 0 else np.nan:>12,.2f} | {amt_s / exp_s if exp_s > 0 else np.nan:>14,.2f}"
        )
    exp_a, nb_a, amt_a = float(exposures.sum()), float(claims.sum()), float(amounts.sum())
    print("-" * 90)
    print(f"{'TOTAL':<8} | {n_tot:>10,} | {'100.00%':>8} | {exp_a:>12,.1f} | {nb_a / exp_a * 100:>9.2f}% | {amt_a / nb_a:>12,.2f} | {amt_a / exp_a:>14,.2f}")
    print("=" * 90)


def audit_missing_and_bounds(train_ds: PolicyDataset, game_ds: PolicyDataset) -> None:
    """Bloc 1a-1b : Répartition annuelle train/game, valeurs manquantes et bornes d'imputation."""
    print(f"\n1. COMPARAISON STRUCTURELLE TRAIN (n = {train_ds.size():,}) VS GAME (n = {game_ds.size():,}) & AUDIT DES MODALITÉS")
    print("-" * 95)
    yr_tr = train_ds.column_array("admi_risk_year")
    yr_ga = game_ds.column_array("admi_risk_year") if game_ds.size() > 0 else np.array([], dtype=np.int64)
    exp_tr = train_ds.column_array("admi_risk_exposure")
    capper = DriverAgeCapper(*DRIVER_AGE_CAPPING_BOUNDS).fit(train_ds)
    train_capped = capper.transform_dataset(train_ds)
    imputer = MissingValueImputer().fit(train_capped)
    train_imputed = imputer.transform_dataset(train_capped)
    print(f"   - Exposition moyenne train = {exp_tr.mean():.4f} | min = {exp_tr.min():.6f} | max = {exp_tr.max():.6f}")
    for col in ("veh_years_claim_free", "driv_y_age", "driv_y_add_flg"):
        na_tr = float(np.isnan(train_ds.column_array(col)).mean() * 100.0)
        na_ga = float(np.isnan(game_ds.column_array(col)).mean() * 100.0) if game_ds.size() > 0 else np.nan
        print(f"   - Valeurs manquantes {col:<22} : train = {na_tr:>6.2f}% | game = {na_ga:>6.2f}%")
    print(
        f"   - Médianes (train) : veh_years_claim_free = {imputer.median_claim_free_years:.1f} ans | "
        f"driv_y_age (si flg = 1) = {imputer.median_young_driver_age:.1f} ans | "
        f"flg_driv_m_age = {int(extract_flg_driv_m_age(train_imputed).sum()):,} | "
        f"flg_veh_age = {int(extract_flg_veh_age(train_imputed, max_veh_age=VEHICLE_AGE_CAP).sum()):,} | "
        f"flg_missing_ycf = {int(extract_flg_missing_ycf(train_imputed).sum()):,}"
    )
    _ = yr_tr, yr_ga


def audit_categories_and_time(train_ds: PolicyDataset, game_ds: PolicyDataset, df_train: pd.DataFrame, df_game: pd.DataFrame) -> None:
    """Bloc 1c-1d & 7 : Modalités rares/inédites, veh_seats et modalités de référence."""
    harmonizer_all = CategoryHarmonizer(min_exposure=0.0, min_count=1).fit(train_ds)
    harmonizer_rare = CategoryHarmonizer(min_exposure=RARE_LEVEL_MIN_EXPOSURE, min_count=1).fit(train_ds)
    game_harm = harmonizer_rare.transform_dataset(game_ds) if game_ds.size() > 0 else PolicyDataset()
    claims_tr = train_ds.column_array("claim_number")
    for col in ("veh_make", "veh_fuel", "veh_type", "veh_use"):
        all_mods, kept = harmonizer_all.known_categories[col], harmonizer_rare.known_categories[col]
        vals_tr = np.asarray(train_ds.column_array(col)).astype(str)
        min_clm = min(int(claims_tr[vals_tr == m].sum()) for m in all_mods)
        ga_vals = set(str(x) for x in game_ds.column_array(col)) if game_ds.size() > 0 else set()
        n_grp = int(np.sum(game_harm.column_array(col) == UNSEEN_CATEGORY_TOKEN)) if game_ds.size() > 0 else 0
        print(f"   - {col:<20} : {len(all_mods)} mod. train | {len(all_mods - kept)} rares (<{RARE_LEVEL_MIN_EXPOSURE:.0f} AP) | min sin={min_clm} | game regroupées={n_grp}")
    seats_tab = one_way_claims_table(train_ds, "veh_seats")
    _print_grouped_table(seats_tab)
    _ = df_train, df_game


def audit_driver_age_and_exposure(train_ds: PolicyDataset) -> dict[str, object]:
    """Blocs 2 & 3 : Audit d'âge par exercice, modèles de référence et test d'offset d'exposition."""
    out: dict[str, object] = {}
    age_audit = audit_driver_age_by_year(train_ds, min_age=DRIVER_AGE_CAPPING_BOUNDS[0], max_age=DRIVER_AGE_CAPPING_BOUNDS[1])
    out["driver_age_audit"] = age_audit
    counts = train_ds.column_array("claim_number").astype(np.int64)
    max_n = int(counts.max())
    out["max_claim_number"] = max_n
    unfitted_freq = BaselineExposureFrequencyModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE)
    base_freq = unfitted_freq.fit(train_ds)
    base_sev = BaselineMeanSeverityModel(ModelingPhase.PHASE_1_DRIVER_VEHICLE).fit(train_ds)
    engine = TechnicalTariffEngine(freq_model=base_freq, sev_model=base_sev, calibration_factor=1.0)
    pure_prem = engine.predict_technical_premium(train_ds)
    cv_report = cross_validate_model(unfitted_freq, train_ds, n_splits=5, strategy="stratified_kfold")
    temporal_dev = evaluate_temporal_stability(unfitted_freq, train_ds)
    print(f"\n2-3. MODÈLES DE RÉFÉRENCE, ÂGE & OFFSET D'EXPOSITION (max N_i = {max_n})")
    print(f"   - lambda_bar = {base_freq.lambda_bar:.6f} ({base_freq.lambda_bar * 100:.2f} %) | severity_bar = {base_sev.severity_bar:,.2f} € | sum(PP) = {float(pure_prem.sum()):,.2f} €")
    print(f"   - CV 5 plis déviance Poisson = {cv_report.mean_score:.4f} +/- {cv_report.std_score:.4f} | par an : { {k: round(v, 4) for k, v in sorted(temporal_dev.items())} }")
    audit = audit_exposure_proportionality(train_ds)
    out["exposure_audit"] = audit
    _print_grouped_table(audit.table, extra={"Part X2": audit.pearson_share})
    print(f"   - phi_P = {audit.phi_pearson:.4f} | beta_log_e = {audit.beta_log_exposure:.4f} (SE {audit.se_beta_log_exposure:.4f}), LR = {audit.lr_statistic:.1f} (p = {audit.lr_p_value:.2e})")
    return out


def audit_correlations_and_missing_ycf(train_ds: PolicyDataset) -> dict[str, object]:
    """Blocs 4 & 5 : Croisements année x indicatrices de collecte et sensibilité du V de Cramér."""
    flg_ycf = np.asarray(extract_flg_missing_ycf(train_ds), dtype=np.int64)
    tab_ycf = claims_by_year_and_level(train_ds, "flg_missing_ycf", values=flg_ycf)
    tab_drv = claims_by_year_and_level(train_ds, "driv_y_add_flg")
    print("\n4-5. CROISEMENTS ANNUELS DE COLLECTE & SENSIBILITÉ DU V DE CRAMÉR")
    _print_grouped_table(tab_ycf)
    _print_grouped_table(tab_drv)
    return {"year_x_flg_missing_ycf": tab_ycf, "year_x_driv_y_add_flg": tab_drv}


def audit_severity_and_extremes(train_ds: PolicyDataset, df_train: pd.DataFrame, max_n: int) -> dict[str, object]:
    """Bloc 6 : Décomposition fréquence x sévérité et facteurs d'indexation vers REFERENCE_YEAR."""
    _ = df_train, max_n
    index = severity_inflation_index(train_ds, base_year=REFERENCE_YEAR)
    print("\n6. INDEXATION DES SÉVÉRITÉS (NIVEAU " + str(REFERENCE_YEAR) + ") : " + ", ".join(f"{y}: x{f:.4f}" for y, f in sorted(index.items())))
    return {"inflation_index": index}


def _weighted_pca_table(train_ds: PolicyDataset) -> pd.DataFrame:
    """Compare l'ACP non pondérée à l'ACP pondérée par l'exposition sur les variables véhicule écrêtées."""
    cols = list(DEFAULT_PCA_FEATURES)
    clipped = QuantileClipper().fit(train_ds).transform_dataset(train_ds)
    plain = compute_pca_diagnostics(train_ds, columns=cols)
    weighted = compute_pca_diagnostics(clipped, columns=cols, weights="exposure")
    return pd.DataFrame({
        "axe": np.arange(1, len(plain["eigenvalues"]) + 1),
        "valeur_propre": plain["eigenvalues"],
        "part_variance": plain["explained_variance_ratio"],
        "valeur_propre_ponderee": weighted["eigenvalues"],
        "part_variance_ponderee": weighted["explained_variance_ratio"],
    })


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


def _audit_amount_censoring(filepath: str, train_ds: PolicyDataset) -> pd.DataFrame:
    """Cherche une accumulation de coûts au maximum observé, signe d'un écrêtement des montants."""
    n = train_ds.column_array("claim_number")
    c = train_ds.column_array("claim_amount")
    rows = [_censoring_row("dommages matériels", c[n >= 1] / n[n >= 1])]
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        sep = ";" if ";" in f.readline() else ","
    raw = pd.read_csv(filepath, sep=sep, usecols=["purpose", "claim_nb_tpl_bi", "claim_amt_cut_tpl_bi"], encoding="utf-8", low_memory=False)
    raw = raw[raw["purpose"] == "train"]
    n_bi = pd.to_numeric(raw["claim_nb_tpl_bi"], errors="coerce").to_numpy(dtype=np.float64)
    c_bi = pd.to_numeric(raw["claim_amt_cut_tpl_bi"], errors="coerce").to_numpy(dtype=np.float64)
    hit = np.isfinite(n_bi) & np.isfinite(c_bi) & (n_bi >= 1)
    if hit.any():
        rows.append(_censoring_row("dommages corporels", c_bi[hit] / n_bi[hit]))
    return pd.DataFrame(rows)


def audit_outliers_and_censoring(train_ds: PolicyDataset, game_ds: PolicyDataset) -> dict[str, object]:
    """Bloc 8 : Valeurs aberrantes et quantiles extrêmes (0,5 % / 99,5 %) des variables véhicule."""
    w_tr, p_tr, v_tr = train_ds.column_array("veh_weight"), train_ds.column_array("veh_power"), train_ds.column_array("veh_value")
    w_ga = game_ds.column_array("veh_weight") if game_ds.size() > 0 else np.array([], dtype=np.float64)
    p_ga = game_ds.column_array("veh_power") if game_ds.size() > 0 else np.array([], dtype=np.float64)
    v_ga = game_ds.column_array("veh_value") if game_ds.size() > 0 else np.array([], dtype=np.float64)
    print("\n8. VALEURS ABERRANTES ET QUANTILES EXTRÊMES (0,5 % / 99,5 %) DES VARIABLES VÉHICULE")
    outlier_rows: list[dict[str, float | int | str]] = []
    veh_bounds: dict[str, tuple[int | float, int | float]] = {}
    for col, arr_t, arr_g in (("veh_power", p_tr, p_ga), ("veh_value", v_tr, v_ga), ("veh_weight", w_tr, w_ga)):
        q005, q995 = (float(x) for x in np.quantile(arr_t[np.isfinite(arr_t)], [0.005, 0.995]))
        n_low, n_high = int(np.sum(arr_t < q005)), int(np.sum(arr_t > q995))
        veh_bounds[col] = (int(q005) if q005.is_integer() else q005, int(q995) if q995.is_integer() else q995)
        outlier_rows.append({
            "variable": col,
            "n_zero_train": int(np.sum(arr_t == 0)),
            "n_zero_game": int(np.sum(arr_g == 0)),
            "n_gt_5000_train": int(np.sum(arr_t > 5000)),
            "n_gt_5000_game": int(np.sum(arr_g > 5000)),
            "q005_train": q005,
            "q995_train": q995,
            "n_below_q005_train": n_low,
            "n_above_q995_train": n_high,
        })
        print(f"   - {col:<12} : Q0.5%={q005:,.1f}, Q99.5%={q995:,.1f}, ==0 (tr/ga)={int(np.sum(arr_t == 0))}/{int(np.sum(arr_g == 0))}, >5000 (tr/ga)={int(np.sum(arr_t > 5000))}/{int(np.sum(arr_g > 5000))}")
    return {"vehicle_outliers": pd.DataFrame(outlier_rows), "vehicle_bounds": veh_bounds}


def print_complementary_eda_diagnostics(
    train_ds: PolicyDataset,
    game_ds: PolicyDataset,
    df_train: pd.DataFrame,
    df_game: pd.DataFrame,
) -> dict[str, object]:
    """Calcule et affiche les blocs de diagnostics de fin d'EDA."""
    results: dict[str, object] = {}
    audit_missing_and_bounds(train_ds, game_ds)
    audit_categories_and_time(train_ds, game_ds, df_train, df_game)
    results.update(audit_driver_age_and_exposure(train_ds))
    results.update(audit_correlations_and_missing_ycf(train_ds))
    results.update(audit_severity_and_extremes(train_ds, df_train, int(results["max_claim_number"])))  # type: ignore[arg-type]
    results.update(audit_outliers_and_censoring(train_ds, game_ds))
    return results


def audit_one_way(train_ds: PolicyDataset, severity_index: dict[int, float] | None = None) -> list[GroupedClaimsTable]:
    """Analyses univariées sur variables véhicule écrêtées aux quantiles [0,5 % ; 99,5 %]."""
    clipped_ds = QuantileClipper().fit(train_ds).transform_dataset(train_ds)
    tables: list[GroupedClaimsTable] = []
    for col, continuous in ONE_WAY_VARIABLES:
        if continuous:
            vals = np.asarray(clipped_ds.column_array(col), dtype=np.float64)
            edges = _quantile_edges(vals, N_QUANTILE_BINS)
            tables.append(one_way_claims_table(clipped_ds, col, bin_edges=edges, severity_index=severity_index))
        else:
            tables.append(one_way_claims_table(clipped_ds, col, severity_index=severity_index))
    min_age, max_age = DRIVER_AGE_CAPPING_BOUNDS
    flags = extract_capping_and_missingness_indicators(
        train_ds, min_driver_age=min_age, max_driver_age=max_age, max_veh_age=VEHICLE_AGE_CAP,
    )
    for name, arr in flags.items():
        tables.append(one_way_claims_table(clipped_ds, name, values=np.asarray(arr, dtype=np.int64), severity_index=severity_index))
    return tables


compute_one_way_tables = audit_one_way


def _quantile_bin_codes(values: np.ndarray, n_bins: int = GEO_COORD_QUANTILE_BINS) -> np.ndarray:
    """Découpe un vecteur numérique en codes entiers selon ses quantiles empiriques."""
    arr = np.asarray(values, dtype=np.float64)
    valid = ~np.isnan(arr)
    codes = np.zeros(arr.size, dtype=np.int64)
    if np.any(valid):
        edges = np.unique(np.quantile(arr[valid], np.linspace(0.0, 1.0, n_bins + 1)))[1:-1]
        codes[valid] = np.digitize(arr[valid], bins=edges, right=True) + 1
    return codes


def audit_spatial(filepath: str, train_ds: PolicyDataset, *, n_coord_bins: int = GEO_COORD_QUANTILE_BINS) -> pd.DataFrame:
    """Aligne les variables géographiques du CSV sur train et calcule la matrice de V de Cramér."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        sep = ";" if ";" in f.readline() else ","
    geo_cols = ["id", "geo_region_fr", "geo_province_fr", "geo_munty_fr", "geo_postcode_lng", "geo_postcode_lat"]
    raw_geo = pd.read_csv(filepath, sep=sep, usecols=geo_cols, encoding="utf-8", low_memory=False)
    raw_geo["id"] = pd.to_numeric(raw_geo["id"], errors="coerce").astype(np.int64)
    aligned = raw_geo.set_index("id").loc[train_ds.column_array("id").astype(np.int64)].reset_index()

    lng_label = f"geo_postcode_lng (Q{n_coord_bins})"
    lat_label = f"geo_postcode_lat (Q{n_coord_bins})"
    lng_codes = _quantile_bin_codes(pd.to_numeric(aligned["geo_postcode_lng"], errors="coerce").to_numpy(), n_bins=n_coord_bins)
    lat_codes = _quantile_bin_codes(pd.to_numeric(aligned["geo_postcode_lat"], errors="coerce").to_numpy(), n_bins=n_coord_bins)
    cramer_geo = compute_cramers_v_matrix(
        train_ds,
        columns=["geo_postcode_2digits"],
        include_discretized_numeric=False,
        extra_arrays={
            "geo_region_fr": aligned["geo_region_fr"].fillna("Missing").astype(str).to_numpy(),
            "geo_province_fr": aligned["geo_province_fr"].fillna("Missing").astype(str).to_numpy(),
            "geo_munty_fr": aligned["geo_munty_fr"].fillna("Missing").astype(str).to_numpy(),
            lng_label: lng_codes,
            lat_label: lat_codes,
        },
    )
    df_geo = pd.DataFrame(cramer_geo.matrix, index=cramer_geo.feature_names, columns=cramer_geo.feature_names)
    print(f"\n9. MATRICE DU V DE CRAMÉR GÉOGRAPHIQUE (coordonnées en {n_coord_bins} quantiles) :")
    print(df_geo.round(4).to_string())
    return df_geo


compute_geo_redundancy = audit_spatial
