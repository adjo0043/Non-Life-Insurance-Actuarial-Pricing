"""Script d'analyse diagnostique et de sélection séquentielle des modèles GLM de fréquence.

Ce script ajuste les spécifications successives du modèle GLM de Poisson et Quasi-Poisson
sur les données d'entraînement (127 745 polices), évalue la déviance hors échantillon par
validation croisée à 5 plis (transformateurs ré-ajustés dans chaque pli, sans fuite de
données), réalise les tests de rapport de vraisemblance (Chi2) et de Fisher (Quasi-Poisson)
entre modèles emboîtés, teste individuellement chaque interaction candidate au-dessus du
modèle de Phase 3, puis construit le modèle final épuré ``M_final`` (élimination des
variables non significatives ou colinéaires et regroupement des modalités non significatives
dans la modalité de référence) et affiche ses relativités, ses résidus de Pearson et de
déviance et les tests de surdispersion de Cameron-Trivedi.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.special
import scipy.stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.frequency.baseline import BaselineExposureFrequencyModel
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel
from actuarial_pricing.modeling.validation import cross_validate_model
from actuarial_pricing.preprocessing.transformers import (
    CategoryHarmonizer,
    DriverAgeCapper,
    MissingValueImputer,
)

# Variables retenues dans le modèle final épuré (Étape 1 : sélection des facteurs significatifs).
M_FINAL_FEATURES: tuple[str, ...] = (
    "driv_m_age",
    "driv_y_add_flg",
    "driv_y_age",
    "veh_age",
    "veh_fuel",
    "veh_use",
    "cont_seniority",
    "veh_years_claim_free",
    "flg_missing_ycf",
    "geo_postcode_2digits",
)

# Modalités conservées distinctes de la référence (Étape 2 : regroupement des modalités).
M_FINAL_KEPT_LEVELS: dict[str, tuple[str, ...]] = {
    "geo_postcode_2digits": ("10", "11", "12", "20", "21", "41", "44", "60", "62"),
    "veh_fuel": ("petrol",),
    "veh_use": ("professional",),
}


def _make_cv_transformers() -> list[Any]:
    """Renvoie la chaîne de prétraitement (non ajustée) ré-estimée dans chaque pli de CV."""
    return [DriverAgeCapper(18, 80), CategoryHarmonizer(min_exposure=100.0), MissingValueImputer()]


def _aicc(aic: float, n_params: float, n_obs: float) -> float:
    """Calcule le critère AICC : AIC + 2p(p+1) / (n - p - 1)."""
    denom = n_obs - n_params - 1.0
    return float(aic + (2.0 * n_params * (n_params + 1.0)) / denom) if denom > 0.0 else math.inf


def _compute_baseline_diagnostics(
    fitted_m0: BaselineExposureFrequencyModel,
    dataset: PolicyDataset,
) -> dict[str, float]:
    """Calcule les indicateurs statistiques du modèle nul homogène M0."""
    y = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    mu_0 = np.maximum(fitted_m0.predict(dataset), 1e-12)
    n = int(y.size)
    p = 1

    pos = y > 0.0
    terms = np.zeros_like(mu_0)
    terms[pos] = y[pos] * np.log(y[pos] / mu_0[pos])
    deviance = float(max(0.0, 2.0 * np.sum(terms - (y - mu_0))))
    mean_deviance = float(deviance / max(n, 1))

    log_fact = scipy.special.gammaln(y + 1.0)
    ll = float(np.sum(y * np.log(mu_0) - mu_0 - log_fact))
    aic = float(-2.0 * ll + 2.0 * p)
    bic = float(-2.0 * ll + p * math.log(max(n, 1)))
    phi_p = float(np.sum(((y - mu_0) ** 2) / mu_0) / max(n - p, 1))
    balance = float(np.sum(y) / np.sum(mu_0))
    return {
        "n_obs": float(n),
        "n_params": float(p),
        "df_model": 0.0,
        "df_resid": float(max(n - p, 1)),
        "deviance": deviance,
        "mean_deviance": mean_deviance,
        "aic": aic,
        "bic": bic,
        "phi_pearson": phi_p,
        "balance_factor": balance,
    }


def _compare_m0_to_m1(
    m0_diag: dict[str, float],
    m1_fitted: PoissonGLMFrequencyModel,
) -> dict[str, float]:
    """Compare le modèle nul homogène M0 au premier GLM M1."""
    m1_diag = m1_fitted.diagnostics_summary()
    delta_df = float(m1_diag["df_model"] - m0_diag["df_model"])
    delta_dev = float(m0_diag["deviance"] - m1_diag["deviance"])
    chi2_p = float(scipy.stats.chi2.sf(delta_dev, df=delta_df)) if delta_df > 0 and delta_dev > 0 else 1.0
    phi_1 = max(float(m1_diag["phi_pearson"]), 1e-12)
    df_resid_1 = max(float(m1_diag["df_resid"]), 1.0)
    f_stat = float((max(delta_dev, 0.0) / max(delta_df, 1.0)) / phi_1)
    f_p = float(scipy.stats.f.sf(f_stat, dfn=max(delta_df, 1.0), dfd=df_resid_1))
    return {
        "delta_df": delta_df,
        "delta_deviance": delta_dev,
        "chi2_p_value": chi2_p,
        "f_stat_qp": f_stat,
        "f_p_value_qp": f_p,
        "delta_aic": float(m1_diag["aic"] - m0_diag["aic"]),
        "delta_bic": float(m1_diag["bic"] - m0_diag["bic"]),
    }


def _residuals_summary(
    fitted: PoissonGLMFrequencyModel,
    dataset: PolicyDataset,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Calcule les résidus de Pearson r_i^P et de déviance r_i^D du GLM de Poisson."""
    y = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    mu = np.maximum(np.asarray(fitted.predict(dataset), dtype=np.float64), 1e-12)
    r_p = (y - mu) / np.sqrt(mu)
    pos = y > 0.0
    ylogy = np.zeros_like(y)
    ylogy[pos] = y[pos] * np.log(y[pos] / mu[pos])
    unit_dev = np.maximum(2.0 * (ylogy - (y - mu)), 0.0)
    r_d = np.sign(y - mu) * np.sqrt(unit_dev)

    def _stats(r: np.ndarray) -> dict[str, float]:
        return {
            "Moyenne": float(np.mean(r)),
            "Écart-type": float(np.std(r, ddof=1)),
            "Min": float(np.min(r)),
            "Q1": float(np.quantile(r, 0.25)),
            "Médiane": float(np.median(r)),
            "Q3": float(np.quantile(r, 0.75)),
            "Max": float(np.max(r)),
            "Somme des carrés": float(np.sum(r**2)),
            "% |r| > 2": float(np.mean(np.abs(r) > 2.0) * 100.0),
            "% |r| > 3": float(np.mean(np.abs(r) > 3.0) * 100.0),
        }

    table = pd.DataFrame(
        {"Résidus de Pearson r_i^P": _stats(r_p), "Résidus de déviance r_i^D": _stats(r_d)}
    ).T
    diag = fitted.diagnostics_summary()
    df_resid = max(float(diag["df_resid"]), 1.0)
    extra = {
        "pearson_chi2": float(np.sum(r_p**2)),
        "deviance": float(np.sum(r_d**2)),
        "phi_pearson": float(np.sum(r_p**2) / df_resid),
        "phi_deviance": float(np.sum(r_d**2) / df_resid),
        "df_resid": df_resid,
    }
    return table, extra


def main() -> None:
    """Exécute la sélection séquentielle et les diagnostics du GLM de fréquence."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)

    csv_path = PROJECT_ROOT / "Data" / "Database.csv"
    print("=" * 100)
    print("ANALYSE ET DIAGNOSTICS DU MODÈLE GLM DE FRÉQUENCE (POISSON / QUASI-POISSON)")
    print("=" * 100)
    print(f"Chargement des données depuis : {csv_path}")

    full_ds = PolicyDataset.from_csv_file(csv_path)
    raw_train_ds, raw_game_ds = full_ds.split_by_purpose()
    print(
        f"Portefeuille chargé : {full_ds.size():,} polices au total "
        f"(train = {raw_train_ds.size():,}, game = {raw_game_ds.size():,})"
    )

    # Prétraitement sans fuite de données calibré uniquement sur train_ds
    capper = DriverAgeCapper(18, 80).fit(raw_train_ds)
    train_capped = capper.transform_dataset(raw_train_ds)

    harmonizer = CategoryHarmonizer(min_exposure=100.0).fit(train_capped)
    train_harmonized = harmonizer.transform_dataset(train_capped)

    imputer = MissingValueImputer().fit(train_harmonized)
    train_ds = imputer.transform_dataset(train_harmonized)

    n_obs = float(train_ds.size())
    n_missing_ycf = int(np.sum(train_ds.column_array("flg_missing_ycf")))
    print(
        f"Prétraitement appliqué sur train_ds : écrêtage âge [18, 80], "
        f"harmonisation catégorielle (seuil 100 AP), imputation médiane "
        f"(années sans sinistre = {imputer.median_claim_free_years:.1f} ans, "
        f"âge second conducteur = {imputer.median_young_driver_age:.1f} ans)."
    )
    print(
        f"Indicateur flg_missing_ycf conservé après imputation : {n_missing_ycf:,} polices "
        f"({n_missing_ycf / n_obs * 100.0:.2f} %) — ajouté comme effet principal dès la Phase 2."
    )
    print(
        "Validation croisée : DriverAgeCapper(18, 80) -> CategoryHarmonizer(100 AP) -> "
        "MissingValueImputer ré-ajustés dans chaque pli sur raw_train_ds (zéro fuite)."
    )

    # Définition des 7 spécifications (6 séquentielles + modèle final épuré)
    specifications: list[tuple[str, str, Any]] = [
        (
            "M0",
            "Modèle nul homogène (exposition seule)",
            BaselineExposureFrequencyModel(phase=ModelingPhase.PHASE_1_DRIVER_VEHICLE),
        ),
        (
            "M1",
            "Phase 1 : Conducteur + Véhicule linéaire",
            PoissonGLMFrequencyModel(
                phase=ModelingPhase.PHASE_1_DRIVER_VEHICLE,
                include_quadratic_age=False,
                include_risk_year=False,
            ),
        ),
        (
            "M1_quad",
            "Phase 1 + Âge du conducteur quadratique",
            PoissonGLMFrequencyModel(
                phase=ModelingPhase.PHASE_1_DRIVER_VEHICLE,
                include_quadratic_age=True,
                include_risk_year=False,
            ),
        ),
        (
            "M2",
            "Phase 2 : Ajout Contrat + Historique (+ flg_missing_ycf) + Année",
            PoissonGLMFrequencyModel(
                phase=ModelingPhase.PHASE_2_CONTRACT_HISTORY,
                include_quadratic_age=True,
                include_risk_year=True,
            ),
        ),
        (
            "M3",
            "Phase 3 : Ajout Géographie (code postal 2 chiffres)",
            PoissonGLMFrequencyModel(
                phase=ModelingPhase.PHASE_3_GEOGRAPHIC,
                include_quadratic_age=True,
                include_risk_year=True,
            ),
        ),
        (
            "M3_inter",
            "Phase 3 + Interactions métier et structurelles",
            PoissonGLMFrequencyModel(
                phase=ModelingPhase.PHASE_3_GEOGRAPHIC,
                include_quadratic_age=True,
                include_risk_year=True,
                include_interactions=True,
            ),
        ),
        (
            "M_final",
            "Modèle final épuré : sélection & regroupement des modalités",
            PoissonGLMFrequencyModel(
                phase=ModelingPhase.PHASE_3_GEOGRAPHIC,
                features=M_FINAL_FEATURES,
                include_quadratic_age=True,
                include_risk_year=True,
                interaction_terms=(("driv_m_age", "veh_age"),),
                kept_category_levels=M_FINAL_KEPT_LEVELS,
            ),
        ),
    ]

    fitted_models: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    m0_diag_store: dict[str, float] = {}

    print(f"\n1. AJUSTEMENT DES {len(specifications)} MODÈLES ET VALIDATION CROISÉE À 5 PLIS...")
    for code, label, spec in specifications:
        fitted = spec.fit(train_ds)
        cv_report = cross_validate_model(
            spec,
            raw_train_ds,
            n_splits=5,
            transformers=_make_cv_transformers(),
            strategy="stratified_kfold",
        )
        fitted_models[code] = fitted
        print(f"   - {code:<9} ajusté (CV 5 plis : déviance moyenne = {cv_report.mean_score:.6f})")

        if isinstance(fitted, BaselineExposureFrequencyModel):
            diag = _compute_baseline_diagnostics(fitted, train_ds)
            m0_diag_store = diag
        else:
            diag = fitted.diagnostics_summary()

        summary_rows.append(
            {
                "Modèle": code,
                "Description": label,
                "Nb params": int(diag["n_params"]),
                "Déviance totale": float(diag["deviance"]),
                "Déviance moyenne": float(diag["mean_deviance"]),
                "AIC": float(diag["aic"]),
                "AICC": _aicc(float(diag["aic"]), float(diag["n_params"]), n_obs),
                "BIC": float(diag["bic"]),
                "Dispersion phi_P": float(diag["phi_pearson"]),
                "Déviance 5-Fold CV": float(cv_report.mean_score),
                "Ratio de Balance": float(diag["balance_factor"]),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "-" * 100)
    print(f"TABLEAU RÉCAPITULATIF DES {len(specifications)} SPÉCIFICATIONS DE FRÉQUENCE")
    print("-" * 100)
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:,.5f}"))

    # 2. Tests d'hypothèses emboîtés séquentiels (+ test de simplification M_final dans M3_inter)
    nested_pairs = [
        ("M0", "M1"),
        ("M1", "M1_quad"),
        ("M1_quad", "M2"),
        ("M2", "M3"),
        ("M3", "M3_inter"),
        ("M_final", "M3_inter"),
    ]
    nested_rows: list[dict[str, Any]] = []
    aicc_by_code = {row["Modèle"]: row["AICC"] for row in summary_rows}
    cv_by_code = {row["Modèle"]: row["Déviance 5-Fold CV"] for row in summary_rows}
    for small_code, large_code in nested_pairs:
        if small_code == "M0":
            comp = _compare_m0_to_m1(m0_diag_store, fitted_models[large_code])
        else:
            comp = fitted_models[small_code].compare_nested(fitted_models[large_code])
        nested_rows.append(
            {
                "Comparaison": f"{small_code} -> {large_code}",
                "Delta df": int(round(comp["delta_df"])),
                "Delta Deviance": comp["delta_deviance"],
                "p-value Chi2 (Poisson)": comp["chi2_p_value"],
                "Stat F (Quasi-Poisson)": comp["f_stat_qp"],
                "p-value F (QP)": comp["f_p_value_qp"],
                "Delta AIC": comp["delta_aic"],
                "Delta AICC": float(aicc_by_code[large_code] - aicc_by_code[small_code]),
                "Delta BIC": comp["delta_bic"],
                "Delta CV": float(cv_by_code[large_code] - cv_by_code[small_code]),
            }
        )

    nested_df = pd.DataFrame(nested_rows)
    print("\n" + "-" * 100)
    print("TESTS DE DÉVIANCE EMBOÎTÉS SÉQUENTIELS (POISSON CHI2 & QUASI-POISSON FISHER)")
    print("-" * 100)
    print(nested_df.to_string(index=False, float_format=lambda v: f"{v:,.5g}"))

    # Lecture du test de simplification M_final vs M3_inter
    final_vs_full = nested_rows[-1]
    print(
        f"\n=> Test de simplification M_final vs M3_inter : suppression de "
        f"{final_vs_full['Delta df']} paramètres, F(QP) = {final_vs_full['Stat F (Quasi-Poisson)']:.4f}, "
        f"p-value = {final_vs_full['p-value F (QP)']:.4f} "
        f"({'H0 non rejetée au seuil 5 % : simplification acceptée' if final_vs_full['p-value F (QP)'] > 0.05 else 'H0 rejetée au seuil 5 %'})."
    )
    print(
        f"   Gains de M_final par rapport à M3_inter : AIC {-final_vs_full['Delta AIC']:+,.2f} | "
        f"AICC {-final_vs_full['Delta AICC']:+,.2f} | BIC {-final_vs_full['Delta BIC']:+,.2f} | "
        f"Déviance CV {-final_vs_full['Delta CV']:+.6f} (valeurs négatives = M_final meilleur)."
    )

    # 3. Test individuel de chaque interaction candidate au-dessus de M3
    # Note : veh_years_claim_free x flg_missing_ycf n'est plus testée, car strictement colinéaire
    # à l'effet principal flg_missing_ycf (veh_years_claim_free = constante imputée si flg = 1).
    candidate_interactions: list[tuple[str, tuple[str, str]]] = [
        ("Borne d'âge : driv_m_age * flg_driv_m_age", ("driv_m_age", "flg_driv_m_age")),
        ("Jeune conducteur x Puissance : driv_m_age * veh_power", ("driv_m_age", "veh_power")),
        ("Âge conducteur x Âge véhicule : driv_m_age * veh_age", ("driv_m_age", "veh_age")),
        ("Utilitaire x Usage pro : veh_type[van] * veh_use[pro]", ("veh_type", "veh_use")),
        ("Jeunes < 25 ans x COVID 2021 : u25 * year_2021", ("driv_m_age", "admi_risk_year")),
    ]
    m3_fitted: PoissonGLMFrequencyModel = fitted_models["M3"]
    inter_rows: list[dict[str, Any]] = []

    for label_inter, pair in candidate_interactions:
        cand_model = PoissonGLMFrequencyModel(
            phase=ModelingPhase.PHASE_3_GEOGRAPHIC,
            include_quadratic_age=True,
            include_risk_year=True,
            include_interactions=False,
            interaction_terms=(pair,),
        ).fit(train_ds)
        comp = m3_fitted.compare_nested(cand_model)
        is_sig = comp["f_p_value_qp"] < 0.05 and comp["delta_aic"] < 0.0
        inter_rows.append(
            {
                "Interaction testée (M3 + terme)": label_inter,
                "Delta df": int(round(comp["delta_df"])),
                "Delta Deviance": comp["delta_deviance"],
                "p-value Chi2": comp["chi2_p_value"],
                "Stat F (QP)": comp["f_stat_qp"],
                "p-value F (QP)": comp["f_p_value_qp"],
                "Delta AIC": comp["delta_aic"],
                "Delta BIC": comp["delta_bic"],
                "Retenue (p<5%)": "OUI" if is_sig else "NON",
            }
        )

    inter_df = pd.DataFrame(inter_rows)
    print("\n" + "-" * 100)
    print("TEST INDIVIDUEL D'APPORT DE CHAQUE INTERACTION CANDIDATE AU-DESSUS DE M3")
    print("-" * 100)
    print(inter_df.to_string(index=False, float_format=lambda v: f"{v:,.5g}"))
    print(
        "(veh_years_claim_free * flg_missing_ycf n'est pas testée : produit = 7 x flg_missing_ycf, "
        "strictement colinéaire à l'effet principal flg_missing_ycf.)"
    )

    # 4. Construction du modèle final M_final : spécification retenue
    final_model: PoissonGLMFrequencyModel = fitted_models["M_final"]
    final_diag = final_model.diagnostics_summary()
    merged = final_model._backend["merged_category_levels"] if final_model._backend is not None else {}
    print("\n" + "-" * 100)
    print("MODÈLE FINAL ÉPURÉ M_final (SÉLECTION DES VARIABLES & REGROUPEMENT DES MODALITÉS)")
    print("-" * 100)
    print(
        "Étape 1 - Variables retirées (non significatives / colinéaires) : "
        "veh_power, veh_value, veh_weight, veh_seats, veh_make, veh_type"
    )
    print(f"Étape 1 - Variables conservées : {', '.join(M_FINAL_FEATURES)}")
    print("          + driv_m_age_sq_centered, admi_risk_year (contrôle temporel), inter[driv_m_age:veh_age]")
    print("Étape 2 - Regroupement des modalités non significatives dans la référence :")
    for col, (base_lvl, kept) in merged.items():
        print(
            f"          {col:<22} : référence fusionnée = '{base_lvl}' (+ toutes les autres modalités) | "
            f"modalités distinctes = {sorted(kept)}"
        )
    print(
        f"Nombre de paramètres : M3_inter = {fitted_models['M3_inter'].diagnostics_summary()['n_params']} "
        f"-> M_final = {final_diag['n_params']}"
    )

    # 5. Diagnostics de surdispersion de Cameron-Trivedi et modalités de référence sur M_final
    ct_nb1 = final_diag["cameron_trivedi_nb1"]
    ct_nb2 = final_diag["cameron_trivedi_nb2"]

    print("\n" + "-" * 100)
    print("DIAGNOSTICS DE SURDISPERSION (CAMERON-TRIVEDI) ET MODALITÉS DE RÉFÉRENCE — M_final")
    print("-" * 100)
    print(f"Paramètre de dispersion de Pearson phi_P : {final_diag['phi_pearson']:.4f}")
    print(f"Pseudo-R2 de McFadden                    : {final_diag['pseudo_r2_mcfadden']:.5f}")
    print(
        f"Test Cameron-Trivedi NB1 (linéaire)      : alpha = {ct_nb1[0]:.5f}, "
        f"SE = {ct_nb1[1]:.5f}, t = {ct_nb1[2]:.3f}, p-value (unilatérale) = {ct_nb1[3]:.4e}"
    )
    print(
        f"Test Cameron-Trivedi NB2 (quadratique)   : alpha = {ct_nb2[0]:.5f}, "
        f"SE = {ct_nb2[1]:.5f}, t = {ct_nb2[2]:.3f}, p-value (unilatérale) = {ct_nb2[3]:.4e}"
    )
    print(f"Modalités de référence (base_levels)     : {final_diag['base_levels']}")

    # 6. Résidus de Pearson et de déviance du modèle final
    resid_table, resid_extra = _residuals_summary(final_model, train_ds)
    print("\n" + "-" * 100)
    print("RÉSIDUS DE PEARSON r_i^P ET DE DÉVIANCE r_i^D DU MODÈLE FINAL M_final")
    print("-" * 100)
    print(resid_table.to_string(float_format=lambda v: f"{v:,.4f}"))
    print(
        f"Statistique de Pearson X2 = sum (r_i^P)^2 = {resid_extra['pearson_chi2']:,.2f} "
        f"-> phi_P = X2 / (n - p) = {resid_extra['phi_pearson']:.4f}"
    )
    print(
        f"Déviance D = sum (r_i^D)^2 = {resid_extra['deviance']:,.2f} "
        f"-> D / (n - p) = {resid_extra['phi_deviance']:.4f} (n - p = {resid_extra['df_resid']:,.0f})"
    )
    print(
        "Lecture : pour des comptages rares, les résidus sont bimodaux (y = 0 vs y >= 1) ; "
        "on vérifie l'absence de structure résiduelle et la stabilité de la dispersion."
    )

    # 7. Tableau des relativités du modèle final M_final
    rel_df = final_model.relativity_table(use_quasipoisson=True)
    print("\n" + "-" * 100)
    print("TABLEAU DES RELATIVITÉS DU MODÈLE GLM FINAL RETENU (M_final - QUASI-POISSON)")
    print("-" * 100)
    print(rel_df.to_string(index=False, float_format=lambda v: f"{v:,.5f}"))
    print("=" * 100)


if __name__ == "__main__":
    main()