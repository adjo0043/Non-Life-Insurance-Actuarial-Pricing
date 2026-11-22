"""Modélise la fréquence corporelle (BI) par GLM hiérarchique, GAM (avec criblage forward) et ML régularisé.

Usage :
    python scripts/frequency/run_frequency_bi.py -i Data/sample_auto_ulb.csv -o outputs/frequence_bi

Sorties : comparaison_bi.csv, tests_emboites_bi.csv, criblage_forward_bi.csv,
fig_gam_bi_age.png, relativites_bi_retenu.csv, calibration_bi_oof.csv (et gam_bi_ext_spec.json si étendu).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.special  # noqa: E402
import scipy.stats  # noqa: E402

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
_FREQ_DIR = Path(__file__).resolve().parent
if str(_FREQ_DIR) not in sys.path:
    sys.path.insert(0, str(_FREQ_DIR))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.frequency._glm_fitting import compute_aicc  # noqa: E402
from actuarial_pricing.modeling.frequency.baseline import BaselineExposureFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.gam import PoissonGAMFrequencyModel, SmoothTerm  # noqa: E402
from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.random_forest import PoissonRandomForestFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import (  # noqa: E402
    build_cv_signature,
    cached_cross_validate_with_oof,
    resolve_oof_cache_dir,
    save_cached_oof_cv,
)
from actuarial_pricing.modeling.validation import (  # noqa: E402
    oof_calibration_table,
    oof_deviance_by_year,
    prepare_cv_folds,
)
from actuarial_pricing.preprocessing.transformers import UNSEEN_CATEGORY_TOKEN  # noqa: E402
from run_frequency_rf import RF_FEATURES, _transformers  # noqa: E402

BI_AGE_BINS: tuple[tuple[float, float, str], ...] = (
    (18.0, 30.0, "[18, 30)"),
    (30.0, 50.0, "[30, 50)"),
    (50.0, 60.0, "[50, 60)"),
    (60.0, 81.0, "[60, 81)"),
)

BELGIAN_REGION_GROUPS: dict[str, str] = {
    **{str(pc): "Bruxelles" for pc in range(10, 13)},
    **{str(pc): "Wallonie" for pc in (13, 14, *range(40, 80))},
    **{str(pc): "Flandre" for pc in (*range(15, 40), *range(80, 100))},
}

BI_FUEL_GROUPS: dict[str, str] = {
    "gasoil": "gasoil",
    "petrol": "petrol",
    "hybrid": "other",
    "electricity": "other",
    UNSEEN_CATEGORY_TOKEN: "other",
}


GLM_BI_NAMES: tuple[str, ...] = ("BI_1", "BI_2", "BI_3", "BI_4", "BI_2_year")
CHALLENGER_BI_NAMES: tuple[str, ...] = ("GAM_bi", "RF_bi", "GBM_bi", "NN_bi")
GAM_BI_BASE_FEATURES: tuple[str, ...] = ("driv_m_age", "geo_postcode_2digits")
FORWARD_BI_CANDIDATES: tuple[str, ...] = (
    "cont_seniority",
    "veh_age",
    "veh_weight",
    "veh_value",
    "veh_use",
    "veh_type",
    "driv_y_add_flg",
)
FORWARD_BI_MAX_STEPS: int = 3
GAM_BI_EXT_SPEC_FILENAME: str = "gam_bi_ext_spec.json"
FORWARD_COLUMNS: tuple[str, ...] = (
    "etape",
    "variable",
    "edf_total",
    "aic",
    "aicc",
    "bic",
    "delta_aic",
    "delta_bic",
    "delta_df_lin",
    "delta_dev_lin",
    "p_chi2_lin",
    "f_stat_qp_lin",
    "p_f_qp_lin",
    "dev_cv",
    "delta_cv",
    "plis_gagnes",
    "eligible",
    "retenue",
)


def build_gam_bi_model(extra_features: Sequence[str] = ()) -> PoissonGAMFrequencyModel:
    """Construit ``GAM_bi`` éventuellement étendu par des variables paramétriques additionnelles."""
    features = GAM_BI_BASE_FEATURES + tuple(extra_features)
    kept = {"veh_use": ("professional",)} if "veh_use" in features else None
    return PoissonGAMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        features=features,
        smooth_terms=(SmoothTerm("driv_m_age"),),
        category_groups={"geo_postcode_2digits": BELGIAN_REGION_GROUPS},
        kept_category_levels=kept,
        include_risk_year=False,
        include_quadratic_age=False,
    )


def _build_linear_bi_equivalent(extra_features: Sequence[str] = ()) -> PoissonGLMFrequencyModel:
    """Construit l'équivalent GLM linéaire de ``GAM_bi`` pour les tests F Quasi-Poisson emboîtés."""
    features = GAM_BI_BASE_FEATURES + tuple(extra_features)
    kept = {"veh_use": ("professional",)} if "veh_use" in features else None
    return PoissonGLMFrequencyModel(
        ModelingPhase.PHASE_3_GEOGRAPHIC,
        features=features,
        category_groups={"geo_postcode_2digits": BELGIAN_REGION_GROUPS},
        kept_category_levels=kept,
        include_risk_year=False,
        include_quadratic_age=False,
    )


def build_bi_models(seed: int = 42, outdir: str | Path | None = None) -> dict[str, Any]:
    """Construit les modèles BI candidats (et ``GAM_bi_ext`` si ``gam_bi_ext_spec.json`` est présent)."""
    p1 = ModelingPhase.PHASE_1_DRIVER_VEHICLE
    p3 = ModelingPhase.PHASE_3_GEOGRAPHIC
    models: dict[str, Any] = {
        "BI_0": BaselineExposureFrequencyModel(p1, include_risk_year=False),
        "BI_1": PoissonGLMFrequencyModel(
            p1,
            features=("driv_m_age",),
            include_risk_year=False,
            numeric_bins={"driv_m_age": BI_AGE_BINS},
        ),
        "BI_2": PoissonGLMFrequencyModel(
            p3,
            features=("driv_m_age", "geo_postcode_2digits"),
            include_risk_year=False,
            numeric_bins={"driv_m_age": BI_AGE_BINS},
            category_groups={"geo_postcode_2digits": BELGIAN_REGION_GROUPS},
        ),
        "BI_3": PoissonGLMFrequencyModel(
            p3,
            features=("driv_m_age", "geo_postcode_2digits", "veh_power"),
            include_risk_year=False,
            numeric_bins={"driv_m_age": BI_AGE_BINS},
            category_groups={"geo_postcode_2digits": BELGIAN_REGION_GROUPS},
        ),
        "BI_4": PoissonGLMFrequencyModel(
            p3,
            features=("driv_m_age", "geo_postcode_2digits", "veh_power", "veh_fuel"),
            include_risk_year=False,
            numeric_bins={"driv_m_age": BI_AGE_BINS},
            category_groups={"geo_postcode_2digits": BELGIAN_REGION_GROUPS, "veh_fuel": BI_FUEL_GROUPS},
        ),
        "BI_2_year": PoissonGLMFrequencyModel(
            p3,
            features=("driv_m_age", "geo_postcode_2digits"),
            include_risk_year=True,
            numeric_bins={"driv_m_age": BI_AGE_BINS},
            category_groups={"geo_postcode_2digits": BELGIAN_REGION_GROUPS},
        ),
        "GAM_bi": build_gam_bi_model(()),
        "RF_bi": PoissonRandomForestFrequencyModel(
            p3,
            features=RF_FEATURES,
            include_risk_year=False,
            n_estimators=500,
            max_features=3,
            min_samples_leaf=5000,
            compute_oob=True,
            random_state=seed,
        ),
        "GBM_bi": GBMFrequencyModel(
            p3,
            features=RF_FEATURES,
            include_risk_year=False,
            interaction_depth=1,
            min_child_samples=2500,
            learning_rate=0.005,
            n_estimators=2000,
            subsample=0.5,
            validation_fraction=0.2,
            n_iter_no_change=200,
            random_state=seed,
        ),
        "NN_bi": PoissonNeuralNetworkFrequencyModel(
            p3,
            features=RF_FEATURES,
            include_risk_year=False,
            hidden_layers=(4,),
            l2_penalty=1e-2,
            learning_rate=0.001,
            batch_size=5000,
            max_epochs=25,
            validation_fraction=None,
            n_networks=5,
            random_state=seed,
        ),
    }
    if outdir is not None:
        spec_path = Path(outdir) / GAM_BI_EXT_SPEC_FILENAME
        if spec_path.exists():
            payload = json.loads(spec_path.read_text(encoding="utf-8"))
            added = tuple(str(v) for v in payload.get("added_features", ()))
            if added:
                models["GAM_bi_ext"] = build_gam_bi_model(added)
    return models


bi_models = build_bi_models


def _cache_kwargs(name: str) -> dict[str, Any]:
    """Options de clé de cache spécifiques au modèle (compute_oob n'influe pas sur les prédictions)."""
    return {"ignore_hyperparams": frozenset({"compute_oob"})} if name == "RF_bi" else {}


def _model_diagnostics(
    fitted_model: Any,
    prepared_bi: PolicyDataset,
    y_bi: np.ndarray,
) -> dict[str, Any]:
    """Extrait les diagnostics en base homogènes pour GLM, GAM, Baseline et modèles ML."""
    if isinstance(fitted_model, BaselineExposureFrequencyModel):
        return _baseline_diagnostics(fitted_model, prepared_bi)
    if isinstance(fitted_model, PoissonGAMFrequencyModel):
        diag = fitted_model.diagnostics_summary()
        return {**diag, "n_params": float(diag["edf_total"])}
    if isinstance(fitted_model, PoissonGLMFrequencyModel):
        return fitted_model.diagnostics_summary()
    if isinstance(fitted_model, PoissonNeuralNetworkFrequencyModel):
        nn_diag = fitted_model.diagnostics_summary()
        n_obs = int(prepared_bi.size())
        m_nn = int(nn_diag["n_weights"])
        mu_nn = np.maximum(fitted_model.predict(prepared_bi), 1e-12)
        ll_nn = float(np.sum(y_bi * np.log(mu_nn) - mu_nn - scipy.special.gammaln(y_bi + 1.0)))
        aic_nn = float(2.0 * m_nn - 2.0 * ll_nn)
        return {
            **nn_diag,
            "n_params": float(m_nn),
            "deviance": float(nn_diag["train_mean_deviance"]) * n_obs,
            "aic": aic_nn,
            "aicc": compute_aicc(aic_nn, float(m_nn), float(n_obs)),
            "bic": float(math.log(max(n_obs, 1)) * m_nn - 2.0 * ll_nn),
            "phi_pearson": math.nan,
        }
    be = fitted_model._backend
    n_obs = int(prepared_bi.size())
    return {
        **be,
        "n_params": math.nan,
        "deviance": float(be["train_mean_deviance"]) * n_obs,
        "aic": math.nan,
        "aicc": math.nan,
        "bic": math.nan,
        "phi_pearson": math.nan,
    }


def _summary_row(
    name: str,
    cv: Any,
    diag: dict[str, Any],
    oof: np.ndarray,
    y_bi: np.ndarray,
) -> dict[str, Any]:
    """Construit une ligne homogène du tableau ``comparaison_bi.csv``."""
    return {
        "modele": name,
        "n_params": diag["n_params"],
        "deviance": float(diag["deviance"]),
        "aic": float(diag["aic"]) if diag["aic"] is not None else math.nan,
        "aicc": float(diag["aicc"]) if diag["aicc"] is not None else math.nan,
        "bic": float(diag["bic"]) if diag["bic"] is not None else math.nan,
        "phi_pearson": float(diag["phi_pearson"]) if diag["phi_pearson"] is not None else math.nan,
        "dev_cv": float(cv.mean_score),
        "dev_cv_sd": float(cv.std_score),
        "equilibre_oof": float(np.sum(y_bi) / np.sum(oof)),
        **{f"pli_{k + 1}": float(s) for k, s in enumerate(cv.fold_scores)},
    }


def _run_gam_bi_forward_screening(
    *,
    train_bi: PolicyDataset,
    prepared_bi: PolicyDataset,
    prepared_folds: Any,
    y_bi: np.ndarray,
    cache_dir: Path,
    base_fitted: PoissonGAMFrequencyModel,
    base_cv: Any,
    base_diag: dict[str, Any],
    base_oof: np.ndarray,
    base_fids: np.ndarray,
) -> tuple[pd.DataFrame, tuple[str, ...], dict[str, Any] | None]:
    """Criblage forward encadré au-dessus de ``GAM_bi`` sur 7 variables paramétriques candidates."""
    selected_vars: list[str] = []
    remaining = list(FORWARD_BI_CANDIDATES)
    current_fitted = base_fitted
    current_cv = base_cv
    current_diag = base_diag
    current_oof = base_oof
    current_fids = base_fids
    current_lin_fitted = _build_linear_bi_equivalent(()).fit(prepared_bi)
    current_model: PoissonGAMFrequencyModel | None = None

    all_rows: list[dict[str, Any]] = []

    for step in range(1, FORWARD_BI_MAX_STEPS + 1):
        if not remaining:
            break
        step_rows: list[dict[str, Any]] = []
        eligible_artifacts: dict[str, dict[str, Any]] = {}

        for var in remaining:
            cand_vars = tuple(selected_vars) + (var,)
            cand_model = build_gam_bi_model(cand_vars)
            cand_fitted = cand_model.fit(prepared_bi)
            cand_diag = _model_diagnostics(cand_fitted, prepared_bi, y_bi)
            cand_cv, cand_oof, cand_fids = cached_cross_validate_with_oof(
                cand_model,
                train_bi.copy(),
                cache_dir=cache_dir,
                model_key=f"GAM_bi_fwd_{'_'.join(cand_vars)}",
                n_splits=5,
                transformers=_transformers(),
                random_state=42,
                prepared_folds=prepared_folds,
            )
            cand_lin_fitted = _build_linear_bi_equivalent(cand_vars).fit(prepared_bi)
            lin_comp = current_lin_fitted.compare_nested(cand_lin_fitted)
            delta_df_lin = int(round(float(lin_comp["delta_df"])))
            if delta_df_lin <= 0:
                raise ValueError(f"Test emboîté linéaire invalide pour {var} : delta_df={delta_df_lin}")

            cand_cv_mean = float(cand_cv.mean_score)
            curr_cv_mean = float(current_cv.mean_score)
            delta_cv = cand_cv_mean - curr_cv_mean
            plis_gagnes = sum(
                1 for s_cand, s_curr in zip(cand_cv.fold_scores, current_cv.fold_scores)
                if float(s_cand) < float(s_curr)
            )
            delta_aic = float(cand_diag["aic"]) - float(current_diag["aic"])
            delta_bic = float(cand_diag["bic"]) - float(current_diag["bic"])
            p_f_qp = float(lin_comp["f_p_value_qp"])
            eligible = bool(
                (cand_cv_mean < curr_cv_mean)
                and (plis_gagnes >= 3)
                and (delta_aic < 0.0)
                and (p_f_qp < 0.05)
            )

            step_rows.append(
                {
                    "etape": step,
                    "variable": var,
                    "edf_total": float(cand_diag["edf_total"]),
                    "aic": float(cand_diag["aic"]),
                    "aicc": float(cand_diag["aicc"]),
                    "bic": float(cand_diag["bic"]),
                    "delta_aic": delta_aic,
                    "delta_bic": delta_bic,
                    "delta_df_lin": delta_df_lin,
                    "delta_dev_lin": float(lin_comp["delta_deviance"]),
                    "p_chi2_lin": float(lin_comp["chi2_p_value"]),
                    "f_stat_qp_lin": float(lin_comp["f_stat_qp"]),
                    "p_f_qp_lin": p_f_qp,
                    "dev_cv": cand_cv_mean,
                    "delta_cv": delta_cv,
                    "plis_gagnes": int(plis_gagnes),
                    "eligible": eligible,
                    "retenue": False,
                }
            )
            if eligible:
                eligible_artifacts[var] = {
                    "model": cand_model,
                    "fitted": cand_fitted,
                    "cv": cand_cv,
                    "diag": cand_diag,
                    "oof": cand_oof,
                    "fids": cand_fids,
                    "lin_fitted": cand_lin_fitted,
                }
            gc.collect()

        eligible_rows = [row for row in step_rows if row["eligible"]]
        if not eligible_rows:
            all_rows.extend(step_rows)
            break

        best_row = min(eligible_rows, key=lambda row: (float(row["dev_cv"]), float(row["aic"])))
        best_var = str(best_row["variable"])
        best_row["retenue"] = True
        all_rows.extend(step_rows)

        chosen = eligible_artifacts[best_var]
        selected_vars.append(best_var)
        remaining.remove(best_var)
        current_model = chosen["model"]
        current_fitted = chosen["fitted"]
        current_cv = chosen["cv"]
        current_diag = chosen["diag"]
        current_oof = chosen["oof"]
        current_fids = chosen["fids"]
        current_lin_fitted = chosen["lin_fitted"]
        eligible_artifacts.clear()
        gc.collect()

    screening_df = pd.DataFrame(all_rows, columns=FORWARD_COLUMNS)
    if not selected_vars or current_model is None:
        return screening_df, (), None

    ext_bundle = {
        "model": current_model,
        "fitted": current_fitted,
        "cv": current_cv,
        "diag": current_diag,
        "oof": current_oof,
        "fids": current_fids,
    }
    return screening_df, tuple(selected_vars), ext_bundle


def _select_bi_champion(
    cv_by_name: dict[str, Any],
    diag_by_name: dict[str, dict[str, Any]],
) -> tuple[str, str, dict[str, int]]:
    """Sélectionne le champion BI en deux étages (GLM par AIC/AICC puis confrontation multi-familles)."""
    b0_cv = float(cv_by_name["BI_0"].mean_score)
    eligible_glms = [name for name in GLM_BI_NAMES if float(cv_by_name[name].mean_score) < b0_cv]
    if eligible_glms:
        glm_champion = min(
            eligible_glms,
            key=lambda name: (
                round(float(diag_by_name[name]["aicc"]), 8),
                round(float(diag_by_name[name]["aic"]), 8),
                float(cv_by_name[name].mean_score),
            ),
        )
    else:
        glm_champion = "BI_0"

    glm_folds = tuple(float(score) for score in cv_by_name[glm_champion].fold_scores)
    plis_vs_glm = {
        name: sum(1 for s_cand, s_glm in zip(cv_by_name[name].fold_scores, glm_folds) if float(s_cand) < s_glm)
        for name in cv_by_name
    }

    glm_cv = float(cv_by_name[glm_champion].mean_score)
    glm_aic = float(diag_by_name[glm_champion]["aic"])
    challengers = CHALLENGER_BI_NAMES + (("GAM_bi_ext",) if "GAM_bi_ext" in cv_by_name else ())
    qualifying: list[str] = []
    for name in challengers:
        if float(cv_by_name[name].mean_score) >= glm_cv:
            continue
        if plis_vs_glm[name] < 3:
            continue
        if name in ("GAM_bi", "GAM_bi_ext") and float(diag_by_name[name]["aic"]) > glm_aic:
            continue
        qualifying.append(name)

    if qualifying:
        final_champion = min(
            qualifying,
            key=lambda name: (
                float(cv_by_name[name].mean_score),
                float(diag_by_name[name]["aic"]) if not math.isnan(float(diag_by_name[name]["aic"])) else math.inf,
            ),
        )
    else:
        final_champion = glm_champion
    return glm_champion, final_champion, plis_vs_glm


def _plot_gam_bi_age(
    gam_bi: PoissonGAMFrequencyModel,
    bi2: PoissonGLMFrequencyModel,
    prepared_bi: PolicyDataset,
    path: str,
) -> None:
    """Compare la spline s(driv_m_age) de GAM_bi aux 4 tranches d'âge du GLM BI_2."""
    eff = gam_bi.smooth_effect("s(driv_m_age)", reference=40.0)
    edf_nl = float(gam_bi.smooth_summary().set_index("term").loc["s(driv_m_age)", "edf_nonlinear"])

    bi2_diag = bi2.diagnostics_summary()
    base_lvl = str(bi2_diag["base_levels"]["driv_m_age"])
    rel_tbl = bi2.relativity_table(use_quasipoisson=True).set_index("term")
    bins = bi2.numeric_bins["driv_m_age"]
    bin_rels = [
        1.0 if lbl == base_lvl else float(rel_tbl.loc[f"driv_m_age[T.{lbl}]", "relativity"])
        for _, _, lbl in bins
    ]
    ref_bin_rel = next(
        (rel for (lo, hi, _), rel in zip(bins, bin_rels) if lo <= 40.0 < hi),
        1.0,
    )
    bin_rels = [rel / ref_bin_rel for rel in bin_rels]

    x_min, x_max = float(eff["x"].min()), float(eff["x"].max())
    step_x: list[float] = []
    step_y: list[float] = []
    for (lo, hi, _), rel in zip(bins, bin_rels):
        lo_c = max(float(lo), x_min)
        hi_c = min(float(hi), x_max)
        if hi_c <= lo_c:
            continue
        step_x.append(lo_c)
        step_y.append(rel)
    if step_x:
        step_x.append(min(float(bins[-1][1]), x_max))
        step_y.append(step_y[-1])

    ages = prepared_bi.column_array("driv_m_age")
    expo = prepared_bi.column_array("admi_risk_exposure")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax2 = ax.twinx()
    ax2.hist(ages, bins=np.arange(ages.min() - 0.5, ages.max() + 1.5), weights=expo, color="#56B4E9", alpha=0.22)
    ax2.set_yticks([])
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)

    ax.fill_between(
        eff["x"],
        eff["relativity_lower"],
        eff["relativity_upper"],
        color="#0072B2",
        alpha=0.18,
        label="IC 95 % (Quasi-Poisson)",
    )
    ax.plot(eff["x"], eff["relativity"], color="#0072B2", lw=2.0, label="GAM_bi : spline s(driv_m_age)")
    if step_x:
        ax.step(step_x, step_y, where="post", color="#D55E00", ls="--", lw=1.8, label="GLM BI_2 : 4 tranches d'âge")
    ax.axhline(1.0, color="#222222", lw=0.8)
    ax.axvline(40.0, color="#7F7F7F", lw=0.8, ls=":")
    ax.set_xlabel("Âge du conducteur principal (driv_m_age, années)")
    ax.set_ylabel("Relativité de fréquence BI (réf. 40 ans)")
    ax.set_title(f"Effet âge BI : GAM_bi vs GLM BI_2 (edf non linéaire = {edf_nl:.2f})", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _ml_summary_table(
    champion_name: str,
    cv: Any,
    diag: dict[str, Any],
    equilibre_oof: float,
    plis_vs_glm: int,
) -> pd.DataFrame:
    """Table de synthèse exportée dans relativites_bi_retenu.csv lorsqu'un modèle ML est retenu."""
    metrics = [
        ("modele", champion_name),
        ("dev_cv", float(cv.mean_score)),
        ("dev_cv_sd", float(cv.std_score)),
        ("plis_vs_glm", int(plis_vs_glm)),
        ("equilibre_oof", float(equilibre_oof)),
        ("deviance_train", float(diag["deviance"])),
    ]
    for key in ("oob_mean_deviance", "best_iteration", "n_weights", "aic", "aicc", "bic", "balance_factor"):
        if key in diag and diag[key] is not None and not (isinstance(diag[key], float) and math.isnan(diag[key])):
            metrics.append((key, diag[key]))
    return pd.DataFrame(metrics, columns=["indicateur", "valeur"])


def _baseline_diagnostics(
    fitted_b0: BaselineExposureFrequencyModel,
    dataset: PolicyDataset,
) -> dict[str, float]:
    """Calcule les statistiques en échantillon du modèle nul homogène BI_0."""
    y = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    mu_0 = np.maximum(fitted_b0.predict(dataset), 1e-12)
    n = int(y.size)
    p = 1
    pos = y > 0.0
    terms = np.zeros_like(mu_0)
    terms[pos] = y[pos] * np.log(y[pos] / mu_0[pos])
    deviance = float(max(0.0, 2.0 * np.sum(terms - (y - mu_0))))
    ll = float(np.sum(y * np.log(mu_0) - mu_0 - scipy.special.gammaln(y + 1.0)))
    aic = float(-2.0 * ll + 2.0 * p)
    aicc = compute_aicc(aic, float(p), float(n))
    bic = float(-2.0 * ll + p * math.log(max(n, 1)))
    phi_p = float(np.sum(((y - mu_0) ** 2) / mu_0) / max(n - p, 1))
    return {
        "n_params": float(p),
        "df_model": 0.0,
        "df_resid": float(max(n - p, 1)),
        "deviance": deviance,
        "aic": aic,
        "aicc": aicc,
        "bic": bic,
        "phi_pearson": phi_p,
    }


def _compare_baseline_to_glm(
    b0_diag: dict[str, float],
    glm_fitted: PoissonGLMFrequencyModel,
) -> dict[str, float]:
    """Compare BI_0 au premier GLM BI_1 par test de déviance Chi2 et Fisher Quasi-Poisson."""
    g_diag = glm_fitted.diagnostics_summary()
    delta_df = float(g_diag["df_model"] - b0_diag["df_model"])
    delta_dev = float(b0_diag["deviance"] - g_diag["deviance"])
    chi2_p = float(scipy.stats.chi2.sf(delta_dev, df=delta_df)) if delta_df > 0 and delta_dev > 0 else 1.0
    phi_1 = max(float(g_diag["phi_pearson"]), 1e-12)
    df_resid_1 = max(float(g_diag["df_resid"]), 1.0)
    f_stat = float((max(delta_dev, 0.0) / max(delta_df, 1.0)) / phi_1)
    f_p = float(scipy.stats.f.sf(f_stat, dfn=max(delta_df, 1.0), dfd=df_resid_1)) if f_stat > 0.0 else 1.0
    return {
        "delta_df": delta_df,
        "delta_deviance": delta_dev,
        "chi2_p_value": chi2_p,
        "f_stat_qp": f_stat,
        "f_p_value_qp": f_p,
        "delta_aic": float(g_diag["aic"] - b0_diag["aic"]),
        "delta_bic": float(g_diag["bic"] - b0_diag["bic"]),
    }


def _baseline_relativity_table(
    fitted_b0: BaselineExposureFrequencyModel,
    b0_diag: dict[str, float],
    dataset: PolicyDataset,
) -> pd.DataFrame:
    """Table des coefficients à 1 ligne lorsque BI_0 est retenu."""
    total_claims = max(float(np.sum(dataset.column_array("claim_number"))), 1e-12)
    beta_0 = math.log(fitted_b0.lambda_bar)
    se_p = math.sqrt(1.0 / total_claims)
    se_qp = se_p * math.sqrt(max(float(b0_diag["phi_pearson"]), 1e-12))
    z_crit = float(scipy.stats.t.ppf(0.975, df=float(b0_diag["df_resid"])))
    t_qp = beta_0 / se_qp
    return pd.DataFrame(
        [
            {
                "term": "Intercept",
                "coef": beta_0,
                "relativity": fitted_b0.lambda_bar,
                "ci_95_low": math.exp(beta_0 - z_crit * se_qp),
                "ci_95_high": math.exp(beta_0 + z_crit * se_qp),
                "std_err_poisson": se_p,
                "p_value_poisson": float(2.0 * scipy.stats.norm.sf(abs(beta_0 / se_p))),
                "std_err_qp": se_qp,
                "p_value_qp": float(2.0 * scipy.stats.t.sf(abs(t_qp), df=float(b0_diag["df_resid"]))),
            }
        ]
    )


def main() -> None:
    """Évalue les modèles BI en validation croisée 5 plis, réalise les tests emboîtés et exporte les sorties."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/frequence_bi")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    train_md, _ = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    train_bi = train_md.for_peril("bi")

    prepared_bi = train_bi.copy()
    for tr in _transformers():
        prepared_bi = tr.fit(prepared_bi).transform_dataset(prepared_bi)
    prepared_folds = prepare_cv_folds(
        train_bi,
        n_splits=5,
        transformers=_transformers(),
        strategy="stratified_kfold",
        random_state=42,
    )
    cache_dir = resolve_oof_cache_dir(args.outdir)

    y_bi = np.asarray(train_bi.column_array("claim_number"), dtype=np.float64)
    expo_bi = np.asarray(train_bi.column_array("admi_risk_exposure"), dtype=np.float64)
    print(
        f"Portefeuille BI (train) : {train_bi.size():,} polices | "
        f"{int(np.sum(y_bi))} sinistres | exposition = {np.sum(expo_bi):,.2f} AP | "
        f"fréquence = {100.0 * np.sum(y_bi) / np.sum(expo_bi):.4f} %",
        flush=True,
    )

    specs = build_bi_models(args.seed)
    fitted: dict[str, Any] = {}
    diag_by_name: dict[str, dict[str, Any]] = {}
    cv_by_name: dict[str, Any] = {}
    oof_by_name: dict[str, np.ndarray] = {}
    fids_by_name: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for name, model in specs.items():
        fitted[name] = model.fit(prepared_bi)
        cv, oof, fids = cached_cross_validate_with_oof(
            model,
            train_bi.copy(),
            cache_dir=cache_dir,
            model_key=name,
            n_splits=5,
            transformers=_transformers(),
            random_state=42,
            prepared_folds=prepared_folds,
            **_cache_kwargs(name),
        )
        cv_by_name[name] = cv
        oof_by_name[name] = oof
        fids_by_name[name] = fids

        diag = _model_diagnostics(fitted[name], prepared_bi, y_bi)
        diag_by_name[name] = diag
        rows.append(_summary_row(name, cv, diag, oof, y_bi))
        gc.collect()

    screening_df, selected_vars, ext_bundle = _run_gam_bi_forward_screening(
        train_bi=train_bi,
        prepared_bi=prepared_bi,
        prepared_folds=prepared_folds,
        y_bi=y_bi,
        cache_dir=cache_dir,
        base_fitted=fitted["GAM_bi"],
        base_cv=cv_by_name["GAM_bi"],
        base_diag=diag_by_name["GAM_bi"],
        base_oof=oof_by_name["GAM_bi"],
        base_fids=fids_by_name["GAM_bi"],
    )
    screening_df.to_csv(os.path.join(args.outdir, "criblage_forward_bi.csv"), sep=";", index=False, encoding="utf-8")
    print("\nCriblage forward encadré au-dessus de GAM_bi :")
    print(screening_df.round(6).to_string(index=False))

    spec_path = Path(args.outdir) / GAM_BI_EXT_SPEC_FILENAME
    if selected_vars and ext_bundle is not None:
        ext_model = ext_bundle["model"]
        payload = {
            "base_features": list(GAM_BI_BASE_FEATURES),
            "added_features": list(selected_vars),
            "features": list(ext_model.features),
            "kept_category_levels": {k: list(v) for k, v in (ext_model.kept_category_levels or {}).items()},
        }
        spec_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        specs["GAM_bi_ext"] = ext_model
        fitted["GAM_bi_ext"] = ext_bundle["fitted"]
        diag_by_name["GAM_bi_ext"] = ext_bundle["diag"]
        cv_by_name["GAM_bi_ext"] = ext_bundle["cv"]
        oof_by_name["GAM_bi_ext"] = ext_bundle["oof"]
        fids_by_name["GAM_bi_ext"] = ext_bundle["fids"]
        rows.append(_summary_row("GAM_bi_ext", ext_bundle["cv"], ext_bundle["diag"], ext_bundle["oof"], y_bi))
        print(f"Variable(s) retenue(s) par le criblage forward : {', '.join(selected_vars)} -> GAM_bi_ext")
    else:
        spec_path.unlink(missing_ok=True)
        print("Aucune variable candidate n'a passé les 4 critères du criblage forward : GAM_bi est conservé tel quel.")

    glm_champion, champion_name, plis_vs_glm = _select_bi_champion(cv_by_name, diag_by_name)
    for row in rows:
        row["plis_vs_glm"] = int(plis_vs_glm[row["modele"]])
        row["retenu"] = bool(row["modele"] == champion_name)

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(os.path.join(args.outdir, "comparaison_bi.csv"), sep=";", index=False, encoding="utf-8")
    print("\nComparaison des modèles BI :")
    print(comp_df.round(6).to_string(index=False))

    nested_pairs = [
        ("BI_0", "BI_1"),
        ("BI_1", "BI_2"),
        ("BI_2", "BI_3"),
        ("BI_3", "BI_4"),
        ("BI_2", "BI_2_year"),
    ]
    nested_rows: list[dict[str, Any]] = []
    for small_name, large_name in nested_pairs:
        if small_name == "BI_0":
            comp = _compare_baseline_to_glm(diag_by_name["BI_0"], fitted[large_name])
        else:
            comp = fitted[small_name].compare_nested(fitted[large_name])
        nested_rows.append(
            {
                "comparaison": f"{small_name} -> {large_name}",
                "delta_df": int(round(comp["delta_df"])),
                "delta_deviance": float(comp["delta_deviance"]),
                "chi2_p_value": float(comp["chi2_p_value"]),
                "f_stat_qp": float(comp["f_stat_qp"]),
                "f_p_value_qp": float(comp["f_p_value_qp"]),
                "delta_aic": float(comp["delta_aic"]),
                "delta_aicc": float(diag_by_name[large_name]["aicc"] - diag_by_name[small_name]["aicc"]),
                "delta_bic": float(comp["delta_bic"]),
                "delta_cv": float(cv_by_name[large_name].mean_score - cv_by_name[small_name].mean_score),
            }
        )
    nested_df = pd.DataFrame(nested_rows)
    nested_df.to_csv(os.path.join(args.outdir, "tests_emboites_bi.csv"), sep=";", index=False, encoding="utf-8")
    print("\nTests emboîtés BI (Poisson Chi2 & Quasi-Poisson Fisher) :")
    print(nested_df.to_string(index=False, float_format=lambda v: f"{v:,.5g}"))

    print(
        f"\nÉtage 1 (champion GLM minimisant AIC/AICC parmi les modèles battant BI_0) : {glm_champion} "
        f"(AIC = {diag_by_name[glm_champion]['aic']:.2f}, "
        f"AICC = {diag_by_name[glm_champion]['aicc']:.2f}, "
        f"dev_cv = {cv_by_name[glm_champion].mean_score:.6f})"
    )
    print(
        f"Étage 2 (champion BI final après confrontation multi-familles) : {champion_name} "
        f"(dev_cv = {cv_by_name[champion_name].mean_score:.6f}, plis_vs_glm = {plis_vs_glm[champion_name]}/5)"
    )

    if "GAM_bi" in fitted and "BI_2" in fitted:
        _plot_gam_bi_age(
            fitted["GAM_bi"],
            fitted["BI_2"],
            prepared_bi,
            os.path.join(args.outdir, "fig_gam_bi_age.png"),
        )

    if isinstance(fitted[champion_name], BaselineExposureFrequencyModel):
        rel_df = _baseline_relativity_table(fitted[champion_name], diag_by_name[champion_name], prepared_bi)
        print("\nRelativités Quasi-Poisson du modèle BI retenu :")
    elif isinstance(fitted[champion_name], (PoissonGLMFrequencyModel, PoissonGAMFrequencyModel)):
        rel_df = fitted[champion_name].relativity_table(use_quasipoisson=True)
        print("\nRelativités Quasi-Poisson du modèle BI retenu :")
    else:
        equilibre_champ = float(np.sum(y_bi) / np.sum(oof_by_name[champion_name]))
        rel_df = _ml_summary_table(
            champion_name,
            cv_by_name[champion_name],
            diag_by_name[champion_name],
            equilibre_champ,
            plis_vs_glm[champion_name],
        )
        print(f"\nSynthèse du modèle BI ML retenu ({champion_name}) :")
    rel_df.to_csv(os.path.join(args.outdir, "relativites_bi_retenu.csv"), sep=";", index=False, encoding="utf-8")
    print(rel_df.round(5).to_string(index=False))

    cal_df = oof_calibration_table(train_bi, oof_by_name[champion_name], n_bins=5)
    cal_df.to_csv(os.path.join(args.outdir, "calibration_bi_oof.csv"), sep=";", index=False, encoding="utf-8")
    print("\nCalibration hors pli (OOF, 5 classes) du modèle BI retenu :")
    print(cal_df.round(6).to_string(index=False))

    by_year = oof_deviance_by_year(train_bi, oof_by_name[champion_name])
    print("Déviance OOF BI par exercice : " + " | ".join(f"{yr}: {dev:.6f}" for yr, dev in by_year.items()))

    champ_sig = build_cv_signature(
        train_bi.copy(),
        specs[champion_name],
        _transformers(),
        n_splits=5,
        random_state=42,
        **_cache_kwargs(champion_name),
    )
    save_cached_oof_cv(
        cache_dir,
        "BI_champion",
        champ_sig,
        cv_by_name[champion_name],
        oof_predictions=oof_by_name[champion_name],
        fold_ids=fids_by_name[champion_name],
    )
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
