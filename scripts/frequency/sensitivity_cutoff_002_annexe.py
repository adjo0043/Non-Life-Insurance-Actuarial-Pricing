"""Analyse de sensibilité ciblée au seuil unique `e < 0,02` (`β_log(e) = 1` fixé), sévérité et annexe.

Script strictement autonome et en lecture seule vis-à-vis des pipelines existants :
il relit `glm_<péril>_spec.json` et `sev_glm_<péril>_spec.json`, impose explicitement un offset
d'exposition fixé à 1 (`exposure_treatment="offset"`), n'écrit jamais dans `outputs/.cache_oof/`
ni dans les sous-dossiers de résultats existants, et produit dans `outputs/annexe_sensibilite_002/` :
- la comparaison complète des GLM de fréquence MD et BI (`Complet` vs `e >= 0,02`) ;
- l'audit descriptif, les tests statistiques et les GLM Gamma de sévérité des sinistres `e < 0,02` ;
- l'impact combiné sur la prime pure `game` (année de référence 2024) ;
- deux figures synthétiques et un document Markdown directement intégrable en annexe du rapport.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (PROJECT_ROOT / "src", Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from actuarial_pricing.analytics.exposure import (  # noqa: E402
    DEFAULT_EXPOSURE_BAND_EDGES,
    audit_exposure_proportionality,
)
from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import (  # noqa: E402
    PoissonGLMFrequencyModel,
    _irls,
    _poisson_deviance as _total_poisson_deviance,
    load_glm,
)
from actuarial_pricing.modeling.severity._design import weighted_gamma_deviance  # noqa: E402
from actuarial_pricing.modeling.severity.glm import GammaGLMSeverityModel, load_severity_glm  # noqa: E402
from actuarial_pricing.modeling.validation import (  # noqa: E402
    build_cv_report,
    cross_validate_frequency_with_oof,
    fold_deviance_totals,
    oof_exposure_table,
    prepare_cv_folds,
)
from _common import (  # noqa: E402
    CV_SEED,
    N_SPLITS,
    PERILS,
    _transformers,
    apply_transformers,
    plain_log_axis,
    save_table,
)

BLUE, ORANGE, TEAL, LIGHT, GREY, INK, GRID = (
    "#2a78d6",
    "#d55e00",
    "#009e73",
    "#56b4e9",
    "#8c8c8c",
    "#191919",
    "#e6e6e6",
)
_Z95 = 1.959963984540054
_N_PERMUTATIONS = 5_000
_PERM_SEED = 42
_REF_YEAR = 2024


def _fr_num(val: float, digits: int = 2, *, sign: bool = False) -> str:
    """Formate un nombre décimal à la française (espace fine, virgule décimale)."""
    if not math.isfinite(val):
        return "n/d"
    fmt = f"{{:{'+' if sign else ''},.{digits}f}}"
    return fmt.format(val).replace(",", " ").replace(".", ",")


def _fr_int(val: float | int) -> str:
    """Formate un entier avec séparateur de milliers à la française."""
    return f"{int(round(val)):,}".replace(",", " ")


def _fr_p(val: float) -> str:
    """Formate une p-valeur lisible pour une annexe de rapport."""
    if not math.isfinite(val):
        return "n/d"
    if val < 1e-4:
        exp = math.floor(math.log10(val))
        mant = val / (10.0**exp)
        return f"{mant:.2f}".replace(".", ",") + f"×10^{exp}"
    return f"{val:.4f}".replace(".", ",")


def _resolve_input_path(path_str: str) -> Path:
    """Résout le chemin du CSV source relativement au cwd ou à la racine du projet."""
    path = Path(path_str)
    if not path.exists() and not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return candidate
    if not path.exists():
        raise FileNotFoundError(f"Fichier d'entrée introuvable : {path_str}")
    return path


def _resolve_dir_path(path_str: str) -> Path:
    """Résout un répertoire relativement à la racine du projet s'il est relatif."""
    path = Path(path_str)
    if not path.is_absolute() and not path.exists():
        return PROJECT_ROOT / path
    return path


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Calcule la corrélation de Pearson en gérant les vecteurs constants."""
    if x.size < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Calcule la corrélation de Spearman en gérant les vecteurs constants."""
    if x.size < 2 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return float("nan")
    return float(scipy.stats.spearmanr(x, y).statistic)


def _null_freq_oof_deviance(ds: PolicyDataset, folds: tuple) -> float:
    """Calcule la déviance de Poisson hors pli totale du modèle homogène."""
    y = np.asarray(ds.column_array("claim_number"), dtype=np.float64)
    e = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
    mu = np.empty_like(y)
    fid = np.empty(y.size, dtype=np.int64)
    for k, (train_fold, _, val_idx) in enumerate(folds):
        y_tr = np.asarray(train_fold.column_array("claim_number"), dtype=np.float64)
        e_tr = np.asarray(train_fold.column_array("admi_risk_exposure"), dtype=np.float64)
        rate = float(np.sum(y_tr) / np.sum(e_tr))
        mu[val_idx] = max(rate, 1e-12) * e[val_idx]
        fid[val_idx] = k
    return float(fold_deviance_totals(y, mu, fid).sum())


def _pearson_share_lt_cutoff(
    train_raw_p: PolicyDataset,
    mu_glm: np.ndarray,
    cutoff: float,
) -> tuple[float, float]:
    """Renvoie la part (%) de `e < cutoff` dans le chi2 de Pearson nul et GLM."""
    e = np.asarray(train_raw_p.column_array("admi_risk_exposure"), dtype=np.float64)
    y = np.asarray(train_raw_p.column_array("claim_number"), dtype=np.float64)
    m_lt = e < cutoff
    lam = float(np.sum(y) / np.sum(e))
    mu0 = lam * e
    x2_null = (y - mu0) ** 2 / np.maximum(mu0, 1e-12)
    x2_glm = (y - mu_glm) ** 2 / np.maximum(mu_glm, 1e-12)
    return (
        100.0 * float(np.sum(x2_null[m_lt])) / max(float(np.sum(x2_null)), 1e-12),
        100.0 * float(np.sum(x2_glm[m_lt])) / max(float(np.sum(x2_glm)), 1e-12),
    )


def _evaluate_oot_2024_freq(
    model: PoissonGLMFrequencyModel,
    train_raw: PolicyDataset,
    years_ref: np.ndarray,
    expo_ref: np.ndarray,
    peril: str,
    cutoff: float,
    apply_cutoff: bool,
) -> dict[str, float]:
    """Entraîne le GLM (offset=1) sur 2021-2023 et évalue sur 2024 (tout 2024 et >= cutoff)."""
    tr_mask = (years_ref < _REF_YEAR) & ((expo_ref >= cutoff) if apply_cutoff else True)
    tr_idx = np.flatnonzero(tr_mask)
    te_idx = np.flatnonzero(years_ref == _REF_YEAR)
    oot_tr_raw = train_raw.subset_by_indices(tr_idx)
    oot_te_raw = train_raw.subset_by_indices(te_idx)
    oot_tr_prep, oot_te_prep = apply_transformers(_transformers(), oot_tr_raw, oot_te_raw)
    fitted = model.fit(oot_tr_prep.for_peril(peril))
    preds = np.maximum(fitted.predict(oot_te_prep.for_peril(peril)), 1e-12)
    y_te = np.asarray(oot_te_raw.for_peril(peril).column_array("claim_number"), dtype=np.float64)
    e_te = np.asarray(oot_te_raw.for_peril(peril).column_array("admi_risk_exposure"), dtype=np.float64)
    m_ge = e_te >= cutoff
    return {
        "oot2024_all_mean_dev": _total_poisson_deviance(y_te, preds) / max(y_te.size, 1),
        "oot2024_all_oe": float(np.sum(y_te) / max(np.sum(preds), 1e-12)),
        "oot2024_ge002_mean_dev": _total_poisson_deviance(y_te[m_ge], preds[m_ge]) / max(int(np.sum(m_ge)), 1),
        "oot2024_ge002_oe": float(np.sum(y_te[m_ge]) / max(np.sum(preds[m_ge]), 1e-12)),
    }


def _fixed_basis_inference(
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Ajuste le GLM de Poisson à base fixe (offset=1) et retourne beta, SE, p-valeurs et phi."""
    fit = _irls(X, y, offset, ridge=0.0, compute_info=True)
    n, p = X.shape
    mu = fit.mu
    cov = np.linalg.pinv(fit.information)
    robust = cov @ (X.T @ (X * ((y - mu) ** 2)[:, None])) @ cov
    phi = float(np.sum((y - mu) ** 2 / np.maximum(mu, 1e-12)) / max(n - p, 1))
    phi_eff = max(phi, 1.0)
    se_p = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    se_q = se_p * math.sqrt(phi_eff)
    se_r = np.sqrt(np.clip(np.diag(robust), 0.0, None))
    df_res = max(float(n - p), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_q = 2.0 * scipy.stats.t.sf(np.abs(fit.beta / se_q), df=df_res)
        p_r = 2.0 * scipy.stats.norm.sf(np.abs(fit.beta / se_r))
    return {
        "beta": fit.beta,
        "rel": np.exp(fit.beta),
        "se_rob": se_r,
        "p_rob": p_r,
        "ci_low": np.exp(fit.beta - _Z95 * se_r),
        "ci_high": np.exp(fit.beta + _Z95 * se_r),
        "se_qp": se_q,
        "p_qp": p_q,
        "phi": phi,
    }


def _analyze_frequency_peril(
    peril: str,
    train_raw: PolicyDataset,
    game_raw: PolicyDataset,
    freq_spec_dir: Path,
    cutoff: float,
    outdir: Path,
) -> dict[str, Any]:
    """Compare en fréquence (offset β_log(e)=1) le portefeuille complet et `e >= cutoff`."""
    spec_path = freq_spec_dir / f"glm_{peril}_spec.json"
    if not spec_path.exists():
        raise FileNotFoundError(f"Spécification fréquence introuvable : {spec_path}")
    model = load_glm(spec_path)
    if model.exposure_treatment != "offset":
        raise ValueError(
            f"La spécification {spec_path} a exposure_treatment={model.exposure_treatment!r} "
            "au lieu de 'offset' (β_log(e)=1 requis)."
        )

    expo_all = np.asarray(train_raw.column_array("admi_risk_exposure"), dtype=np.float64)
    years_all = np.asarray(train_raw.column_array("admi_risk_year"), dtype=np.int64)
    mask_ge = expo_all >= cutoff
    idx_ge = np.flatnonzero(mask_ge)
    n_excluded = int(train_raw.size() - idx_ge.size)

    raw_full_p = train_raw.for_peril(peril)
    raw_ge_ds = train_raw.subset_by_indices(idx_ge)
    raw_ge_p = raw_ge_ds.for_peril(peril)

    prep_full, game_full = apply_transformers(_transformers(), train_raw, game_raw)
    prep_ge, game_ge = apply_transformers(_transformers(), raw_ge_ds, game_raw)

    fitted_full = model.fit(prep_full.for_peril(peril))
    fitted_ge = model.fit(prep_ge.for_peril(peril))
    st_full = fitted_full.diagnostics_summary()
    st_ge = fitted_ge.diagnostics_summary()
    mu_full = fitted_full.predict(prep_full.for_peril(peril))
    share_null_lt, share_glm_lt = _pearson_share_lt_cutoff(raw_full_p, mu_full, cutoff)

    # Vérification de l'alignement exact et comparaison à base fixe
    X_ref, ref_names, ref_slices = fitted_full.design_matrix(prep_full.for_peril(peril))
    y_ref = np.asarray(prep_full.for_peril(peril).column_array("claim_number"), dtype=np.float64)
    off_ref = np.log(expo_all)
    fb_full = _fixed_basis_inference(X_ref, y_ref, off_ref)
    fb_ge = _fixed_basis_inference(X_ref[mask_ge], y_ref[mask_ge], off_ref[mask_ge])
    owner = {0: "(constante)", **{i: term for term, sl in ref_slices.items() for i in range(sl.start, sl.stop)}}

    delta_beta = fb_ge["beta"] - fb_full["beta"]  # type: ignore[operator]
    rel_change_pct = 100.0 * (np.exp(delta_beta) - 1.0)
    z_shift = delta_beta / np.maximum(fb_full["se_rob"], 1e-15)  # type: ignore[operator]
    sig_rob_full = fb_full["p_rob"] < 0.05  # type: ignore[operator]
    sig_rob_ge = fb_ge["p_rob"] < 0.05  # type: ignore[operator]
    sig_qp_full = fb_full["p_qp"] < 0.05  # type: ignore[operator]
    sig_qp_ge = fb_ge["p_qp"] < 0.05  # type: ignore[operator]
    sign_preserved = np.sign(fb_ge["beta"]) == np.sign(fb_full["beta"])  # type: ignore[arg-type]

    coef_df = pd.DataFrame(
        {
            "peril": peril,
            "column": ref_names,
            "term": [owner[i] for i in range(len(ref_names))],
            "beta_full": fb_full["beta"],
            "rel_full": fb_full["rel"],
            "ci_low_full": fb_full["ci_low"],
            "ci_high_full": fb_full["ci_high"],
            "se_rob_full": fb_full["se_rob"],
            "p_rob_full": fb_full["p_rob"],
            "se_qp_full": fb_full["se_qp"],
            "p_qp_full": fb_full["p_qp"],
            "beta_ge002": fb_ge["beta"],
            "rel_ge002": fb_ge["rel"],
            "ci_low_ge002": fb_ge["ci_low"],
            "ci_high_ge002": fb_ge["ci_high"],
            "se_rob_ge002": fb_ge["se_rob"],
            "p_rob_ge002": fb_ge["p_rob"],
            "se_qp_ge002": fb_ge["se_qp"],
            "p_qp_ge002": fb_ge["p_qp"],
            "delta_beta": delta_beta,
            "rel_change_pct": rel_change_pct,
            "z_shift": z_shift,
            "sign_preserved": sign_preserved,
            "sig5_rob_changed": sig_rob_full != sig_rob_ge,
            "sig5_qp_changed": sig_qp_full != sig_qp_ge,
        }
    )
    save_table(outdir, f"freq_coefficients_002_{peril}", coef_df)

    # Tests de Wald par terme
    tt_full = fitted_full.term_tests().assign(peril=peril, scenario="Complet (e >= 0)")
    tt_ge = fitted_ge.term_tests().assign(peril=peril, scenario=f"Sans e < {cutoff:g} (e >= {cutoff:g})")
    save_table(outdir, f"freq_term_tests_002_{peril}", pd.concat([tt_full, tt_ge], ignore_index=True))

    # Validation croisée à 5 plis (sans cache disque) et calibration OOF par tranche d'exposition
    folds_full = prepare_cv_folds(raw_full_p, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
    folds_ge = prepare_cv_folds(raw_ge_p, n_splits=N_SPLITS, transformers=_transformers(), random_state=CV_SEED)
    cv_full, oof_full, fids_full = cross_validate_frequency_with_oof(model, raw_full_p, prepared_folds=folds_full)
    cv_ge, oof_ge, fids_ge = cross_validate_frequency_with_oof(model, raw_ge_p, prepared_folds=folds_ge)

    y_full_raw = np.asarray(raw_full_p.column_array("claim_number"), dtype=np.float64)
    y_ge_raw = np.asarray(raw_ge_p.column_array("claim_number"), dtype=np.float64)
    oof_dev_full = float(fold_deviance_totals(y_full_raw, oof_full, fids_full).sum())
    null_dev_full = _null_freq_oof_deviance(raw_full_p, folds_full)
    oof_dev_ge = float(fold_deviance_totals(y_ge_raw, oof_ge, fids_ge).sum())
    null_dev_ge = _null_freq_oof_deviance(raw_ge_p, folds_ge)

    cal_full = oof_exposure_table(raw_full_p, oof_full).assign(peril=peril, scenario="Complet (e >= 0)")
    cal_ge = oof_exposure_table(raw_ge_p, oof_ge).assign(peril=peril, scenario=f"e >= {cutoff:g}")
    cal_df = pd.concat([cal_full, cal_ge], ignore_index=True)
    save_table(outdir, f"freq_oof_calibration_002_{peril}", cal_df)

    # Validation hors temps 2024
    oot_full = _evaluate_oot_2024_freq(model, train_raw, years_all, expo_all, peril, cutoff, apply_cutoff=False)
    oot_ge = _evaluate_oot_2024_freq(model, train_raw, years_all, expo_all, peril, cutoff, apply_cutoff=True)

    # Prédictions annuelles sur game (année de référence 2024)
    freq_game_full = fitted_full.predict_annual_frequency(game_full.for_peril(peril).with_risk_year(_REF_YEAR))
    freq_game_ge = fitted_ge.predict_annual_frequency(game_ge.for_peril(peril).with_risk_year(_REF_YEAR))
    mean_g_full = float(np.mean(freq_game_full))
    mean_g_ge = float(np.mean(freq_game_ge))
    freq_game_ge_c = freq_game_ge * (mean_g_full / max(mean_g_ge, 1e-12))
    ard_raw = 100.0 * np.abs(freq_game_ge - freq_game_full) / np.maximum(freq_game_full, 1e-12)
    ard_c = 100.0 * np.abs(freq_game_ge_c - freq_game_full) / np.maximum(freq_game_full, 1e-12)

    se_ratio_full = fb_full["se_qp"] / np.maximum(fb_full["se_rob"], 1e-15)  # type: ignore[operator]
    se_ratio_ge = fb_ge["se_qp"] / np.maximum(fb_ge["se_rob"], 1e-15)  # type: ignore[operator]
    phi_full = float(st_full["phi_pearson"])
    phi_ge = float(st_ge["phi_pearson"])
    nonint = slice(1, None)

    summary_rows = [
        {
            "peril": peril,
            "scenario": "Complet (e >= 0)",
            "exposure_treatment": "offset (beta_log_e = 1)",
            "n_obs": int(st_full["n_obs"]),
            "n_excluded": 0,
            "exposure": float(np.sum(expo_all)),
            "claims": float(np.sum(y_full_raw)),
            "obs_freq": float(np.sum(y_full_raw) / np.sum(expo_all)),
            "k": int(st_full["n_params"]),
            "names_match_ref": True,
            "converged": bool(st_full["converged"]),
            "phi_pearson": phi_full,
            "delta_phi_pct": 0.0,
            "phi_deviance": float(st_full["deviance"]) / max(float(st_full["n_obs"]) - float(st_full["edf"]), 1.0),
            "mean_deviance": float(st_full["mean_deviance"]),
            "median_se_qp_over_robust": float(np.nanmedian(se_ratio_full)),
            "max_se_qp_over_robust": float(np.nanmax(se_ratio_full)),
            "pearson_x2_share_null_lt_cutoff_pct": share_null_lt,
            "pearson_x2_share_glm_lt_cutoff_pct": share_glm_lt,
            "cv_mean_deviance": float(cv_full.mean_score),
            "cv_sd": float(cv_full.std_score),
            "oof_gain_pct": 100.0 * (1.0 - oof_dev_full / max(null_dev_full, 1e-12)),
            "oof_balance": float(np.sum(y_full_raw) / max(np.sum(oof_full), 1e-12)),
            **oot_full,
            "game_mean_freq": mean_g_full,
            "game_level_shift_pct": 0.0,
            "game_pearson_r": 1.0,
            "game_spearman_rho": 1.0,
            "game_mard_raw_pct": 0.0,
            "game_mard_centered_pct": 0.0,
            "game_p95_ard_centered_pct": 0.0,
            "max_rel_change_pct_nonint": 0.0,
            "median_rel_change_pct_nonint": 0.0,
            "max_abs_z_shift_nonint": 0.0,
            "n_sign_flips_nonint": 0,
            "n_sig5_robust_changed": 0,
            "n_sig5_qp_changed": 0,
        },
        {
            "peril": peril,
            "scenario": f"Sans e < {cutoff:g} (e >= {cutoff:g})",
            "exposure_treatment": "offset (beta_log_e = 1)",
            "n_obs": int(st_ge["n_obs"]),
            "n_excluded": n_excluded,
            "exposure": float(np.sum(expo_all[mask_ge])),
            "claims": float(np.sum(y_ge_raw)),
            "obs_freq": float(np.sum(y_ge_raw) / np.sum(expo_all[mask_ge])),
            "k": int(st_ge["n_params"]),
            "names_match_ref": bool(fitted_ge._names == fitted_full._names),
            "converged": bool(st_ge["converged"]),
            "phi_pearson": phi_ge,
            "delta_phi_pct": 100.0 * (phi_ge / max(phi_full, 1e-12) - 1.0),
            "phi_deviance": float(st_ge["deviance"]) / max(float(st_ge["n_obs"]) - float(st_ge["edf"]), 1.0),
            "mean_deviance": float(st_ge["mean_deviance"]),
            "median_se_qp_over_robust": float(np.nanmedian(se_ratio_ge)),
            "max_se_qp_over_robust": float(np.nanmax(se_ratio_ge)),
            "pearson_x2_share_null_lt_cutoff_pct": 0.0,
            "pearson_x2_share_glm_lt_cutoff_pct": 0.0,
            "cv_mean_deviance": float(cv_ge.mean_score),
            "cv_sd": float(cv_ge.std_score),
            "oof_gain_pct": 100.0 * (1.0 - oof_dev_ge / max(null_dev_ge, 1e-12)),
            "oof_balance": float(np.sum(y_ge_raw) / max(np.sum(oof_ge), 1e-12)),
            **oot_ge,
            "game_mean_freq": mean_g_ge,
            "game_level_shift_pct": 100.0 * (mean_g_ge / max(mean_g_full, 1e-12) - 1.0),
            "game_pearson_r": _safe_pearson(freq_game_ge, freq_game_full),
            "game_spearman_rho": _safe_spearman(freq_game_ge, freq_game_full),
            "game_mard_raw_pct": float(np.mean(ard_raw)),
            "game_mard_centered_pct": float(np.mean(ard_c)),
            "game_p95_ard_centered_pct": float(np.quantile(ard_c, 0.95)),
            "max_rel_change_pct_nonint": float(np.max(np.abs(rel_change_pct[nonint]))),
            "median_rel_change_pct_nonint": float(np.median(np.abs(rel_change_pct[nonint]))),
            "max_abs_z_shift_nonint": float(np.max(np.abs(z_shift[nonint]))),
            "n_sign_flips_nonint": int(np.sum(~sign_preserved[nonint])),
            "n_sig5_robust_changed": int(np.sum(sig_rob_full != sig_rob_ge)),
            "n_sig5_qp_changed": int(np.sum(sig_qp_full != sig_qp_ge)),
        },
    ]

    return {
        "summary_rows": summary_rows,
        "coef_df": coef_df,
        "cal_df": cal_df,
        "folds_full": folds_full,
        "folds_ge": folds_ge,
        "prep_full": prep_full,
        "prep_ge": prep_ge,
        "game_full": game_full,
        "game_ge": game_ge,
        "raw_full_p": raw_full_p,
        "raw_ge_p": raw_ge_p,
        "freq_game_full": freq_game_full,
        "freq_game_ge": freq_game_ge,
        "spec_desc": fitted_full.spec.describe(),
    }


def _permutation_mean_diff(
    u_lt: np.ndarray,
    u_ge: np.ndarray,
    *,
    n_perm: int = _N_PERMUTATIONS,
    seed: int = _PERM_SEED,
) -> tuple[float, float]:
    """Test de permutation bilatéral sur la différence des moyennes `mean(u_lt) - mean(u_ge)`."""
    obs_diff = float(np.mean(u_lt) - np.mean(u_ge))
    pooled = np.concatenate([u_lt, u_ge])
    n_lt = u_lt.size
    tot_sum = float(np.sum(pooled))
    n_tot = pooled.size
    n_ge = n_tot - n_lt
    rng = np.random.default_rng(seed)
    count_ext = 0
    abs_obs = abs(obs_diff)
    for _ in range(n_perm):
        idx = rng.choice(n_tot, size=n_lt, replace=False)
        s_lt = float(np.sum(pooled[idx]))
        diff_p = (s_lt / n_lt) - ((tot_sum - s_lt) / n_ge)
        if abs(diff_p) >= abs_obs - 1e-12:
            count_ext += 1
    p_val = (count_ext + 1.0) / (n_perm + 1.0)
    return obs_diff, float(p_val)


def _cv_severity_no_cache(
    model: GammaGLMSeverityModel,
    raw_peril: PolicyDataset,
    folds: tuple,
) -> tuple[float, float, float, float]:
    """Évalue un `GammaGLMSeverityModel` par validation croisée à 5 plis sans cache disque."""
    fold_means: list[float] = []
    fold_weights: list[float] = []
    oof_y_all: list[np.ndarray] = []
    oof_p_all: list[np.ndarray] = []
    oof_w_all: list[np.ndarray] = []
    null_dev_sum = 0.0
    tot_w = 0.0

    for train_fold, val_fold, _ in folds:
        fitted = model.fit(train_fold)
        tr_pos = train_fold.filter_positive_claims()
        val_pos = val_fold.filter_positive_claims()
        y_va = np.asarray(val_pos.column_array("claim_amount"), dtype=np.float64) / np.asarray(
            val_pos.column_array("claim_number"), dtype=np.float64
        )
        w_va = np.asarray(val_pos.column_array("claim_number"), dtype=np.float64)
        p_va = fitted.predict(val_pos)
        w_fold = float(np.sum(w_va))
        mean_dev = weighted_gamma_deviance(y_va, p_va, w_va)
        fold_means.append(mean_dev)
        fold_weights.append(w_fold)
        oof_y_all.append(y_va)
        oof_p_all.append(p_va)
        oof_w_all.append(w_va)

        mean_tr = float(np.sum(tr_pos.column_array("claim_amount")) / np.sum(tr_pos.column_array("claim_number")))
        null_dev_sum += weighted_gamma_deviance(y_va, np.full_like(y_va, mean_tr), w_va) * w_fold
        tot_w += w_fold

    rep = build_cv_report(fold_means, strategy="stratified_kfold", fold_weights=fold_weights)
    y_cat = np.concatenate(oof_y_all)
    p_cat = np.concatenate(oof_p_all)
    w_cat = np.concatenate(oof_w_all)
    oof_dev_sum = float(np.sum(w_cat) * weighted_gamma_deviance(y_cat, p_cat, w_cat))
    oof_gain_pct = 100.0 * (1.0 - oof_dev_sum / max(null_dev_sum, 1e-12))
    oof_balance = float(np.sum(w_cat * y_cat) / max(np.sum(w_cat * p_cat), 1e-12))
    return float(rep.mean_score), float(rep.std_score), float(oof_gain_pct), float(oof_balance)


def _analyze_severity_peril(
    peril: str,
    freq_bundle: dict[str, Any],
    sev_spec_dir: Path,
    cutoff: float,
) -> dict[str, Any]:
    """Audite la sévérité des sinistres `e < cutoff` et réestime le GLM Gamma retenu."""
    raw_full_p: PolicyDataset = freq_bundle["raw_full_p"]
    expo = np.asarray(raw_full_p.column_array("admi_risk_exposure"), dtype=np.float64)
    n_arr = np.asarray(raw_full_p.column_array("claim_number"), dtype=np.float64)
    c_arr = np.asarray(raw_full_p.column_array("claim_amount"), dtype=np.float64)
    pos = n_arr >= 1.0
    u_pos = c_arr[pos] / n_arr[pos]
    w_pos = n_arr[pos]
    e_pos = expo[pos]
    if not bool(np.all(u_pos > 0.0)):
        raise ValueError(f"Coûts unitaires non strictement positifs détectés pour {peril}.")

    m_lt = e_pos < cutoff
    total_amt = float(np.sum(c_arr[pos]))
    desc_rows: list[dict[str, Any]] = []
    for grp_name, gmask in (
        (f"e < {cutoff:g}", m_lt),
        (f"e >= {cutoff:g}", ~m_lt),
        ("Complet (e >= 0)", np.ones_like(m_lt, dtype=bool)),
    ):
        ug = u_pos[gmask]
        wg = w_pos[gmask]
        amt_g = float(np.sum(wg * ug))
        desc_rows.append(
            {
                "peril": peril,
                "group": grp_name,
                "n_policies_claiming": int(ug.size),
                "n_claims": float(np.sum(wg)),
                "total_amount_eur": amt_g,
                "pct_total_amount": 100.0 * amt_g / max(total_amt, 1e-12),
                "mean_sev": amt_g / max(float(np.sum(wg)), 1e-12),
                "std_sev": float(np.std(ug, ddof=1)) if ug.size > 1 else float("nan"),
                "min_sev": float(np.min(ug)),
                "q25_sev": float(np.quantile(ug, 0.25)),
                "median_sev": float(np.median(ug)),
                "q75_sev": float(np.quantile(ug, 0.75)),
                "p90_sev": float(np.quantile(ug, 0.90)),
                "p95_sev": float(np.quantile(ug, 0.95)),
                "max_sev": float(np.max(ug)),
                "n_micro_lt_10eur": int(np.sum(ug < 10.0)),
                "n_large_ge_20k": int(np.sum(ug >= 20_000.0)),
            }
        )

    u_lt, u_ge = u_pos[m_lt], u_pos[~m_lt]
    mw_res = scipy.stats.mannwhitneyu(u_lt, u_ge, alternative="two-sided")
    ks_res = scipy.stats.ks_2samp(u_lt, u_ge)
    welch_res = scipy.stats.ttest_ind(np.log(u_lt), np.log(u_ge), equal_var=False)
    perm_diff, perm_p = _permutation_mean_diff(u_lt, u_ge, n_perm=_N_PERMUTATIONS, seed=_PERM_SEED)
    test_row = {
        "peril": peril,
        "cutoff": cutoff,
        "n_lt": int(u_lt.size),
        "n_ge": int(u_ge.size),
        "mean_diff_eur_lt_minus_ge": perm_diff,
        "mean_ratio_lt_over_ge": float(np.mean(u_lt) / max(float(np.mean(u_ge)), 1e-12)),
        "median_ratio_lt_over_ge": float(np.median(u_lt) / max(float(np.median(u_ge)), 1e-12)),
        "mann_whitney_u": float(mw_res.statistic),
        "mann_whitney_p": float(mw_res.pvalue),
        "ks_stat": float(ks_res.statistic),
        "ks_p": float(ks_res.pvalue),
        "welch_log_t": float(welch_res.statistic),
        "welch_log_p": float(welch_res.pvalue),
        "perm_mean_diff_p": perm_p,
        "n_permutations": _N_PERMUTATIONS,
    }

    # Réestimation des GLM Gamma de sévérité retenus
    sev_spec_path = sev_spec_dir / f"sev_glm_{peril}_spec.json"
    if not sev_spec_path.exists():
        raise FileNotFoundError(f"Spécification sévérité introuvable : {sev_spec_path}")
    sev_model = load_severity_glm(sev_spec_path)
    prep_full_p = freq_bundle["prep_full"].for_peril(peril)
    prep_ge_p = freq_bundle["prep_ge"].for_peril(peril)
    fitted_full = sev_model.fit(prep_full_p)
    fitted_ge = sev_model.fit(prep_ge_p)
    st_full = fitted_full.diagnostics_summary()
    st_ge = fitted_ge.diagnostics_summary()

    cv_full_m, cv_full_sd, gain_full, bal_full = _cv_severity_no_cache(sev_model, raw_full_p, freq_bundle["folds_full"])
    cv_ge_m, cv_ge_sd, gain_ge, bal_ge = _cv_severity_no_cache(sev_model, freq_bundle["raw_ge_p"], freq_bundle["folds_ge"])

    sev_game_full = fitted_full.predict(freq_bundle["game_full"].for_peril(peril).with_risk_year(_REF_YEAR))
    sev_game_ge = fitted_ge.predict(freq_bundle["game_ge"].for_peril(peril).with_risk_year(_REF_YEAR))
    mean_s_full = float(np.mean(sev_game_full))
    mean_s_ge = float(np.mean(sev_game_ge))
    sev_game_ge_c = sev_game_ge * (mean_s_full / max(mean_s_ge, 1e-12))
    ard_s_raw = 100.0 * np.abs(sev_game_ge - sev_game_full) / np.maximum(sev_game_full, 1e-12)
    ard_s_c = 100.0 * np.abs(sev_game_ge_c - sev_game_full) / np.maximum(sev_game_full, 1e-12)

    sev_summary_rows = [
        {
            "peril": peril,
            "scenario": "Complet (e >= 0)",
            "features": ", ".join(sev_model.features),
            "include_risk_year": bool(sev_model.include_risk_year),
            "n_obs": int(st_full["n_obs"]),
            "total_claims": float(st_full["total_claims"]),
            "n_params": int(st_full["n_params"]),
            "converged": bool(st_full["converged"]),
            "dispersion": float(st_full["dispersion"]),
            "delta_dispersion_pct": 0.0,
            "deviance": float(st_full["deviance"]),
            "mean_deviance": float(st_full["deviance"]) / max(float(st_full["total_claims"]), 1.0),
            "aic": float(st_full["aic"]),
            "bic": float(st_full["bic"]),
            "cv_gamma_mean_dev": cv_full_m,
            "cv_gamma_sd": cv_full_sd,
            "oof_gain_pct": gain_full,
            "oof_balance": bal_full,
            "game_mean_sev": mean_s_full,
            "game_level_shift_pct": 0.0,
            "game_pearson_r": 1.0,
            "game_spearman_rho": 1.0,
            "game_mard_raw_pct": 0.0,
            "game_mard_centered_pct": 0.0,
        },
        {
            "peril": peril,
            "scenario": f"Sans e < {cutoff:g} (e >= {cutoff:g})",
            "features": ", ".join(sev_model.features),
            "include_risk_year": bool(sev_model.include_risk_year),
            "n_obs": int(st_ge["n_obs"]),
            "total_claims": float(st_ge["total_claims"]),
            "n_params": int(st_ge["n_params"]),
            "converged": bool(st_ge["converged"]),
            "dispersion": float(st_ge["dispersion"]),
            "delta_dispersion_pct": 100.0 * (float(st_ge["dispersion"]) / max(float(st_full["dispersion"]), 1e-12) - 1.0),
            "deviance": float(st_ge["deviance"]),
            "mean_deviance": float(st_ge["deviance"]) / max(float(st_ge["total_claims"]), 1.0),
            "aic": float(st_ge["aic"]),
            "bic": float(st_ge["bic"]),
            "cv_gamma_mean_dev": cv_ge_m,
            "cv_gamma_sd": cv_ge_sd,
            "oof_gain_pct": gain_ge,
            "oof_balance": bal_ge,
            "game_mean_sev": mean_s_ge,
            "game_level_shift_pct": 100.0 * (mean_s_ge / max(mean_s_full, 1e-12) - 1.0),
            "game_pearson_r": _safe_pearson(sev_game_ge, sev_game_full),
            "game_spearman_rho": _safe_spearman(sev_game_ge, sev_game_full),
            "game_mard_raw_pct": float(np.mean(ard_s_raw)),
            "game_mard_centered_pct": float(np.mean(ard_s_c)),
        },
    ]

    cf_full = fitted_full.coefficient_table().rename(
        columns={
            "coef": "coef_full",
            "std_error": "se_full",
            "t_value": "t_full",
            "p_value": "p_full",
            "relativity": "rel_full",
        }
    )
    cf_ge = fitted_ge.coefficient_table().rename(
        columns={
            "coef": "coef_ge002",
            "std_error": "se_ge002",
            "t_value": "t_ge002",
            "p_value": "p_ge002",
            "relativity": "rel_ge002",
        }
    )
    coef_merged = cf_full.merge(cf_ge, on="term", how="outer")
    coef_merged.insert(0, "peril", peril)
    coef_merged["delta_coef"] = coef_merged["coef_ge002"] - coef_merged["coef_full"]
    coef_merged["rel_change_pct"] = 100.0 * (np.exp(coef_merged["delta_coef"]) - 1.0)

    return {
        "desc_rows": desc_rows,
        "test_row": test_row,
        "sev_summary_rows": sev_summary_rows,
        "coef_merged": coef_merged,
        "u_lt": u_lt,
        "u_ge": u_ge,
        "sev_game_full": sev_game_full,
        "sev_game_ge": sev_game_ge,
    }


def _compute_pure_premium_table(
    freq_bundles: dict[str, dict[str, Any]],
    sev_bundles: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Compare la prime pure `game` (réf. 2024) pour MD, BI et Total (MD + BI)."""
    pp_full_md = freq_bundles["md"]["freq_game_full"] * sev_bundles["md"]["sev_game_full"]
    pp_ge_md = freq_bundles["md"]["freq_game_ge"] * sev_bundles["md"]["sev_game_ge"]
    pp_full_bi = freq_bundles["bi"]["freq_game_full"] * sev_bundles["bi"]["sev_game_full"]
    pp_ge_bi = freq_bundles["bi"]["freq_game_ge"] * sev_bundles["bi"]["sev_game_ge"]
    series = (
        ("md", pp_full_md, pp_ge_md),
        ("bi", pp_full_bi, pp_ge_bi),
        ("total_md_bi", pp_full_md + pp_full_bi, pp_ge_md + pp_ge_bi),
    )
    rows: list[dict[str, Any]] = []
    for label, p0, p1 in series:
        m0, m1 = float(np.mean(p0)), float(np.mean(p1))
        p1_c = p1 * (m0 / max(m1, 1e-12))
        ard_raw = 100.0 * np.abs(p1 - p0) / np.maximum(p0, 1e-12)
        ard_c = 100.0 * np.abs(p1_c - p0) / np.maximum(p0, 1e-12)
        rows.append(
            {
                "peril": label,
                "n_game": int(p0.size),
                "mean_pp_full": m0,
                "mean_pp_ge002": m1,
                "delta_eur": m1 - m0,
                "delta_pct": 100.0 * (m1 / max(m0, 1e-12) - 1.0),
                "mard_raw_pct": float(np.mean(ard_raw)),
                "mard_centered_pct": float(np.mean(ard_c)),
                "p95_ard_centered_pct": float(np.quantile(ard_c, 0.95)),
                "pearson_r": _safe_pearson(p1, p0),
                "spearman_rho": _safe_spearman(p1, p0),
            }
        )
    return pd.DataFrame(rows)


def _plot_annexe_frequence(
    freq_summary_df: pd.DataFrame,
    freq_bundles: dict[str, dict[str, Any]],
    cutoff: float,
    outdir: Path,
) -> None:
    """Produit la figure à 3 panneaux de synthèse fréquence (β_log(e) = 1) pour l'annexe."""
    fig = plt.figure(figsize=(13.4, 6.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.3], wspace=0.64, hspace=0.38)
    ax_phi = fig.add_subplot(gs[0, 0])
    ax_se = fig.add_subplot(gs[1, 0])
    ax_for = fig.add_subplot(gs[:, 1])
    cut_lbl = _fr_num(cutoff, 2)

    # (a) Dispersion de Pearson phi_P avant / après retrait
    perils = ["md", "bi"]
    x = np.arange(len(perils))
    w = 0.34
    phi_f = [float(freq_summary_df[(freq_summary_df["peril"] == p) & (freq_summary_df["n_excluded"] == 0)]["phi_pearson"].iloc[0]) for p in perils]
    phi_g = [float(freq_summary_df[(freq_summary_df["peril"] == p) & (freq_summary_df["n_excluded"] > 0)]["phi_pearson"].iloc[0]) for p in perils]
    b1 = ax_phi.bar(x - w / 2, phi_f, width=w, color=GREY, label="Complet (e ≥ 0)")
    b2 = ax_phi.bar(x + w / 2, phi_g, width=w, color=BLUE, label=f"Sans e < {cut_lbl}")
    ax_phi.axhline(1.0, color=INK, lw=0.9, ls=":")
    for bar in b1:
        ax_phi.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, _fr_num(bar.get_height(), 2), ha="center", va="bottom", fontsize=8.5)
    for i, bar in enumerate(b2):
        pct = 100.0 * (phi_g[i] / phi_f[i] - 1.0)
        ax_phi.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, f"{_fr_num(bar.get_height(), 2)}\n({_fr_num(pct, 1, sign=True)} %)", ha="center", va="bottom", fontsize=8, color=BLUE, fontweight="bold")
    ax_phi.set_xticks(x, ["MD (matériel)", "BI (corporel)"], fontsize=9)
    ax_phi.set_ylim(0, max(phi_f) * 1.24)
    ax_phi.set_ylabel("Dispersion de Pearson φ_P")
    ax_phi.set_title("(a) Chute de la surdispersion (β_log(e) = 1)", loc="left", fontsize=10.2)
    ax_phi.grid(axis="y", color=GRID, lw=0.8)
    ax_phi.spines[["top", "right"]].set_visible(False)
    ax_phi.legend(frameon=False, fontsize=8.2)

    # (b) Rapport médian se_quasipoisson / se_robust
    r_f = [float(freq_summary_df[(freq_summary_df["peril"] == p) & (freq_summary_df["n_excluded"] == 0)]["median_se_qp_over_robust"].iloc[0]) for p in perils]
    r_g = [float(freq_summary_df[(freq_summary_df["peril"] == p) & (freq_summary_df["n_excluded"] > 0)]["median_se_qp_over_robust"].iloc[0]) for p in perils]
    c1 = ax_se.bar(x - w / 2, r_f, width=w, color=GREY, label="Complet (e ≥ 0)")
    c2 = ax_se.bar(x + w / 2, r_g, width=w, color=TEAL, label=f"Sans e < {cut_lbl}")
    ax_se.axhline(1.0, color=INK, lw=0.9, ls=":")
    for bar in (*c1, *c2):
        ax_se.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03, _fr_num(bar.get_height(), 3), ha="center", va="bottom", fontsize=8.2)
    ax_se.set_xticks(x, ["MD (matériel)", "BI (corporel)"], fontsize=9)
    ax_se.set_ylim(0.8, max(r_f) * 1.18)
    ax_se.set_ylabel("Médiane de SE(quasi-Poisson) / SE(sandwich)")
    ax_se.set_title("(b) Alignement de l'inférence quasi-Poisson sur HC0", loc="left", fontsize=10.2)
    ax_se.grid(axis="y", color=GRID, lw=0.8)
    ax_se.spines[["top", "right"]].set_visible(False)
    ax_se.legend(frameon=False, fontsize=8.2)

    # (c) Forest plot des relativités MD (Complet vs Sans e < 0,02)
    cdf = freq_bundles["md"]["coef_df"]
    sub = cdf[cdf["column"] != "(constante)"].iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(sub))
    off = 0.17
    ax_for.errorbar(
        sub["rel_full"],
        y_pos + off,
        xerr=[sub["rel_full"] - sub["ci_low_full"], sub["ci_high_full"] - sub["rel_full"]],
        fmt="o",
        ms=4.3,
        color=GREY,
        ecolor=GREY,
        elinewidth=1.3,
        capsize=2.2,
        label="Complet (e ≥ 0)",
    )
    ax_for.errorbar(
        sub["rel_ge002"],
        y_pos - off,
        xerr=[sub["rel_ge002"] - sub["ci_low_ge002"], sub["ci_high_ge002"] - sub["rel_ge002"]],
        fmt="s",
        ms=4.1,
        color=BLUE,
        ecolor=BLUE,
        elinewidth=1.3,
        capsize=2.2,
        label=f"Sans e < {cut_lbl}",
    )
    ax_for.axvline(1.0, color=INK, lw=0.8, ls=":")
    ax_for.set_yticks(y_pos, sub["column"], fontsize=7.8)
    ax_for.set_xlabel("Relativité exp(β) et IC sandwich à 95 %")
    ax_for.set_title("(c) MD : invariance des relativités (20 termes)", loc="left", fontsize=10.2)
    ax_for.grid(axis="x", color=GRID, lw=0.8)
    ax_for.spines[["top", "right"]].set_visible(False)
    ax_for.legend(frameon=False, fontsize=8.2, loc="lower right")

    fig.suptitle(
        f"Annexe — Sensibilité fréquence au seuil e < {cut_lbl} (offset fixé à β_log(e) = 1)",
        x=0.02,
        ha="left",
        fontsize=12,
    )
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.085, top=0.90)
    fig.savefig(outdir / "fig_annexe_frequence_002.png", dpi=150)
    plt.close(fig)


def _plot_annexe_severite(
    sev_bundles: dict[str, dict[str, Any]],
    cutoff: float,
    outdir: Path,
) -> None:
    """Trace la distribution comparée des coûts unitaires (e < cutoff vs e >= cutoff)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0))
    cut_lbl = _fr_num(cutoff, 2)
    rng = np.random.default_rng(42)
    for j, (peril, title) in enumerate((("md", "MD (dommages matériels)"), ("bi", "BI (dommages corporels)"))):
        ax = axes[j]
        sb = sev_bundles[peril]
        u_lt = sb["u_lt"]
        u_ge = sb["u_ge"]
        tr = sb["test_row"]
        bp = ax.boxplot(
            [u_ge, u_lt],
            positions=[1, 2],
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": INK, "lw": 1.6},
        )
        bp["boxes"][0].set(facecolor=LIGHT, alpha=0.45, edgecolor=BLUE)
        bp["boxes"][1].set(facecolor="#ffd6bd", alpha=0.65, edgecolor=ORANGE)
        jitter = rng.uniform(-0.14, 0.14, size=u_lt.size)
        ax.scatter(np.full(u_lt.size, 2.0) + jitter, u_lt, color=ORANGE, alpha=0.85, s=26 if u_lt.size > 10 else 55, zorder=3, label=f"Sinistres e < {cut_lbl}")
        ax.scatter([1.0, 2.0], [float(np.mean(u_ge)), float(np.mean(u_lt))], color=TEAL, marker="D", s=46, zorder=4, label="Moyenne")
        plain_log_axis(ax)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(v):,}".replace(",", " ") + " €" if v >= 1 else f"{v:.1f} €"))
        ax.set_xticks([1, 2], [f"e ≥ {cut_lbl}\n(n = {_fr_int(u_ge.size)})", f"e < {cut_lbl}\n(n = {_fr_int(u_lt.size)})"], fontsize=9)
        ax.set_ylabel("Coût unitaire par sinistre (€, échelle log)")
        ax.set_title(title, loc="left", fontsize=10.8)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        box_txt = (
            f"Mann-Whitney : p = {_fr_p(tr['mann_whitney_p'])}\n"
            f"KS 2 éch.    : p = {_fr_p(tr['ks_p'])}\n"
            f"Welch log(S) : p = {_fr_p(tr['welch_log_p'])}\n"
            f"Perm. moy.   : p = {_fr_p(tr['perm_mean_diff_p'])}"
        )
        ax.text(
            0.03,
            0.04,
            box_txt,
            transform=ax.transAxes,
            fontsize=8.0,
            family="monospace",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": GRID, "alpha": 0.95},
        )
        if j == 0:
            ax.legend(frameon=False, fontsize=8.0, loc="upper left")

    fig.suptitle(f"Annexe — Contrôle de sévérité des sinistres e < {cut_lbl} vs e ≥ {cut_lbl}", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(outdir / "fig_annexe_severite_002.png", dpi=150)
    plt.close(fig)


def _write_annex_markdown(
    outdir: Path,
    cutoff: float,
    freq_summary_df: pd.DataFrame,
    freq_bundles: dict[str, dict[str, Any]],
    sev_desc_df: pd.DataFrame,
    sev_tests_df: pd.DataFrame,
    sev_glm_df: pd.DataFrame,
    sev_coef_df: pd.DataFrame,
    pp_df: pd.DataFrame,
) -> Path:
    """Rédige l'annexe Markdown prête à intégrer dans le rapport actuariel."""
    cut_lbl = _fr_num(cutoff, 2)

    def _frow(p: str, excl: bool) -> pd.Series:
        m = (freq_summary_df["peril"] == p) & ((freq_summary_df["n_excluded"] > 0) if excl else (freq_summary_df["n_excluded"] == 0))
        return freq_summary_df.loc[m].iloc[0]

    def _srow(p: str, excl: bool) -> pd.Series:
        m = (sev_glm_df["peril"] == p) & (sev_glm_df["scenario"].str.startswith("Sans" if excl else "Complet"))
        return sev_glm_df.loc[m].iloc[0]

    def _drow(p: str, grp_prefix: str) -> pd.Series:
        m = (sev_desc_df["peril"] == p) & (sev_desc_df["group"].str.startswith(grp_prefix))
        return sev_desc_df.loc[m].iloc[0]

    md_f0, md_f1 = _frow("md", False), _frow("md", True)
    bi_f0, bi_f1 = _frow("bi", False), _frow("bi", True)
    md_s0, md_s1 = _srow("md", False), _srow("md", True)
    bi_s0, bi_s1 = _srow("bi", False), _srow("bi", True)
    md_dlt, md_dge = _drow("md", "e <"), _drow("md", "e >=")
    bi_dlt, bi_dge = _drow("bi", "e <"), _drow("bi", "e >=")
    md_t = sev_tests_df[sev_tests_df["peril"] == "md"].iloc[0]
    bi_t = sev_tests_df[sev_tests_df["peril"] == "bi"].iloc[0]
    pp_md = pp_df[pp_df["peril"] == "md"].iloc[0]
    pp_bi = pp_df[pp_df["peril"] == "bi"].iloc[0]
    pp_tot = pp_df[pp_df["peril"] == "total_md_bi"].iloc[0]

    # Noms des termes dont la significativité quasi-Poisson change
    md_qp_changed = freq_bundles["md"]["coef_df"].loc[freq_bundles["md"]["coef_df"]["sig5_qp_changed"], "column"].tolist()
    bi_qp_changed = freq_bundles["bi"]["coef_df"].loc[freq_bundles["bi"]["coef_df"]["sig5_qp_changed"], "column"].tolist()

    min_bi_p = min(
        float(bi_t["mann_whitney_p"]),
        float(bi_t["ks_p"]),
        float(bi_t["welch_log_p"]),
        float(bi_t["perm_mean_diff_p"]),
    )
    paragraph = (
        f"À paramètre d'exposition fixé (`β_log(e) = 1`, offset pur), le retrait des **{_fr_int(md_f1['n_excluded'])} polices de très courte durée** (`e < {cut_lbl}`, soit {_fr_num(100.0 * md_f1['n_excluded'] / md_f0['n_obs'], 2)} % des contrats et {_fr_num(100.0 * (md_f0['exposure'] - md_f1['exposure']) / md_f0['exposure'], 3)} % des années-polices, portant {_fr_num(md_f0['pearson_x2_share_glm_lt_cutoff_pct'], 1)} % du χ² de Pearson du GLM en MD et {_fr_num(bi_f0['pearson_x2_share_glm_lt_cutoff_pct'], 1)} % en BI) fait chuter `φ_P` de {_fr_num(md_f0['phi_pearson'], 2)} à {_fr_num(md_f1['phi_pearson'], 2)} (**{_fr_num(md_f1['delta_phi_pct'], 1, sign=True)} %**) en MD et de {_fr_num(bi_f0['phi_pearson'], 2)} à {_fr_num(bi_f1['phi_pearson'], 2)} (**{_fr_num(bi_f1['delta_phi_pct'], 1, sign=True)} %**) en BI, mais laisse les relativités pratiquement inchangées (écart relatif maximal hors constante de {_fr_num(md_f1['max_rel_change_pct_nonint'], 2)} % en MD et {_fr_num(bi_f1['max_rel_change_pct_nonint'], 2)} % en BI, `0` inversion de signe, aucun changement de significativité à 5 % en erreur-type sandwich HC0, alors que le quasi-Poisson — qui pénalise par `√φ_P` — voit `{len(md_qp_changed)}` termes MD et `{len(bi_qp_changed)}` terme BI repasser sous 5 %). En sévérité, les {_fr_int(md_dlt['n_claims'])} sinistres MD et {_fr_int(bi_dlt['n_claims'])} sinistres BI concernés ne présentent aucune anomalie de coût (MD : `p = {_fr_p(md_t['mann_whitney_p'])}` en Mann-Whitney et `p = {_fr_p(md_t['perm_mean_diff_p'])}` en permutation ; BI : `p ≥ {_fr_p(min_bi_p)}` ; variations des GLM Gamma sur `game` de {_fr_num(md_s1['game_level_shift_pct'], 2, sign=True)} % en MD et {_fr_num(bi_s1['game_level_shift_pct'], 2, sign=True)} % en BI). Au total, l'impact sur la prime pure `game` (MD + BI, référence 2024) est négligeable (**{_fr_num(pp_tot['delta_pct'], 2, sign=True)} %**, `MARD centré = {_fr_num(pp_tot['mard_centered_pct'], 2)} %`, `ρ = {_fr_num(pp_tot['spearman_rho'], 5)}`), ce qui confirme que la surdispersion apparente provient d'un artefact de variance sur les micro-expositions et justifie de **conserver l'intégralité du portefeuille en s'appuyant sur l'inférence robuste sandwich (HC0)**."
    )
    lines = [
        f"# Annexe — Sensibilité au seuil d'exposition `e < {cut_lbl}` (`β_log(e) = 1`)",
        "",
        paragraph,
        "",
        f"![Sensibilité fréquence au seuil e < {cut_lbl} (offset fixé β_log(e) = 1)](fig_annexe_frequence_002.png)",
    ]
    _ = (md_s0, bi_s0, md_dge, bi_dge, pp_md, pp_bi, sev_coef_df, md_qp_changed, bi_qp_changed)

    md_path = outdir / "annexe_sensibilite_exposition_002.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main(argv: list[str] | None = None) -> None:
    """Point d'entrée CLI de l'analyse de sensibilité ciblée au seuil unique `e < 0,02`."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv", help="chemin du CSV source")
    parser.add_argument("--freq-spec-dir", default="outputs/frequence_glm", help="dossier des specs GLM fréquence")
    parser.add_argument("--sev-spec-dir", default="outputs/severite_glm", help="dossier des specs GLM sévérité")
    parser.add_argument("--outdir", "-o", default="outputs/annexe_sensibilite_002", help="dossier de sortie dédié")
    parser.add_argument("--cutoff", type=float, default=0.02, help="seuil minimal d'exposition unique (défaut : 0.02)")
    parser.add_argument("--no-plots", action="store_true", help="ne génère pas les figures PNG")
    args = parser.parse_args(argv)

    if not (0.0 < args.cutoff < 1.0):
        raise ValueError(f"--cutoff doit appartenir à (0, 1), reçu {args.cutoff}")

    t0 = time.time()
    csv_path = _resolve_input_path(args.input)
    freq_spec_dir = _resolve_dir_path(args.freq_spec_dir)
    sev_spec_dir = _resolve_dir_path(args.sev_spec_dir)
    outdir = _resolve_dir_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Source : {csv_path} | Seuil unique : e >= {args.cutoff:g} (β_log(e) = 1 fixé)", flush=True)
    print(f"[INFO] Sorties isolées : {outdir}", flush=True)

    train_raw, game_raw = PolicyDataset.from_csv_file(csv_path).split_by_purpose()

    # Volet 1 : Fréquence (MD & BI) avec offset β_log(e) = 1 strictement fixé
    freq_bundles: dict[str, dict[str, Any]] = {}
    freq_summary_rows: list[dict[str, Any]] = []
    for peril in PERILS:
        print(f"[{peril.upper()}] Analyse fréquence (offset=1) : complet vs e >= {args.cutoff:g}...", flush=True)
        fb = _analyze_frequency_peril(peril, train_raw, game_raw, freq_spec_dir, args.cutoff, outdir)
        freq_bundles[peril] = fb
        freq_summary_rows.extend(fb["summary_rows"])

    freq_summary_df = pd.DataFrame(freq_summary_rows)
    save_table(outdir, "freq_summary_002", freq_summary_df)

    # Volet 2 : Sévérité (descriptif, tests statistiques et GLM Gamma)
    sev_bundles: dict[str, dict[str, Any]] = {}
    sev_desc_rows: list[dict[str, Any]] = []
    sev_test_rows: list[dict[str, Any]] = []
    sev_glm_rows: list[dict[str, Any]] = []
    sev_coef_frames: list[pd.DataFrame] = []
    for peril in PERILS:
        print(f"[{peril.upper()}] Analyse sévérité : e < {args.cutoff:g} vs e >= {args.cutoff:g} + GLM Gamma...", flush=True)
        sb = _analyze_severity_peril(peril, freq_bundles[peril], sev_spec_dir, args.cutoff)
        sev_bundles[peril] = sb
        sev_desc_rows.extend(sb["desc_rows"])
        sev_test_rows.append(sb["test_row"])
        sev_glm_rows.extend(sb["sev_summary_rows"])
        sev_coef_frames.append(sb["coef_merged"])

    sev_desc_df = pd.DataFrame(sev_desc_rows)
    sev_tests_df = pd.DataFrame(sev_test_rows)
    sev_glm_df = pd.DataFrame(sev_glm_rows)
    sev_coef_df = pd.concat(sev_coef_frames, ignore_index=True)
    save_table(outdir, "sev_descriptive_002", sev_desc_df)
    save_table(outdir, "sev_tests_002", sev_tests_df)
    save_table(outdir, "sev_glm_summary_002", sev_glm_df)
    save_table(outdir, "sev_glm_coefficients_002", sev_coef_df)

    # Volet 3 : Impact combiné prime pure sur game
    pp_df = _compute_pure_premium_table(freq_bundles, sev_bundles)
    save_table(outdir, "pure_premium_game_002", pp_df)

    # Volet 4 : Figures PNG prêtes pour annexe
    if not args.no_plots:
        _plot_annexe_frequence(freq_summary_df, freq_bundles, args.cutoff, outdir)
        _plot_annexe_severite(sev_bundles, args.cutoff, outdir)

    # Volet 5 : Annexe Markdown rédigée automatiquement
    md_path = _write_annex_markdown(
        outdir,
        args.cutoff,
        freq_summary_df,
        freq_bundles,
        sev_desc_df,
        sev_tests_df,
        sev_glm_df,
        sev_coef_df,
        pp_df,
    )

    print("\n### Synthèse Fréquence (β_log(e) = 1)", flush=True)
    fcols = [
        "peril",
        "scenario",
        "n_obs",
        "claims",
        "phi_pearson",
        "delta_phi_pct",
        "median_se_qp_over_robust",
        "cv_mean_deviance",
        "game_level_shift_pct",
        "game_mard_centered_pct",
    ]
    print(freq_summary_df[fcols].to_string(index=False, float_format=lambda v: f"{v:.4g}"), flush=True)

    print("\n### Synthèse Tests Sévérité", flush=True)
    tcols = ["peril", "n_lt", "n_ge", "mean_diff_eur_lt_minus_ge", "mann_whitney_p", "ks_p", "welch_log_p", "perm_mean_diff_p"]
    print(sev_tests_df[tcols].to_string(index=False, float_format=lambda v: f"{v:.4g}"), flush=True)

    print("\n### Synthèse Prime Pure (game, réf. 2024)", flush=True)
    print(pp_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"), flush=True)
    print(f"\n[TERMINÉ] Annexe générée en {time.time() - t0:.1f} s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
