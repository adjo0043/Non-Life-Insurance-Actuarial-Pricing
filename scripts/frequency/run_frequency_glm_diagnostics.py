"""Sélection séquentielle et diagnostics des modèles GLM de fréquence.

Usage :
    python scripts/frequency/run_frequency_glm_diagnostics.py -i Data/sample_auto_ulb.csv -o outputs/frequence_glm

Sorties : tableaux récapitulatifs, tests emboîtés, relativités et résidus de M_final et figures de diagnostic.
"""

from __future__ import annotations

import argparse
import math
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
FREQ_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(FREQ_DIR) not in sys.path:
    sys.path.insert(0, str(FREQ_DIR))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.domain.exceptions import ModelingPhase  # noqa: E402
from actuarial_pricing.modeling.frequency._glm_fitting import compute_aicc  # noqa: E402
from actuarial_pricing.modeling.frequency.baseline import BaselineExposureFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel  # noqa: E402
from actuarial_pricing.modeling.oof_cache import (  # noqa: E402
    cached_cross_validate,
    cached_cross_validate_with_oof,
    resolve_oof_cache_dir,
)
from actuarial_pricing.modeling.validation import (  # noqa: E402
    oof_calibration_table,
    oof_deviance_by_year,
    prepare_cv_folds,
)
from actuarial_pricing.preprocessing.transformers import MissingValueImputer  # noqa: E402
from run_frequency_glm_phases import (  # noqa: E402
    CANDIDATE_INTERACTIONS,
    M_FINAL_FEATURES,
    M_FINAL_KEPT_LEVELS,
    _models as _glm_phase_models,
    _transformers,
)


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
    aicc = compute_aicc(aic, float(p), float(n))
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
        "aicc": aicc,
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


def _plot_sequential_selection(summary_df: pd.DataFrame, path: Path) -> None:
    """Trace la trajectoire de sélection séquentielle (déviance train/CV et critères d'information)."""
    models = summary_df["Modèle"].tolist()
    x = np.arange(len(models))
    dev_train = summary_df["Déviance moyenne"].to_numpy(dtype=np.float64)
    dev_cv = summary_df["Déviance 5-Fold CV"].to_numpy(dtype=np.float64)
    n_params = summary_df["Nb params"].to_numpy(dtype=int)

    aic0 = float(summary_df.loc[0, "AIC"])
    aicc0 = float(summary_df.loc[0, "AICC"])
    bic0 = float(summary_df.loc[0, "BIC"])
    d_aic = summary_df["AIC"].to_numpy(dtype=np.float64) - aic0
    d_aicc = summary_df["AICC"].to_numpy(dtype=np.float64) - aicc0
    d_bic = summary_df["BIC"].to_numpy(dtype=np.float64) - bic0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    plt.subplots_adjust(wspace=0.26)

    ax1.plot(x, dev_train, "o--", color="#0072B2", lw=1.8, ms=6, label="Déviance moyenne (entraînement)")
    ax1.plot(x, dev_cv, "s-", color="#D55E00", lw=2.2, ms=6.5, label="Déviance moyenne (CV 5 plis)")
    best_idx = int(np.argmin(dev_cv))
    ax1.scatter(
        [x[best_idx]],
        [dev_cv[best_idx]],
        s=130,
        facecolors="none",
        edgecolors="#009E73",
        lw=2.2,
        zorder=5,
        label=f"Minimum CV ({models[best_idx]})",
    )
    for xi, dt, n_p in zip(x, dev_train, n_params):
        ax1.annotate(
            f"p={n_p}",
            xy=(xi, dt),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color="#333333",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=20, ha="right")
    ax1.set_ylabel("Déviance moyenne de Poisson")
    ax1.set_title("(a) Déviance d'entraînement vs validation croisée 5 plis", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax2.plot(x, d_aic, "o-", color="#0072B2", lw=1.8, ms=5.5, label="Delta AIC (vs M0)")
    ax2.plot(x, d_aicc, "^--", color="#56B4E9", lw=1.5, ms=5.5, label="Delta AICC (vs M0)")
    ax2.plot(x, d_bic, "s-", color="#009E73", lw=2.0, ms=6, label="Delta BIC (vs M0)")
    ax2.axhline(0.0, color="#222222", lw=0.8, ls=":")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=20, ha="right")
    ax2.set_ylabel("Variation du critère d'information vs M0")
    ax2.set_title("(b) Critères d'information pénalisés (AIC, AICC, BIC)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_relativities_and_effects(
    final_model: PoissonGLMFrequencyModel,
    rel_df: pd.DataFrame,
    dataset: PolicyDataset,
    path: Path,
) -> None:
    """Trace le diagramme en forêt des relativités de M_final et la courbe d'interaction âge x véhicule."""
    sub = rel_df[rel_df["term"] != "Intercept"].copy()
    sub = sub.sort_values("relativity", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    plt.subplots_adjust(wspace=0.30)

    y_pos = np.arange(len(sub))
    rels = sub["relativity"].to_numpy(dtype=np.float64)
    ci_low = sub["ci_95_low"].to_numpy(dtype=np.float64)
    ci_high = sub["ci_95_high"].to_numpy(dtype=np.float64)
    pvals = sub["p_value_qp"].to_numpy(dtype=np.float64)
    colors = ["#0072B2" if p < 0.05 else "#7F7F7F" for p in pvals]

    ax1.axvline(1.0, color="#222222", lw=1.0, ls="--", zorder=1)
    for idx in range(len(sub)):
        ax1.plot([ci_low[idx], ci_high[idx]], [y_pos[idx], y_pos[idx]], color=colors[idx], lw=1.8, zorder=2)
        ax1.plot(rels[idx], y_pos[idx], "o", color=colors[idx], ms=5.5, zorder=3)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sub["term"].tolist(), fontsize=8.5)
    ax1.set_xlabel("Relativité multiplicative exp(beta) [IC 95 % Quasi-Poisson]")
    ax1.set_title("(a) Relativités tarifaires du modèle final M_final", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)

    # Panneau (b) : Effet combiné de l'âge du conducteur principal et de l'âge du véhicule
    coefs = final_model.coefficients or {}
    b_age = float(coefs.get("driv_m_age", 0.0))
    b_age_sq = float(coefs.get("driv_m_age_sq_centered", 0.0))
    b_vage = float(coefs.get("veh_age", 0.0))
    b_inter = float(coefs.get("inter[driv_m_age:veh_age]", 0.0))

    ages_grid = np.linspace(18.0, 80.0, 200)
    expo = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    driv_ages = np.asarray(dataset.column_array("driv_m_age"), dtype=np.float64)

    ax2_bg = ax2.twinx()
    ax2_bg.hist(
        driv_ages,
        bins=np.arange(17.5, 81.5, 1.0),
        weights=expo,
        color="#56B4E9",
        alpha=0.22,
    )
    ax2_bg.set_yticks([])
    ax2.set_zorder(ax2_bg.get_zorder() + 1)
    ax2.patch.set_visible(False)

    veh_profiles = [
        (1.0, "#009E73", "-", "Véhicule récent (1 an)"),
        (6.0, "#0072B2", "-", "Véhicule de référence (6 ans)"),
        (12.0, "#D55E00", "--", "Véhicule ancien (12 ans)"),
    ]
    for v_age, col_hex, ls_style, lbl in veh_profiles:
        age_c = (ages_grid - 49.0) / 10.0
        vage_c = (v_age - 6.0) / 5.0
        eta = (
            b_age * (ages_grid - 49.0)
            + b_age_sq * (age_c**2)
            + b_vage * (v_age - 6.0)
            + b_inter * (age_c * vage_c)
        )
        ax2.plot(ages_grid, np.exp(eta), ls=ls_style, color=col_hex, lw=2.0, label=lbl)

    ax2.axhline(1.0, color="#222222", lw=0.8, ls=":")
    ax2.axvline(49.0, color="#7F7F7F", lw=0.8, ls=":")
    ax2.set_xlabel("Âge du conducteur principal (ans)")
    ax2.set_ylabel("Relativité combinée (réf. conducteur 49 ans, véhicule 6 ans)")
    ax2.set_title("(b) Profil d'âge & interaction conducteur x véhicule", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_residuals_and_calibration(
    final_model: PoissonGLMFrequencyModel,
    dataset: PolicyDataset,
    resid_extra: dict[str, Any],
    path: Path,
    *,
    oof_predictions: np.ndarray | None = None,
) -> None:
    """Trace le panneau 2x2 de diagnostics d'adéquation, de résidus regroupés et de surdispersion."""
    y = np.asarray(resid_extra["y"], dtype=np.float64)
    mu = np.asarray(resid_extra["mu"], dtype=np.float64)
    r_p = np.asarray(resid_extra["r_pearson"], dtype=np.float64)
    r_d = np.asarray(resid_extra["r_deviance"], dtype=np.float64)
    expo = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    driv_age = np.asarray(dataset.column_array("driv_m_age"), dtype=np.float64)
    phi_p = float(resid_extra["phi_pearson"])
    diag = final_model.diagnostics_summary()
    alpha_nb2 = float(diag["cameron_trivedi_nb2"][0])

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2))
    plt.subplots_adjust(wspace=0.26, hspace=0.32)

    # (a) Calibration / Lift hors pli (OOF) par déciles de fréquence annualisée prédite
    ax_a = axes[0, 0]
    mu_cal = np.asarray(oof_predictions, dtype=np.float64) if oof_predictions is not None else mu
    cal_df = oof_calibration_table(dataset, mu_cal, n_bins=10)
    dec_df = cal_df[cal_df["bin"] != "Total"].reset_index(drop=True)
    obs_rate = dec_df["observed_frequency"].to_numpy(dtype=np.float64)
    pred_rate = dec_df["expected_frequency"].to_numpy(dtype=np.float64)
    obs_se = np.sqrt(np.maximum(phi_p * dec_df["observed_claims"].to_numpy(dtype=np.float64), 1.0)) / np.maximum(
        dec_df["exposure"].to_numpy(dtype=np.float64), 1e-12
    )
    dec_x = np.arange(1, len(dec_df) + 1)

    ax_a_bg = ax_a.twinx()
    ax_a_bg.bar(dec_x, dec_df["exposure"].to_numpy(dtype=np.float64), color="#56B4E9", alpha=0.22, width=0.65)
    ax_a_bg.set_yticks([])
    ax_a.set_zorder(ax_a_bg.get_zorder() + 1)
    ax_a.patch.set_visible(False)

    ax_a.errorbar(
        dec_x,
        obs_rate,
        yerr=1.96 * obs_se,
        fmt="o",
        color="#222222",
        ecolor="#7F7F7F",
        elinewidth=1.3,
        capsize=3,
        label="Fréquence observée (+/- IC 95 %)",
    )
    pred_label = "Fréquence prédite hors pli (M_final, OOF)" if oof_predictions is not None else "Fréquence prédite (M_final)"
    ax_a.plot(dec_x, pred_rate, "s-", color="#D55E00", lw=2.0, ms=5.5, label=pred_label)
    ax_a.set_xticks(dec_x)
    ax_a.set_xlabel("Décile de fréquence annuelle prédite (1 = risque faible, 10 = risque élevé)")
    ax_a.set_ylabel("Fréquence annuelle des sinistres (sinistres / AP)")
    title_a = (
        "(a) Calibration hors pli (OOF) et lift par décile de risque"
        if oof_predictions is not None
        else "(a) Courbe de calibration et de lift par décile de risque"
    )
    ax_a.set_title(title_a, fontsize=10.5, fontweight="bold")
    ax_a.grid(True, linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper left", fontsize=8.5, frameon=True)

    # (b) Résidus de Pearson et de déviance regroupés par classes de prédiction mu_hat
    ax_b = axes[0, 1]
    bins_mu = pd.qcut(mu, q=25, labels=False, duplicates="drop")
    bin_df = (
        pd.DataFrame({"bin": bins_mu, "mu": mu, "rp": r_p, "rd": r_d})
        .groupby("bin", observed=True)
        .agg(
            mu_mean=("mu", "mean"),
            rp_mean=("rp", "mean"),
            rd_mean=("rd", "mean"),
            n_obs=("mu", "size"),
        )
        .reset_index()
        .sort_values("mu_mean")
    )
    se_band = 1.96 * np.sqrt(phi_p / np.maximum(bin_df["n_obs"].to_numpy(), 1.0))
    mu_grid = bin_df["mu_mean"].to_numpy()

    ax_b.fill_between(
        mu_grid,
        -se_band,
        se_band,
        color="#56B4E9",
        alpha=0.22,
        label="Enveloppe +/-1,96 sqrt(phi_P / n_b) sous H0",
    )
    ax_b.axhline(0.0, color="#222222", lw=0.9, ls="--")
    ax_b.plot(mu_grid, bin_df["rp_mean"].to_numpy(), "o-", color="#0072B2", lw=1.6, ms=4.5, label="Résidu de Pearson moyen")
    ax_b.plot(mu_grid, bin_df["rd_mean"].to_numpy(), "s--", color="#D55E00", lw=1.5, ms=4.5, label="Résidu de déviance moyen")
    ax_b.set_xlabel("Nombre attendu de sinistres par police mu_hat_i (moyenne par classe)")
    ax_b.set_ylabel("Résidu moyen standardisé par classe (25 quantiles)")
    ax_b.set_title("(b) Résidus regroupés (binned residuals) vs prédiction mu_hat", fontsize=10.5, fontweight="bold")
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(loc="lower right", fontsize=8.5, frameon=True)

    # (c) Relation moyenne-variance empirique vs Poisson / Quasi-Poisson / NB2 (Cameron-Trivedi)
    ax_c = axes[1, 0]
    mv_df = (
        pd.DataFrame({"bin": bins_mu, "mu": mu, "sq_err": (y - mu) ** 2})
        .groupby("bin", observed=True)
        .agg(mu_mean=("mu", "mean"), var_emp=("sq_err", "mean"))
        .reset_index()
        .sort_values("mu_mean")
    )
    m_x = mv_df["mu_mean"].to_numpy()
    v_y = mv_df["var_emp"].to_numpy()
    m_line = np.linspace(float(m_x.min()), float(m_x.max()), 150)

    ax_c.scatter(m_x, v_y, color="#222222", s=28, zorder=4, label="Variance empirique E[(Y - mu_hat)²] par classe")
    ax_c.plot(m_line, m_line, ":", color="#7F7F7F", lw=1.6, label="Poisson équidiffus : V(Y) = mu")
    ax_c.plot(
        m_line,
        phi_p * m_line,
        "-",
        color="#0072B2",
        lw=2.0,
        label=f"Quasi-Poisson (phi_P = {phi_p:.3f}) : V(Y) = phi_P mu",
    )
    ax_c.plot(
        m_line,
        m_line * (1.0 + alpha_nb2 * m_line),
        "--",
        color="#D55E00",
        lw=1.8,
        label=f"Cameron-Trivedi NB2 (alpha = {alpha_nb2:.3f}) : mu(1 + alpha * mu)",
    )
    ax_c.set_xlabel("Moyenne prédite mu_hat par classe")
    ax_c.set_ylabel("Variance résiduelle moyenne par classe")
    ax_c.set_title("(c) Relation moyenne-variance et test de Cameron-Trivedi", fontsize=10.5, fontweight="bold")
    ax_c.grid(True, linestyle=":", alpha=0.5)
    ax_c.legend(loc="upper left", fontsize=8.5, frameon=True)

    # (d) Adéquation marginale observée vs prédite selon l'âge du conducteur principal
    ax_d = axes[1, 1]
    age_df = (
        pd.DataFrame({"age": np.round(driv_age).astype(int), "y": y, "mu": mu, "expo": expo})
        .groupby("age", observed=True)
        .agg(y_sum=("y", "sum"), mu_sum=("mu", "sum"), expo_sum=("expo", "sum"))
        .reset_index()
        .sort_values("age")
    )
    ages_x = age_df["age"].to_numpy()
    obs_age_freq = age_df["y_sum"].to_numpy() / np.maximum(age_df["expo_sum"].to_numpy(), 1e-12)
    pred_age_freq = age_df["mu_sum"].to_numpy() / np.maximum(age_df["expo_sum"].to_numpy(), 1e-12)
    se_age = np.sqrt(np.maximum(phi_p * age_df["y_sum"].to_numpy(), 1.0)) / np.maximum(
        age_df["expo_sum"].to_numpy(), 1e-12
    )

    ax_d_bg = ax_d.twinx()
    ax_d_bg.bar(ages_x, age_df["expo_sum"].to_numpy(), color="#56B4E9", alpha=0.22, width=0.8)
    ax_d_bg.set_yticks([])
    ax_d.set_zorder(ax_d_bg.get_zorder() + 1)
    ax_d.patch.set_visible(False)

    ax_d.fill_between(
        ages_x,
        np.maximum(obs_age_freq - 1.96 * se_age, 0.0),
        obs_age_freq + 1.96 * se_age,
        color="#7F7F7F",
        alpha=0.20,
        label="IC 95 % de la fréquence observée",
    )
    ax_d.scatter(ages_x, obs_age_freq, color="#222222", s=16, alpha=0.8, label="Fréquence observée par âge")
    ax_d.plot(ages_x, pred_age_freq, "-", color="#D55E00", lw=2.2, label="Fréquence prédite (M_final)")
    ax_d.set_xlabel("Âge du conducteur principal (ans)")
    ax_d.set_ylabel("Fréquence annuelle (sinistres / AP)")
    ax_d.set_title("(d) Adéquation marginale selon l'âge du conducteur principal", fontsize=10.5, fontweight="bold")
    ax_d.grid(True, linestyle=":", alpha=0.5)
    ax_d.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_continuous_frequency_profiles(
    final_model: PoissonGLMFrequencyModel,
    dataset: PolicyDataset,
    resid_extra: dict[str, Any],
    path: Path,
) -> None:
    """Trace les profils de fréquence par variable continue (paliers par classes en bleu vs courbe GLM en rouge).

    Reproduit le diagnostic visuel (points bleus en paliers par tranches d'âge/variable,
    courbe continue rouge du modèle et ligne pointillée horizontale de fréquence moyenne
    du portefeuille) pour l'ensemble des variables continues clés :
    - ``driv_m_age`` (âge du conducteur principal)
    - ``veh_age`` (âge du véhicule)
    - ``cont_seniority`` (ancienneté du contrat)
    - ``veh_years_claim_free`` (années sans sinistre, hors polices à historique manquant)
    - ``driv_y_age`` (âge du second conducteur, sur les polices avec ``driv_y_add_flg == 1``)
    - ``veh_power`` (puissance du véhicule, illustrant l'absence de pente résiduelle)
    """
    y_all = np.asarray(resid_extra["y"], dtype=np.float64)
    mu_all = np.asarray(resid_extra["mu"], dtype=np.float64)
    expo_all = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    lambda_bar = float(np.sum(y_all) / max(float(np.sum(expo_all)), 1e-12))

    coefs = final_model.coefficients or {}
    b_age = float(coefs.get("driv_m_age", 0.0))
    b_age_sq = float(coefs.get("driv_m_age_sq_centered", 0.0))
    b_vage = float(coefs.get("veh_age", 0.0))
    b_sen = float(coefs.get("cont_seniority", 0.0))
    b_ycf = float(coefs.get("veh_years_claim_free", 0.0))
    b_yage = float(coefs.get("driv_y_age", 0.0))

    flg_missing_ycf = np.asarray(dataset.column_array("flg_missing_ycf"), dtype=np.float64)
    flg_add_driv = np.asarray(dataset.column_array("driv_y_add_flg"), dtype=np.float64)

    # Définition des 6 variables continues : (col, titre, label_x, masque, bornes_tranches, pente_glm_fn)
    specs: list[tuple[str, str, str, np.ndarray, list[tuple[int, int]], Any]] = [
        (
            "driv_m_age",
            "(a) Âge du conducteur principal (driv_m_age)",
            "Âge du conducteur principal (ans)",
            np.ones(len(y_all), dtype=bool),
            [(18, 20), (21, 25), (26, 30), (31, 40), (41, 50), (51, 70), (71, 80)],
            lambda g: b_age * (g - 49.0) + b_age_sq * (((g - 49.0) / 10.0) ** 2),
        ),
        (
            "veh_age",
            "(b) Âge du véhicule (veh_age)",
            "Âge du véhicule (ans)",
            np.ones(len(y_all), dtype=bool),
            [(0, 1), (2, 3), (4, 5), (6, 8), (9, 12), (13, 16), (17, 22), (23, 25)],
            lambda g: b_vage * (g - 6.0),
        ),
        (
            "cont_seniority",
            "(c) Ancienneté du contrat (cont_seniority)",
            "Ancienneté du contrat (ans)",
            np.ones(len(y_all), dtype=bool),
            [(0, 1), (2, 3), (4, 6), (7, 10), (11, 15), (16, 22), (23, 35)],
            lambda g: b_sen * (g - 3.0),
        ),
        (
            "veh_years_claim_free",
            "(d) Années sans sinistre (veh_years_claim_free)",
            "Années sans sinistre observées (ans)",
            flg_missing_ycf == 0.0,
            [(0, 0), (1, 2), (3, 4), (5, 6), (7, 9), (10, 14), (15, 25)],
            lambda g: b_ycf * (g - 7.0),
        ),
        (
            "driv_y_age",
            "(e) Âge du second conducteur (driv_y_age)",
            "Âge du second conducteur (ans, si déclaré)",
            flg_add_driv == 1.0,
            [(18, 21), (22, 25), (26, 30), (31, 40), (41, 55), (56, 80)],
            lambda g: b_yage * (g - 29.0),
        ),
        (
            "veh_power",
            "(f) Puissance du véhicule (veh_power, hors M_final)",
            "Puissance du véhicule (kW)",
            np.ones(len(y_all), dtype=bool),
            [(30, 50), (51, 65), (66, 80), (81, 100), (101, 130), (131, 170), (171, 250)],
            lambda g: np.zeros_like(g, dtype=np.float64),
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.8))
    plt.subplots_adjust(wspace=0.28, hspace=0.35)

    for ax, (col, title, xlabel, mask, brackets, eta_fn) in zip(axes.flat, specs):
        raw_vals = np.asarray(dataset.column_array(col), dtype=np.float64)[mask]
        y_sub = y_all[mask]
        mu_sub = mu_all[mask]
        expo_sub = expo_all[mask]
        sub_lambda_bar = float(np.sum(y_sub) / max(float(np.sum(expo_sub)), 1e-12))

        x_min, x_max = brackets[0][0], brackets[-1][1]
        pts_x: list[float] = []
        pts_y: list[float] = []

        for low, high in brackets:
            in_band = (raw_vals >= low - 0.5) & (raw_vals <= high + 0.5)
            band_expo = float(np.sum(expo_sub[in_band]))
            if band_expo > 0.0:
                band_freq = float(np.sum(y_sub[in_band]) / band_expo)
                # Pour veh_power (grille large), espacement de 3 kW pour la lisibilité des points bleus
                step = 3 if col == "veh_power" else 1
                for val_int in range(low, high + 1, step):
                    pts_x.append(float(val_int))
                    pts_y.append(band_freq)

        grid = np.linspace(float(x_min), float(x_max), 250)
        eta_vals = np.asarray(eta_fn(grid), dtype=np.float64)
        # Ancrage de la courbe GLM paramétrique pour que sa moyenne pondérée coïncide avec la sous-population
        raw_clamped = np.clip(raw_vals, float(x_min), float(x_max))
        rel_obs = np.exp(np.asarray(eta_fn(raw_clamped), dtype=np.float64))
        mean_rel = float(np.sum(expo_sub * rel_obs) / max(float(np.sum(expo_sub)), 1e-12))
        glm_curve = sub_lambda_bar * (np.exp(eta_vals) / max(mean_rel, 1e-12))

        # Prédiction marginale lissée de M_final par tranche (prenant en compte toutes les covariables corrélées)
        marg_x: list[float] = []
        marg_y: list[float] = []
        for low, high in brackets:
            in_band = (raw_vals >= low - 0.5) & (raw_vals <= high + 0.5)
            band_expo = float(np.sum(expo_sub[in_band]))
            if band_expo > 0.0:
                marg_x.append(0.5 * (low + high))
                marg_y.append(float(np.sum(mu_sub[in_band]) / band_expo))

        ax.axhline(sub_lambda_bar, color="#222222", lw=1.0, ls="--", label=f"Fréquence moyenne ({sub_lambda_bar:.3f})")
        ax.plot(
            pts_x,
            pts_y,
            "o",
            color="#0000FF",
            ms=4.5,
             label="Fréquence observée par tranche (paliers)",
        )
        ax.plot(grid, glm_curve, "-", color="#E60000", lw=2.2, label="Courbe GLM M_final (effet propre)")
        ax.plot(
            marg_x,
            marg_y,
            "s:",
            color="#009E73",
            lw=1.4,
            ms=4.5,
            label="Prédiction marginale M_final par tranche",
        )

        ax.set_xlim(x_min - 1.0, x_max + 1.0)
        y_top = max(max(pts_y, default=0.10), float(np.max(glm_curve)), 0.10) * 1.18
        ax.set_ylim(0.0, min(max(y_top, 0.115), 0.25))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Fréquence annuelle (sinistres / AP)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _plot_categorical_frequency_profiles(
    dataset: PolicyDataset,
    resid_extra: dict[str, Any],
    path: Path,
) -> None:
    """Trace l'adéquation observé (bleu) vs prédit GLM M_final (rouge) sur les variables catégorielles."""
    y_all = np.asarray(resid_extra["y"], dtype=np.float64)
    mu_all = np.asarray(resid_extra["mu"], dtype=np.float64)
    expo_all = np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64)
    phi_p = float(resid_extra["phi_pearson"])
    lambda_bar = float(np.sum(y_all) / max(float(np.sum(expo_all)), 1e-12))

    cat_specs = [
        ("veh_fuel", "(a) Carburant du véhicule (veh_fuel)"),
        ("veh_use", "(b) Usage du véhicule (veh_use)"),
        ("driv_y_add_flg", "(c) Second conducteur déclaré (driv_y_add_flg)"),
        ("flg_missing_ycf", "(d) Historique bonus/sinistres manquant (flg_missing_ycf)"),
        ("admi_risk_year", "(e) Année d'exercice du risque (admi_risk_year)"),
        ("geo_postcode_2digits", "(f) Zones postales retenues vs Référence (geo_postcode_2digits)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5))
    plt.subplots_adjust(wspace=0.26, hspace=0.36)

    kept_geo = set(M_FINAL_KEPT_LEVELS["geo_postcode_2digits"])

    for ax, (col, title) in zip(axes.flat, cat_specs):
        raw_col = dataset.column_array(col)
        if col in ("driv_y_add_flg", "flg_missing_ycf", "admi_risk_year"):
            labels_arr = np.array(
                [
                    "Missing" if math.isnan(float(v)) else str(int(round(float(v))))
                    for v in raw_col
                ],
                dtype=object,
            )
        elif col == "geo_postcode_2digits":
            labels_arr = np.array(
                [
                    "Autres (Réf.)"
                    if math.isnan(float(v)) or str(int(round(float(v)))) not in kept_geo
                    else str(int(round(float(v))))
                    for v in raw_col
                ],
                dtype=object,
            )
        else:
            labels_arr = np.array([str(v) for v in raw_col], dtype=object)

        df_cat = (
            pd.DataFrame({"lvl": labels_arr, "y": y_all, "mu": mu_all, "expo": expo_all})
            .groupby("lvl", observed=True)
            .agg(y_sum=("y", "sum"), mu_sum=("mu", "sum"), expo_sum=("expo", "sum"))
            .reset_index()
        )
        if col == "admi_risk_year":
            df_cat = df_cat.sort_values("lvl").reset_index(drop=True)
        else:
            df_cat = df_cat.sort_values("expo_sum", ascending=False).reset_index(drop=True)

        x_idx = np.arange(len(df_cat))
        obs_f = df_cat["y_sum"].to_numpy() / np.maximum(df_cat["expo_sum"].to_numpy(), 1e-12)
        pred_f = df_cat["mu_sum"].to_numpy() / np.maximum(df_cat["expo_sum"].to_numpy(), 1e-12)
        se_f = np.sqrt(np.maximum(phi_p * df_cat["y_sum"].to_numpy(), 1.0)) / np.maximum(
            df_cat["expo_sum"].to_numpy(), 1e-12
        )

        ax_bg = ax.twinx()
        ax_bg.bar(x_idx, df_cat["expo_sum"].to_numpy(), color="#56B4E9", alpha=0.20, width=0.55)
        ax_bg.set_yticks([])
        ax.set_zorder(ax_bg.get_zorder() + 1)
        ax.patch.set_visible(False)

        ax.axhline(lambda_bar, color="#222222", lw=1.0, ls="--", label=f"Fréquence moyenne ({lambda_bar:.3f})")
        ax.errorbar(
            x_idx,
            obs_f,
            yerr=1.96 * se_f,
            fmt="o",
            color="#0000FF",
            ecolor="#56B4E9",
            elinewidth=1.4,
            capsize=3.5,
            ms=6,
            label="Fréquence observée (+/- IC 95 %)",
        )
        ax.plot(x_idx, pred_f, "s-", color="#E60000", lw=1.8, ms=5.5, label="Fréquence prédite GLM M_final")

        ax.set_xticks(x_idx)
        ax.set_xticklabels(
            df_cat["lvl"].tolist(),
            rotation=30 if len(df_cat) > 5 else 0,
            ha="right" if len(df_cat) > 5 else "center",
            fontsize=8.5,
        )
        ax.set_ylabel("Fréquence annuelle (sinistres / AP)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=9,
        frameon=True,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Exécute la sélection séquentielle et les diagnostics (numériques et visuels) du GLM de fréquence."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default=str(PROJECT_ROOT / "Data" / "sample_auto_ulb.csv"))
    parser.add_argument("--outdir", "-o", default=str(PROJECT_ROOT / "outputs" / "frequence_glm"))
    args, _ = parser.parse_known_args()

    csv_path = Path(args.input)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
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

    # Prétraitement sans fuite de données calibré uniquement sur train_ds (chaîne standard unifiée à 5 étapes)
    fitted_transformers = []
    train_ds = raw_train_ds.copy()
    for tr in _transformers():
        ftr = tr.fit(train_ds)
        fitted_transformers.append(ftr)
        train_ds = ftr.transform_dataset(train_ds)
    imputer = next(ftr for ftr in fitted_transformers if isinstance(ftr, MissingValueImputer))

    n_obs = float(train_ds.size())
    n_missing_ycf = int(np.sum(train_ds.column_array("flg_missing_ycf")))
    print(
        f"Prétraitement appliqué sur train_ds : écrêtage âge [18, 80], écrêtage quantiles, "
        f"plafonnement véhicule <= 25 ans, harmonisation catégorielle (seuil 100 AP), imputation médiane "
        f"(années sans sinistre = {imputer.median_claim_free_years:.1f} ans, "
        f"âge second conducteur = {imputer.median_young_driver_age:.1f} ans)."
    )
    print(
        f"Indicateur flg_missing_ycf conservé après imputation : {n_missing_ycf:,} polices "
        f"({n_missing_ycf / n_obs * 100.0:.2f} %) - ajouté comme effet principal dès la Phase 2."
    )
    print(
        "Validation croisée : chaîne standard à 5 transformateurs ré-ajustés dans chaque pli "
        "sur raw_train_ds (zéro fuite, cache OOF partagé)."
    )

    # Définition des 8 spécifications (M0 + 7 spécifications GLM partagées avec run_frequency_glm_phases.py)
    phase_models = _glm_phase_models()
    descriptions = {
        "M1": "Phase 1 : Conducteur + Véhicule linéaire",
        "M1_quad": "Phase 1 + Âge du conducteur quadratique",
        "M2": "Phase 2 : Ajout Contrat + Historique (+ flg_missing_ycf) + Année",
        "M3": "Phase 3 : Ajout Géographie (code postal 2 chiffres)",
        "M3_inter": "Phase 3 + Interactions métier et structurelles",
        "M_vars": "Sélection de variables (sans regroupement des modalités)",
        "M_final": "Modèle final épuré : sélection & regroupement des modalités",
    }
    specifications: list[tuple[str, str, Any]] = [
        (
            "M0",
            "Modèle nul homogène (exposition seule)",
            BaselineExposureFrequencyModel(phase=ModelingPhase.PHASE_1_DRIVER_VEHICLE),
        ),
        *((code, descriptions[code], spec) for code, spec in phase_models.items()),
    ]

    fitted_models: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    m0_diag_store: dict[str, float] = {}
    m_final_oof: np.ndarray | None = None

    print(f"\n1. AJUSTEMENT DES {len(specifications)} MODÈLES ET VALIDATION CROISÉE À 5 PLIS...")
    prepared_folds = prepare_cv_folds(
        raw_train_ds,
        n_splits=5,
        transformers=_transformers(),
        strategy="stratified_kfold",
        random_state=42,
    )
    cache_dir = resolve_oof_cache_dir(out_dir)
    for code, label, spec in specifications:
        fitted = spec.fit(train_ds)
        model_key = {"M0": "M0", "M_final": "M_final"}.get(code, f"GLM_{code}")
        if code == "M_final":
            cv_report, m_final_oof, _ = cached_cross_validate_with_oof(
                spec,
                raw_train_ds.copy(),
                cache_dir=cache_dir,
                model_key=model_key,
                n_splits=5,
                transformers=_transformers(),
                random_state=42,
                prepared_folds=prepared_folds,
            )
        else:
            cv_report = cached_cross_validate(
                spec,
                raw_train_ds.copy(),
                cache_dir=cache_dir,
                model_key=model_key,
                n_splits=5,
                transformers=_transformers(),
                strategy="stratified_kfold",
                random_state=42,
                prepared_folds=prepared_folds,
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
                "AICC": float(diag["aicc"]),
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

    # 2. Tests d'hypothèses emboîtés séquentiels (+ simplification en deux étapes M_final -> M_vars -> M3_inter)
    nested_pairs = [
        ("M0", "M1"),
        ("M1", "M1_quad"),
        ("M1_quad", "M2"),
        ("M2", "M3"),
        ("M3", "M3_inter"),
        ("M_vars", "M3_inter"),
        ("M_final", "M_vars"),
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

    # Lecture des tests de simplification en deux étapes : M_vars -> M3_inter puis M_final -> M_vars
    nested_by_label = nested_df.set_index("Comparaison")
    for comp_label, step_desc in (
        ("M_vars -> M3_inter", "retrait des variables mécaniques/marque/places/type et 4 interactions"),
        ("M_final -> M_vars", "regroupement des zones postales, carburant et usage dans la référence"),
        ("M_final -> M3_inter", "simplification globale M_final vs M3_inter"),
    ):
        row_c = nested_by_label.loc[comp_label]
        verdict = "H0 non rejetée au seuil 5 % : simplification acceptée" if row_c["p-value F (QP)"] > 0.05 else "H0 rejetée au seuil 5 %"
        print(
            f"\n=> Test {comp_label} ({step_desc}) : "
            f"Delta df = {int(row_c['Delta df'])}, F(QP) = {row_c['Stat F (Quasi-Poisson)']:.4f}, "
            f"p-value = {row_c['p-value F (QP)']:.4f} ({verdict})."
        )
        print(
            f"   Gains du modèle restreint : AIC {-row_c['Delta AIC']:+,.2f} | "
            f"AICC {-row_c['Delta AICC']:+,.2f} | BIC {-row_c['Delta BIC']:+,.2f} | "
            f"Déviance CV {-row_c['Delta CV']:+.6f} (négatif = restreint meilleur)."
        )

    # 3. Test individuel de chaque interaction candidate au-dessus de M3
    # Note : veh_years_claim_free x flg_missing_ycf n'est plus testée, car strictement colinéaire
    # à l'effet principal flg_missing_ycf (veh_years_claim_free = constante imputée si flg = 1).
    interaction_labels = (
        "Borne d'âge : driv_m_age * flg_driv_m_age",
        "Jeune conducteur x Puissance : driv_m_age * veh_power",
        "Âge conducteur x Âge véhicule : driv_m_age * veh_age",
        "Utilitaire x Usage pro : veh_type[van] * veh_use[pro]",
        "Jeunes < 25 ans x COVID 2021 : u25 * year_2021",
    )
    candidate_interactions: list[tuple[str, tuple[str, str]]] = list(
        zip(interaction_labels, CANDIDATE_INTERACTIONS)
    )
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
    merged = final_diag["merged_category_levels"]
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
        f"-> M_vars = {fitted_models['M_vars'].diagnostics_summary()['n_params']} "
        f"-> M_final = {final_diag['n_params']}"
    )

    # 5. Diagnostics de surdispersion de Cameron-Trivedi, équilibre OOF et stabilité annuelle
    ct_nb1 = final_diag["cameron_trivedi_nb1"]
    ct_nb2 = final_diag["cameron_trivedi_nb2"]

    print("\n" + "-" * 100)
    print("DIAGNOSTICS DE SURDISPERSION (CAMERON-TRIVEDI), ÉQUILIBRE OOF ET RÉFÉRENCES - M_final")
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
    if m_final_oof is not None:
        oof_balance = float(np.sum(raw_train_ds.column_array("claim_number")) / np.sum(m_final_oof))
        oof_by_yr = oof_deviance_by_year(raw_train_ds, m_final_oof)
        yr_str = " | ".join(f"{yr}: {dev:.6f}" for yr, dev in oof_by_yr.items())
        print(f"Ratio d'équilibre OOF global (sum N / sum mu_oof) : {oof_balance:.6f}")
        print(f"Déviance OOF par exercice (2021-2024)             : {yr_str}")

    # 6. Résidus de Pearson et de déviance du modèle final
    resid_table, resid_extra = final_model.residuals_summary(train_ds)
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

    # 8. Export des tableaux CSV et génération des figures de diagnostic visuel du GLM
    print("\n" + "-" * 100)
    print(f"GÉNÉRATION DES DIAGNOSTICS VISUELS DU GLM DANS : {out_dir}")
    print("-" * 100)
    summary_df.to_csv(out_dir / "tableau_selection_sequentielle_glm.csv", sep=";", index=False, encoding="utf-8")
    nested_df.to_csv(out_dir / "tests_emboites_glm.csv", sep=";", index=False, encoding="utf-8")
    inter_df.to_csv(out_dir / "tests_interactions_glm.csv", sep=";", index=False, encoding="utf-8")
    rel_df.to_csv(out_dir / "relativites_m_final_glm.csv", sep=";", index=False, encoding="utf-8")
    resid_table.to_csv(out_dir / "residus_m_final_glm.csv", sep=";", index=True, index_label="type_residu", encoding="utf-8")

    fig1_path = out_dir / "fig_glm_selection_sequentielle.png"
    fig2_path = out_dir / "fig_glm_relativites_et_interactions.png"
    fig3_path = out_dir / "fig_glm_diagnostics_residus_calibration.png"
    fig4_path = out_dir / "fig_glm_profils_variables_continues.png"
    fig5_path = out_dir / "fig_glm_profils_variables_categorielles.png"

    _plot_sequential_selection(summary_df, fig1_path)
    _plot_relativities_and_effects(final_model, rel_df, train_ds, fig2_path)
    _plot_residuals_and_calibration(
        final_model,
        train_ds,
        resid_extra,
        fig3_path,
        oof_predictions=m_final_oof,
    )
    _plot_continuous_frequency_profiles(final_model, train_ds, resid_extra, fig4_path)
    _plot_categorical_frequency_profiles(train_ds, resid_extra, fig5_path)

    for p in (fig1_path, fig2_path, fig3_path, fig4_path, fig5_path):
        print(f"   [FIGURE CRÉÉE] {p}")
    print("=" * 100)


if __name__ == "__main__":
    main()