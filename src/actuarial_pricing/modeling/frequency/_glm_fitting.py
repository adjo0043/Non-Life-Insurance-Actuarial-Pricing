"""Estimation numérique, diagnostics statistiques et tests emboîtés du GLM de fréquence."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Optional

import numpy as np
import pandas as pd
import scipy.special
import scipy.stats
import statsmodels.api as sm


def _scaled_rank(x: np.ndarray) -> int:
    """Rang de la matrice de design, chaque colonne non nulle étant ramenée à une norme de 1."""
    if x.size == 0:
        return 0
    norms = np.linalg.norm(x, axis=0)
    nonzero = norms > 0.0
    if not np.any(nonzero):
        return 0
    if x.shape[0] > 2 * x.shape[1] and bool(np.all(nonzero)):
        inv_norms = 1.0 / norms
        gram = (x.T @ x) * np.outer(inv_norms, inv_norms)
        evals = np.linalg.eigvalsh(gram)
        if evals.size and evals[-1] > 0.0 and evals[0] > 1e-10 * evals[-1]:
            return int(x.shape[1])
    x_norm = x / np.where(nonzero, norms, 1.0)
    if x_norm.shape[0] > 2 * x_norm.shape[1]:
        r = np.linalg.qr(x_norm, mode="r")
        s = np.linalg.svd(r, compute_uv=False)
        if s.size == 0:
            return 0
        tol = float(s.max()) * max(x_norm.shape) * float(np.finfo(x_norm.dtype).eps)
        return int(np.sum(s > tol))
    return int(np.linalg.matrix_rank(x_norm))


def _cameron_trivedi_regressions(
    y: np.ndarray,
    mu_hat: np.ndarray,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Calcule les tests de surdispersion de Cameron-Trivedi (NB1 et NB2) sur (y, mu_hat)."""
    n = max(int(y.size), 1)
    mu_safe = np.maximum(mu_hat, 1e-12)
    z = ((y - mu_safe) ** 2 - y) / mu_safe

    # Régression auxiliaire NB1 : z = alpha * 1 + erreur
    alpha_nb1 = float(np.mean(z))
    if n > 1:
        resid_nb1 = z - alpha_nb1
        se_nb1 = float(math.sqrt(max(float(np.sum(resid_nb1**2)) / (n * (n - 1)), 1e-24)))
    else:
        se_nb1 = 1.0
    t_nb1 = float(alpha_nb1 / se_nb1)
    p_nb1 = float(scipy.stats.norm.sf(t_nb1))

    # Régression auxiliaire NB2 : z = alpha * mu_hat + erreur
    denom_nb2 = max(float(np.sum(mu_safe**2)), 1e-24)
    alpha_nb2 = float(np.sum(mu_safe * z) / denom_nb2)
    if n > 1:
        resid_nb2 = z - alpha_nb2 * mu_safe
        s2_nb2 = float(np.sum(resid_nb2**2)) / (n - 1)
        se_nb2 = float(math.sqrt(max(s2_nb2 / denom_nb2, 1e-24)))
    else:
        se_nb2 = 1.0
    t_nb2 = float(alpha_nb2 / se_nb2)
    p_nb2 = float(scipy.stats.norm.sf(t_nb2))

    return (
        (alpha_nb1, se_nb1, t_nb1, p_nb1),
        (alpha_nb2, se_nb2, t_nb2, p_nb2),
    )


def _fit_penalized_poisson_irls(
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    *,
    l2_penalty: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Ajuste un GLM de Poisson par IRLS régularisé L2 pour garantir la stabilité numérique."""
    _, p = X.shape
    beta = np.zeros(p, dtype=np.float64)
    total_y = float(np.sum(y))
    total_exp = float(np.sum(np.exp(np.clip(offset, -30.0, 30.0))))
    if total_y > 0.0 and total_exp > 0.0:
        beta[0] = math.log(max(total_y / total_exp, 1e-8))

    pen_val = float(l2_penalty) if l2_penalty > 0.0 else 1e-5
    pen_diag = np.full(p, pen_val, dtype=np.float64)
    pen_diag[0] = 0.0
    diag_idx = np.diag_indices(p)

    def _objective(b: np.ndarray) -> float:
        eta_loc = np.clip(X @ b + offset, -25.0, 25.0)
        mu_loc = np.exp(eta_loc)
        ll = float(np.sum(y * eta_loc - mu_loc))
        pen = 0.5 * float(np.dot(pen_diag, b * b))
        return -ll + pen

    obj_curr = _objective(beta)
    for _ in range(max(max_iter, 25)):
        eta = np.clip(X @ beta + offset, -25.0, 25.0)
        mu = np.exp(eta)
        grad = X.T @ (y - mu) - pen_diag * beta
        H = (X.T * mu) @ X
        H[diag_idx] += pen_diag
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]

        step_scale = 1.0
        beta_next = beta + step
        while step_scale > 1e-6 and _objective(beta_next) > obj_curr + 1e-7:
            step_scale *= 0.5
            beta_next = beta + step_scale * step

        diff = float(np.max(np.abs(beta_next - beta)))
        beta = beta_next
        obj_curr = _objective(beta)
        if diff < tol:
            break

    eta_final = np.clip(X @ beta + offset, -25.0, 25.0)
    mu_final = np.maximum(np.exp(eta_final), 1e-12)
    info_mat = (X.T * mu_final) @ X
    info_mat[diag_idx] += pen_diag
    try:
        cov_poisson = np.linalg.inv(info_mat)
    except np.linalg.LinAlgError:
        cov_poisson = np.linalg.pinv(info_mat)
    se_poisson = np.sqrt(np.maximum(np.diag(cov_poisson), 1e-12))
    return beta, se_poisson


def compute_aicc(aic: float, n_params: float, n_obs: float) -> float:
    """Calcule le critère AICC : AIC + 2p(p+1) / (n - p - 1)."""
    denom = float(n_obs) - float(n_params) - 1.0
    return float(aic + (2.0 * n_params * (n_params + 1.0)) / denom) if denom > 0.0 else math.inf


def fit_poisson_glm_backend(
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    term_names: tuple[str, ...],
    schema: Mapping[str, Any],
    *,
    alpha: float,
    max_iter: int,
    tol: float,
) -> tuple[MappingProxyType[str, Any], float]:
    """Estime le GLM de Poisson/Quasi-Poisson et assemble son dictionnaire backend immuable."""
    n, p = X.shape
    beta: Optional[np.ndarray] = None
    se_poisson: Optional[np.ndarray] = None
    solver_used = "penalized_irls_fallback"

    # Ajustement via statsmodels.api.GLM lorsque le problème est non pénalisé et de plein rang
    rank_x = _scaled_rank(X) if (alpha == 0.0 and n > p) else p
    if alpha == 0.0 and n > p and rank_x == p:
        try:
            glm_mod = sm.GLM(
                y,
                X,
                family=sm.families.Poisson(link=sm.families.links.Log()),
                offset=offset,
            )
            res = glm_mod.fit(maxiter=max_iter, tol=tol)
            b_cand = np.asarray(res.params, dtype=np.float64)
            se_cand = np.asarray(res.bse, dtype=np.float64)
            if (
                bool(getattr(res, "converged", True))
                and np.all(np.isfinite(b_cand))
                and np.all(np.isfinite(se_cand))
                and np.all(se_cand > 0.0)
                and float(np.max(np.abs(b_cand))) < 25.0
            ):
                beta = b_cand
                se_poisson = se_cand
                solver_used = "statsmodels_irls"
        except Exception:
            beta = None
            se_poisson = None

    # Repli numérique robuste (IRLS avec régularisation L2 légère)
    if beta is None or se_poisson is None:
        fallback_l2 = float(alpha) if alpha > 0.0 else 1e-5
        beta, se_poisson = _fit_penalized_poisson_irls(
            X,
            y,
            offset,
            l2_penalty=fallback_l2,
            max_iter=max_iter,
            tol=tol,
        )
        solver_used = "penalized_irls_fallback"
        if alpha == 0.0:
            warnings.warn(
                "Matrice de design de rang déficient ou non-convergence IRLS : repli sur IRLS pénalisé L2.",
                RuntimeWarning,
                stacklevel=2,
            )

    eta_hat = np.clip(X @ beta + offset, -30.0, 30.0)
    mu_hat = np.clip(np.exp(eta_hat), 1e-12, None)

    # Déviance du modèle et déviance nulle
    pos_mask = y > 0.0
    dev_terms = np.zeros(n, dtype=np.float64)
    dev_terms[pos_mask] = y[pos_mask] * np.log(y[pos_mask] / mu_hat[pos_mask])
    deviance = float(max(0.0, 2.0 * np.sum(dev_terms - (y - mu_hat))))
    mean_deviance = float(deviance / max(n, 1))

    # Le modèle nul garde le même offset que le modèle ajusté et n'estime qu'une constante
    exp_offset = np.exp(np.clip(offset, -30.0, 30.0))
    mu_0 = np.clip(exp_offset * (float(np.sum(y)) / max(float(np.sum(exp_offset)), 1e-12)), 1e-12, None)
    null_terms = np.zeros(n, dtype=np.float64)
    null_terms[pos_mask] = y[pos_mask] * np.log(y[pos_mask] / mu_0[pos_mask])
    null_deviance = float(max(0.0, 2.0 * np.sum(null_terms - (y - mu_0))))

    # Log-vraisemblance, AIC, AICC, BIC et R2 de McFadden
    log_fact_y = scipy.special.gammaln(y + 1.0)
    log_likelihood = float(np.sum(y * np.log(mu_hat) - mu_hat - log_fact_y))
    null_log_likelihood = float(np.sum(y * np.log(mu_0) - mu_0 - log_fact_y))
    pseudo_r2_mcfadden = (
        float(1.0 - (log_likelihood / null_log_likelihood))
        if abs(null_log_likelihood) > 1e-12
        else 0.0
    )

    eff_p = rank_x if (alpha == 0.0 and solver_used == "penalized_irls_fallback" and rank_x < p) else p
    df_model = int(max(eff_p - 1, 0))
    df_resid = int(max(n - eff_p, 1))
    phi_pearson = float(np.sum(((y - mu_hat) ** 2) / mu_hat) / df_resid)
    aic = float(-2.0 * log_likelihood + 2.0 * p)
    aicc = compute_aicc(aic, float(p), float(n))
    bic = float(-2.0 * log_likelihood + p * math.log(max(n, 1)))

    # Inférence sous Poisson (phi = 1) et Quasi-Poisson (phi = phi_pearson)
    se_poisson_safe = np.maximum(se_poisson, 1e-12)
    se_quasipoisson = se_poisson_safe * math.sqrt(max(phi_pearson, 1e-12))
    z_values_poisson = beta / se_poisson_safe
    p_values_poisson = 2.0 * scipy.stats.norm.sf(np.abs(z_values_poisson))
    t_values_quasipoisson = beta / np.maximum(se_quasipoisson, 1e-12)
    p_values_quasipoisson = 2.0 * scipy.stats.t.sf(np.abs(t_values_quasipoisson), df=df_resid)
    relativities = np.exp(np.clip(beta, -30.0, 30.0))

    # Tests de surdispersion de Cameron-Trivedi (NB1 et NB2)
    ct_nb1, ct_nb2 = _cameron_trivedi_regressions(y, mu_hat)

    sum_y = float(np.sum(y))
    sum_mu = float(np.sum(mu_hat))
    balance_factor = float(sum_y / sum_mu) if sum_y > 0.0 and sum_mu > 0.0 else 1.0

    for arr in (
        beta,
        se_poisson_safe,
        se_quasipoisson,
        z_values_poisson,
        p_values_poisson,
        t_values_quasipoisson,
        p_values_quasipoisson,
        relativities,
    ):
        arr.flags.writeable = False

    coefficients_map = MappingProxyType(dict(zip(term_names, map(float, beta.tolist()))))

    backend_data: dict[str, Any] = {
        **schema,
        "term_names": term_names,
        "beta": beta,
        "coefficients": coefficients_map,
        "relativities": relativities,
        "std_errors_poisson": se_poisson_safe,
        "std_errors_quasipoisson": se_quasipoisson,
        "z_values_poisson": z_values_poisson,
        "p_values_poisson": p_values_poisson,
        "t_values_quasipoisson": t_values_quasipoisson,
        "p_values_quasipoisson": p_values_quasipoisson,
        "deviance": deviance,
        "mean_deviance": mean_deviance,
        "null_deviance": null_deviance,
        "log_likelihood": log_likelihood,
        "null_log_likelihood": null_log_likelihood,
        "pseudo_r2_mcfadden": pseudo_r2_mcfadden,
        "phi_pearson": phi_pearson,
        "aic": aic,
        "aicc": aicc,
        "bic": bic,
        "df_model": df_model,
        "df_resid": df_resid,
        "n_obs": int(n),
        "n_params": int(p),
        "cameron_trivedi_nb1": ct_nb1,
        "cameron_trivedi_nb2": ct_nb2,
        "balance_factor": balance_factor,
        "solver_used": solver_used,
    }
    return MappingProxyType(backend_data), float(phi_pearson)


def build_relativity_dataframe(
    backend: Mapping[str, Any],
    *,
    use_quasipoisson: bool = True,
) -> pd.DataFrame:
    """Construit la table des coefficients, relativités exp(beta) et intervalles de confiance à 95 %."""
    beta: np.ndarray = backend["beta"]
    relativities: np.ndarray = backend["relativities"]
    se_p: np.ndarray = backend["std_errors_poisson"]
    pval_p: np.ndarray = backend["p_values_poisson"]
    se_qp: np.ndarray = backend["std_errors_quasipoisson"]
    pval_qp: np.ndarray = backend["p_values_quasipoisson"]
    se_ci = se_qp if use_quasipoisson else se_p
    # Quantile de Student en Quasi-Poisson, comme pour les p-valeurs ; quantile normal sinon.
    df_resid = float(backend.get("df_resid", np.inf))
    z_crit = float(scipy.stats.t.ppf(0.975, df=df_resid)) if use_quasipoisson else 1.959963984540054
    ci_low = np.exp(np.clip(beta - z_crit * se_ci, -30.0, 30.0))
    ci_high = np.exp(np.clip(beta + z_crit * se_ci, -30.0, 30.0))
    return pd.DataFrame(
        {
            "term": list(backend["term_names"]),
            "coef": beta.copy(),
            "relativity": relativities.copy(),
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "std_err_poisson": se_p.copy(),
            "p_value_poisson": pval_p.copy(),
            "std_err_qp": se_qp.copy(),
            "p_value_qp": pval_qp.copy(),
        }
    )


def build_diagnostics_summary(backend: Mapping[str, Any]) -> dict[str, Any]:
    """Renvoie un dictionnaire récapitulatif des diagnostics statistiques du GLM."""
    merged_raw = backend.get("merged_category_levels", {})
    merged_formatted = {
        str(col): (str(base_lvl), tuple(sorted(str(lvl) for lvl in kept)))
        for col, (base_lvl, kept) in merged_raw.items()
    }
    aic_val = float(backend["aic"])
    n_obs = int(backend["n_obs"])
    n_params = int(backend["n_params"])
    aicc_val = float(backend["aicc"]) if "aicc" in backend else compute_aicc(aic_val, float(n_params), float(n_obs))
    return {
        "n_obs": n_obs,
        "n_params": n_params,
        "df_model": int(backend["df_model"]),
        "df_resid": int(backend["df_resid"]),
        "log_likelihood": float(backend["log_likelihood"]),
        "null_deviance": float(backend["null_deviance"]),
        "deviance": float(backend["deviance"]),
        "mean_deviance": float(backend["mean_deviance"]),
        "pseudo_r2_mcfadden": float(backend["pseudo_r2_mcfadden"]),
        "phi_pearson": float(backend["phi_pearson"]),
        "aic": aic_val,
        "aicc": aicc_val,
        "bic": float(backend["bic"]),
        "balance_factor": float(backend["balance_factor"]),
        "cameron_trivedi_nb1": tuple(backend["cameron_trivedi_nb1"]),
        "cameron_trivedi_nb2": tuple(backend["cameron_trivedi_nb2"]),
        "base_levels": dict(backend["base_levels"]),
        "merged_category_levels": merged_formatted,
        "solver_used": str(backend.get("solver_used", "statsmodels_irls")),
    }


def compute_residuals_summary(
    y: np.ndarray,
    mu: np.ndarray,
    df_resid: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calcule les résidus de Pearson r_i^P et de déviance r_i^D ainsi que leurs statistiques."""
    y_arr = np.asarray(y, dtype=np.float64)
    mu_arr = np.maximum(np.asarray(mu, dtype=np.float64), 1e-12)
    r_p = (y_arr - mu_arr) / np.sqrt(mu_arr)
    pos = y_arr > 0.0
    ylogy = np.zeros_like(y_arr)
    ylogy[pos] = y_arr[pos] * np.log(y_arr[pos] / mu_arr[pos])
    unit_dev = np.maximum(2.0 * (ylogy - (y_arr - mu_arr)), 0.0)
    r_d = np.sign(y_arr - mu_arr) * np.sqrt(unit_dev)

    def _stats(r: np.ndarray) -> dict[str, float]:
        return {
            "Moyenne": float(np.mean(r)),
            "Écart-type": float(np.std(r, ddof=1)) if r.size > 1 else 0.0,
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
    df_r = max(float(df_resid), 1.0)
    extra: dict[str, Any] = {
        "pearson_chi2": float(np.sum(r_p**2)),
        "deviance": float(np.sum(r_d**2)),
        "phi_pearson": float(np.sum(r_p**2) / df_r),
        "phi_deviance": float(np.sum(r_d**2) / df_r),
        "df_resid": df_r,
        "r_pearson": r_p,
        "r_deviance": r_d,
        "y": y_arr,
        "mu": mu_arr,
    }
    return table, extra


def compare_nested_glm_backends(
    small_backend: Mapping[str, Any],
    large_backend: Mapping[str, Any],
    large_dispersion: Optional[float],
) -> dict[str, float]:
    """Compare deux GLM emboîtés par test du rapport de déviance (Chi2 Poisson & F Quasi-Poisson)."""
    if int(small_backend["n_obs"]) != int(large_backend["n_obs"]):
        raise ValueError("both models must be fitted on the same policies")

    delta_df = float(large_backend["df_model"] - small_backend["df_model"])
    if delta_df <= 0.0:
        raise ValueError(
            f"larger_model must have strictly more degrees of freedom than the smaller model (delta_df={delta_df})"
        )
    delta_deviance = float(small_backend["deviance"] - large_backend["deviance"])

    if delta_deviance > 0.0:
        chi2_p_value = float(scipy.stats.chi2.sf(delta_deviance, df=delta_df))
    else:
        chi2_p_value = 1.0

    phi_1 = max(float(large_dispersion or large_backend["phi_pearson"]), 1e-12)
    df_resid_1 = max(float(large_backend["df_resid"]), 1.0)
    f_stat_qp = float((max(delta_deviance, 0.0) / delta_df) / phi_1)
    f_p_value_qp = (
        float(scipy.stats.f.sf(f_stat_qp, dfn=delta_df, dfd=df_resid_1))
        if f_stat_qp > 0.0
        else 1.0
    )

    delta_aic = float(large_backend["aic"] - small_backend["aic"])
    delta_bic = float(large_backend["bic"] - small_backend["bic"])

    return {
        "delta_df": delta_df,
        "delta_deviance": delta_deviance,
        "chi2_p_value": chi2_p_value,
        "f_stat_qp": f_stat_qp,
        "f_p_value_qp": f_p_value_qp,
        "delta_aic": delta_aic,
        "delta_bic": delta_bic,
    }
