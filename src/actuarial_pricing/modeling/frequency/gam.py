"""Modèle additif généralisé (GAM) de Poisson pour la fréquence, à splines cubiques pénalisées."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Optional, Self

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.special
import scipy.stats
from scipy.interpolate import BSpline

if __name__ == "__main__" and __package__ is None:
    _SRC_DIR = str(Path(__file__).resolve().parents[3])
    if _SRC_DIR not in sys.path:
        sys.path.insert(0, _SRC_DIR)

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import CONTROL_AND_INDICATOR_FEATURES
from actuarial_pricing.modeling.frequency._glm_fitting import compute_aicc
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel

__all__ = ["DEFAULT_SMOOTH_TERMS", "GAMFrequencyModel", "PoissonGAMFrequencyModel", "SmoothTerm"]

_DEFAULT_LOG10_LAMBDA_GRID: Final[tuple[float, ...]] = tuple(np.round(np.arange(-3.0, 7.01, 0.5), 2))
_Z95: Final[float] = 1.959963984540054


@dataclass(frozen=True)
class SmoothTerm:
    """Terme lisse s(feature) ou s(feature, by=by).

    Args:
        feature: Variable continue lissée, aussi présente en linéaire dans la partie GLM.
        n_basis: Nombre de fonctions de base B-splines.
        degree: Degré des B-splines (3 pour des splines cubiques).
        penalty_order: Ordre des différences pénalisées (2 pour la courbure).
        by: Indicatrice 0/1 qui multiplie le terme, ou None.
    """

    feature: str
    n_basis: int = 20
    degree: int = 3
    penalty_order: int = 2
    by: Optional[str] = None

    def __post_init__(self) -> None:
        if not (isinstance(self.feature, str) and self.feature):
            raise ValueError(f"feature must be a non-empty str, got {self.feature!r}")
        for name, val in (("degree", self.degree), ("penalty_order", self.penalty_order)):
            if not (isinstance(val, int) and not isinstance(val, bool) and val >= 1):
                raise ValueError(f"{name} must be an int >= 1, got {val!r}")
        if not (isinstance(self.n_basis, int) and not isinstance(self.n_basis, bool) and self.n_basis >= self.degree + 3):
            raise ValueError(f"n_basis must be an int >= degree + 3, got {self.n_basis!r}")
        if self.penalty_order >= self.n_basis:
            raise ValueError("penalty_order must be < n_basis")
        if self.by is not None and not (isinstance(self.by, str) and self.by and self.by != self.feature):
            raise ValueError(f"by must be None or a column name different from feature, got {self.by!r}")

    @property
    def name(self) -> str:
        """Nom du terme, par exemple s(driv_m_age) ou s(driv_m_age, by=flg_driv_m_age)."""
        return f"s({self.feature})" if self.by is None else f"s({self.feature}, by={self.by})"


DEFAULT_SMOOTH_TERMS: Final[tuple[SmoothTerm, ...]] = (SmoothTerm("driv_m_age"), SmoothTerm("veh_age"), SmoothTerm("cont_seniority"))


def _equispaced_knots(x_min: float, x_max: float, n_basis: int, degree: int) -> np.ndarray:
    """Construit des nœuds équidistants couvrant [x_min, x_max]."""
    n_intervals = n_basis - degree
    h = (x_max - x_min) / n_intervals
    return x_min + h * np.arange(-degree, n_intervals + degree + 1, dtype=np.float64)


def _bspline_basis(x: np.ndarray, knots: np.ndarray, degree: int, x_min: float, x_max: float) -> np.ndarray:
    """Évalue la base B-splines en x ramené dans [x_min, x_max]."""
    xc = np.clip(np.asarray(x, dtype=np.float64), x_min, x_max)
    return BSpline.design_matrix(xc, knots, degree, extrapolate=False).toarray()


def _difference_penalty(n_basis: int, order: int) -> np.ndarray:
    """Construit la matrice de pénalité des différences d'ordre donné."""
    d = np.diff(np.eye(n_basis), n=order, axis=0)
    return d.T @ d


def _constraint_null_space(constraints: np.ndarray, n_basis: int) -> np.ndarray:
    """Renvoie une base des coefficients qui respectent les contraintes linéaires."""
    if constraints.size == 0:
        return np.eye(n_basis)
    q, r = np.linalg.qr(constraints.T, mode="complete")
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-10 * max(1.0, float(np.abs(r).max()))))
    return q[:, rank:]


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Déviance de Poisson totale."""
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0.0, y * np.log(y / mu), 0.0)
    return float(2.0 * np.sum(term - (y - mu)))


def _cholesky(m: np.ndarray) -> tuple[np.ndarray, bool]:
    """Factorise une matrice symétrique, avec une petite diagonale en cas d'échec numérique."""
    try:
        return scipy.linalg.cho_factor(m, check_finite=False)
    except np.linalg.LinAlgError:
        m = m.copy()
        m[np.diag_indices_from(m)] += 1e-10 * float(np.trace(m)) / m.shape[0]
        return scipy.linalg.cho_factor(m, check_finite=False)


@dataclass(frozen=True)
class _PenaltyBlock:
    """Bloc de pénalité d'un terme lisse."""

    cols: slice
    matrix: np.ndarray


def _penalty_matrix(p: int, blocks: Sequence[_PenaltyBlock], lambdas: np.ndarray) -> np.ndarray:
    """Assemble la pénalité totale pour des lambdas donnés."""
    s = np.zeros((p, p))
    for blk, lam in zip(blocks, lambdas):
        s[blk.cols, blk.cols] += lam * blk.matrix
    return s


def _solve_working(a: np.ndarray, b: np.ndarray, zwz: float, s: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Résout le système pénalisé de travail ; renvoie coefficients, somme des carrés pondérée et edf."""
    c = _cholesky(a + s)
    beta = scipy.linalg.cho_solve(c, b, check_finite=False)
    rss = max(zwz - 2.0 * float(beta @ b) + float(beta @ a @ beta), 0.0)
    edf = float(np.trace(scipy.linalg.cho_solve(c, a, check_finite=False)))
    return beta, rss, edf


def _block_penalty_factors(
    p: int,
    blocks: Sequence[_PenaltyBlock],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Décompose chaque bloc symétrique de pénalité en facteurs de rang réduit ``(e_loc, e_full)``."""
    factors: list[tuple[np.ndarray, np.ndarray]] = []
    for blk in blocks:
        s_sym = 0.5 * (blk.matrix + blk.matrix.T)
        evals, evecs = np.linalg.eigh(s_sym)
        max_ev = max(1.0, float(evals.max())) if evals.size else 1.0
        keep = evals > 1e-13 * max_ev
        e_loc = evecs[:, keep] * np.sqrt(evals[keep])
        e_full = np.zeros((p, e_loc.shape[1]), dtype=np.float64)
        if e_loc.shape[1] > 0:
            e_full[blk.cols, :] = e_loc
        factors.append((e_loc, e_full))
    return factors


def _select_lambdas(a: np.ndarray, b: np.ndarray, zwz: float, blocks: Sequence[_PenaltyBlock], log_lambdas: np.ndarray, grid: Sequence[float], n: int, sweeps: int = 2) -> np.ndarray:
    """Cherche, terme par terme sur une grille de log10(lambda), le minimum du critère GCV."""
    p = a.shape[0]
    current = log_lambdas.copy()
    factors = _block_penalty_factors(p, blocks)
    for _ in range(sweeps):
        changed = False
        for k, blk in enumerate(blocks):
            e_loc, e_full = factors[k]
            r = e_loc.shape[1]
            if r == 0:
                continue
            s_minus_k = np.zeros((p, p), dtype=np.float64)
            for j, other in enumerate(blocks):
                if j != k:
                    s_minus_k[other.cols, other.cols] += (10.0 ** float(current[j])) * other.matrix
            m0 = a + s_minus_k
            best_val, best_g = math.inf, current[k]
            try:
                c_base = scipy.linalg.cho_factor(m0, check_finite=False)
            except np.linalg.LinAlgError:
                c_base = None
            if c_base is None:
                for g in grid:
                    trial = current.copy()
                    trial[k] = g
                    _, rss, edf = _solve_working(a, b, zwz, _penalty_matrix(p, blocks, 10.0**trial))
                    val = n * rss / max(n - edf, 1.0) ** 2
                    if val < best_val - 1e-12:
                        best_val, best_g = val, g
            else:
                rhs = np.column_stack((b, e_full, a))
                sol = scipy.linalg.cho_solve(c_base, rhs, check_finite=False)
                beta0 = sol[:, 0]
                u = sol[:, 1 : 1 + r]
                a_inv = sol[:, 1 + r :]
                b0 = float(beta0 @ b)
                ab0 = a @ beta0
                ba0 = float(beta0 @ ab0)
                edf0 = float(np.trace(a_inv))
                e_beta0 = e_loc.T @ beta0[blk.cols]
                v = e_loc.T @ u[blk.cols, :]
                v = 0.5 * (v + v.T)
                u_b = u.T @ b
                u_ab0 = u.T @ ab0
                u_a_u = u.T @ (a @ u)
                w_edf = (e_loc.T @ a_inv[blk.cols, :]) @ u
                eye_r = np.eye(r, dtype=np.float64)
                for g in grid:
                    lam = 10.0 ** g
                    try:
                        c_k = scipy.linalg.cho_factor(v + (1.0 / lam) * eye_r, check_finite=False)
                        z = scipy.linalg.cho_solve(c_k, e_beta0, check_finite=False)
                        edf_drop = float(np.trace(scipy.linalg.cho_solve(c_k, w_edf, check_finite=False)))
                    except np.linalg.LinAlgError:
                        trial = current.copy()
                        trial[k] = g
                        _, rss, edf = _solve_working(a, b, zwz, _penalty_matrix(p, blocks, 10.0**trial))
                        val = n * rss / max(n - edf, 1.0) ** 2
                        if val < best_val - 1e-12:
                            best_val, best_g = val, g
                        continue
                    beta_b = b0 - float(z @ u_b)
                    beta_a_beta = ba0 - 2.0 * float(z @ u_ab0) + float(z @ (u_a_u @ z))
                    rss = max(zwz - 2.0 * beta_b + beta_a_beta, 0.0)
                    edf = edf0 - edf_drop
                    val = n * rss / max(n - edf, 1.0) ** 2
                    if val < best_val - 1e-12:
                        best_val, best_g = val, g
            if best_g != current[k]:
                current[k], changed = best_g, True
        if not changed:
            break
    return current


class PoissonGAMFrequencyModel(PoissonGLMFrequencyModel):
    """GAM de Poisson pour la fréquence : partie GLM plus splines cubiques pénalisées.

    Args:
        phase: Phase de modélisation.
        features: Variables explicatives (celles de la phase par défaut).
        smooth_terms: Termes lisses ; chaque variable lissée doit faire partie des variables.
        log10_lambdas: Paramètres de lissage fixés (log10), un par terme ; None pour la sélection par GCV.
        log10_lambda_grid: Grille de recherche des log10(lambda).
        max_pirls_iter: Nombre maximal d'itérations IRLS.
        pirls_tol: Tolérance relative sur la déviance pénalisée.
        **glm_kwargs: Arguments de PoissonGLMFrequencyModel pour la partie GLM.

    Raises:
        ValueError: Si un hyperparamètre est invalide ou si l'âge est à la fois lissé et quadratique.
    """

    # La partie lisse ne reçoit pas le log de l'exposition : seule l'exposition en offset est acceptée.
    _SUPPORTS_FREE_EXPOSURE: ClassVar[bool] = False

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        smooth_terms: Optional[Sequence[SmoothTerm]] = None,
        log10_lambdas: Optional[Sequence[float]] = None,
        log10_lambda_grid: Sequence[float] = _DEFAULT_LOG10_LAMBDA_GRID,
        max_pirls_iter: int = 50,
        pirls_tol: float = 1e-8,
        **glm_kwargs: Any,
    ) -> None:
        self._smooth_terms = ()
        self._log10_lambdas = None
        self._log10_lambda_grid = tuple(float(v) for v in log10_lambda_grid)
        self._max_pirls_iter = max_pirls_iter
        self._pirls_tol = pirls_tol
        super().__init__(phase, features, **glm_kwargs)
        if smooth_terms is None and features is None:
            feat_set = set(self._features)
            self._smooth_terms = tuple(t for t in DEFAULT_SMOOTH_TERMS if t.feature in feat_set)
        elif smooth_terms is None:
            self._smooth_terms = DEFAULT_SMOOTH_TERMS
        else:
            self._smooth_terms = tuple(smooth_terms)
        self._log10_lambdas = None if log10_lambdas is None else tuple(float(v) for v in log10_lambdas)
        if not self._rep_ok():
            raise ValueError(f"Invalid hyperparameters for {type(self).__name__}")
        assert self._rep_ok()

    @property
    def smooth_terms(self) -> tuple[SmoothTerm, ...]:
        """Termes lisses du modèle."""
        return self._smooth_terms

    def _with_active_features(self, active_features: tuple[str, ...]) -> Self:
        """Renvoie une copie non entraînée restreinte aux variables ``active_features`` en filtrant les termes lisses."""
        clone = super()._with_active_features(active_features)
        active_set = set(active_features)
        allowed_by = active_set | CONTROL_AND_INDICATOR_FEATURES
        kept_indices = [
            i
            for i, t in enumerate(self._smooth_terms)
            if isinstance(t, SmoothTerm) and t.feature in active_set and (t.by is None or t.by in allowed_by)
        ]
        object.__setattr__(clone, "_smooth_terms", tuple(self._smooth_terms[i] for i in kept_indices))
        if self._log10_lambdas is not None:
            object.__setattr__(clone, "_log10_lambdas", tuple(self._log10_lambdas[i] for i in kept_indices))
        return clone

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Hyperparamètres du GLM complétés par ceux des splines."""
        return {
            **super()._hyperparameters(),
            "smooth_terms": self._smooth_terms,
            "log10_lambdas": self._log10_lambdas,
            "log10_lambda_grid": self._log10_lambda_grid,
            "max_pirls_iter": self._max_pirls_iter,
            "pirls_tol": self._pirls_tol,
        }

    @staticmethod
    def _feature_values(dataset: PolicyDataset, feature: str, fill: float) -> np.ndarray:
        """Lit une variable continue en remplaçant les valeurs manquantes."""
        x = np.array(dataset.column_array(feature), dtype=np.float64, copy=True)
        x[~np.isfinite(x)] = fill
        return x

    @staticmethod
    def _by_values(dataset: PolicyDataset, by: str) -> np.ndarray:
        """Lit une indicatrice by (manquant devient 0)."""
        z = np.array(dataset.column_array(by), dtype=np.float64, copy=True)
        z[~np.isfinite(z)] = 0.0
        return z

    def _smooth_design(self, dataset: PolicyDataset, spec: Mapping[str, Any]) -> np.ndarray:
        """Reconstruit les colonnes d'un terme lisse selon le schéma appris."""
        x = self._feature_values(dataset, spec["feature"], spec["fill"])
        basis = _bspline_basis(x, spec["knots"], spec["degree"], spec["x_min"], spec["x_max"])
        if spec["by"] is not None:
            basis = basis * self._by_values(dataset, spec["by"])[:, None]
        return basis @ spec["null_space"]

    def _build_smooth_blocks(self, prepared: PolicyDataset, term_names: tuple[str, ...], numeric_medians: Mapping[str, float]) -> tuple[list[np.ndarray], list[dict[str, Any]], list[np.ndarray]]:
        """Construit les colonnes contraintes et les pénalités des termes lisses."""
        designs, specs, penalties = [], [], []
        deg = prepared.degenerate_columns()
        for term in self._smooth_terms:
            if term.feature in deg or term.feature not in term_names:
                continue  # variable absente de la partie GLM dans ce pli
            raw = np.asarray(prepared.column_array(term.feature), dtype=np.float64)
            fill = float(numeric_medians.get(term.feature, np.nanmedian(raw)))
            x = np.where(np.isfinite(raw), raw, fill)
            x_min, x_max = float(np.min(x)), float(np.max(x))
            if x_max <= x_min:
                continue
            knots = _equispaced_knots(x_min, x_max, term.n_basis, term.degree)
            basis = _bspline_basis(x, knots, term.degree, x_min, x_max)
            if term.by is None:
                # La spline est rendue orthogonale à la constante et à la pente linéaire.
                constraints = np.vstack([basis.sum(axis=0), x @ basis])
            else:
                z = self._by_values(prepared, term.by)
                if np.unique(z).size < 2:
                    continue
                basis = basis * z[:, None]
                constraints = (z @ basis)[None, :] if term.by in term_names else np.empty((0, term.n_basis))
            null_space = _constraint_null_space(constraints, term.n_basis)
            designs.append(basis @ null_space)
            penalties.append(null_space.T @ _difference_penalty(term.n_basis, term.penalty_order) @ null_space)
            specs.append({"name": term.name, "feature": term.feature, "by": term.by, "degree": term.degree, "knots": knots, "x_min": x_min, "x_max": x_max, "fill": fill, "null_space": null_space})
        return designs, specs, penalties

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GAM sur toutes les polices d'entraînement."""
        y = np.asarray(self._observed_claim_numbers(prepared_dataset), dtype=np.float64)
        if float(np.sum(y)) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonGAMFrequencyModel")
        offset = np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64)
        x_par, names_par, schema = self._build_design_matrix_fit(prepared_dataset)
        designs, specs, penalties = self._build_smooth_blocks(prepared_dataset, tuple(names_par), schema.get("numeric_medians", {}))
        p_par = x_par.shape[1]
        x_full = np.column_stack([x_par, *designs]) if designs else x_par
        n, p = x_full.shape
        blocks: list[_PenaltyBlock] = []
        start = p_par
        for spec, design, pen in zip(specs, designs, penalties):
            k = design.shape[1]
            spec["cols"] = (start, start + k)
            blocks.append(_PenaltyBlock(slice(start, start + k), pen))
            start += k
        names = tuple(names_par) + tuple(f"{s['name']}.{j + 1}" for s in specs for j in range(s["null_space"].shape[1]))
        fixed_log_lam = None
        if self._log10_lambdas is not None:
            by_name = {t.name: v for t, v in zip(self._smooth_terms, self._log10_lambdas)}
            fixed_log_lam = np.array([by_name[spec["name"]] for spec in specs], dtype=np.float64)
        # Mise à l'échelle des colonnes pour un système bien conditionné (veh_value en euros, etc.).
        col_scale = np.sqrt(np.mean(x_full**2, axis=0))
        col_scale[col_scale <= 0.0] = 1.0
        scaled_blocks = [_PenaltyBlock(blk.cols, blk.matrix / np.outer(col_scale[blk.cols], col_scale[blk.cols])) for blk in blocks]
        beta_s, log_lam, norm_blocks, info = self._pirls(x_full / col_scale, y, offset, scaled_blocks, fixed_log_lam)
        a_s = info["a"]
        m_s_inv = scipy.linalg.cho_solve(_cholesky(a_s + _penalty_matrix(p, norm_blocks, 10.0**log_lam)), np.eye(p), check_finite=False)
        f_mat = m_s_inv @ a_s
        edf_terms = np.array([float(np.trace(f_mat[b.cols, b.cols])) for b in norm_blocks])
        edf_total = float(np.trace(f_mat))
        beta = beta_s / col_scale
        m_inv = m_s_inv / np.outer(col_scale, col_scale)
        mu = np.exp(np.clip(x_full @ beta + offset, -30.0, 30.0))
        deviance = _poisson_deviance(y, mu)
        df_resid = max(n - edf_total, 1.0)
        phi = float(np.sum((y - mu) ** 2 / mu) / df_resid)
        loglik = float(np.sum(y * np.log(mu) - mu - scipy.special.gammaln(y + 1.0)))
        exp_off = np.exp(np.clip(offset, -30.0, 30.0))
        mu0 = exp_off * (y.sum() / exp_off.sum())
        null_loglik = float(np.sum(y * np.log(mu0) - mu0 - scipy.special.gammaln(y + 1.0)))
        se_p = np.sqrt(np.clip(np.diag(m_inv), 0.0, None))
        se_qp = se_p * math.sqrt(max(phi, 1e-12))
        with np.errstate(divide="ignore", invalid="ignore"):
            z_p, t_qp = beta / se_p, beta / se_qp
        is_smooth = np.zeros(p, dtype=bool)
        is_smooth[p_par:] = True
        p_p = np.where(is_smooth, np.nan, 2.0 * scipy.stats.norm.sf(np.abs(z_p)))
        p_qp = np.where(is_smooth, np.nan, 2.0 * scipy.stats.t.sf(np.abs(t_qp), df=df_resid))
        for i, spec in enumerate(specs):
            spec["log10_lambda"], spec["edf"] = float(log_lam[i]), float(edf_terms[i])
            spec["knots"].flags.writeable = False
            spec["null_space"].flags.writeable = False
        arrays = {
            "beta": beta, "relativities": np.exp(np.clip(beta, -30.0, 30.0)), "std_errors_poisson": se_p,
            "std_errors_quasipoisson": se_qp, "z_values_poisson": z_p, "p_values_poisson": p_p,
            "t_values_quasipoisson": t_qp, "p_values_quasipoisson": p_qp, "is_smooth_coefficient": is_smooth,
            "penalized_covariance_unscaled": m_inv,
        }
        for arr in arrays.values():
            arr.flags.writeable = False
        backend: dict[str, Any] = {
            **schema,
            **arrays,
            "term_names": names,
            "coefficients": MappingProxyType(dict(zip(names, map(float, beta.tolist())))),
            "n_parametric": int(p_par),
            "smooth_specs": tuple(MappingProxyType(s) for s in specs),
            "deviance": deviance,
            "mean_deviance": deviance / n,
            "null_deviance": _poisson_deviance(y, mu0),
            "log_likelihood": loglik,
            "null_log_likelihood": null_loglik,
            "pseudo_r2_mcfadden": 1.0 - loglik / null_loglik if null_loglik != 0.0 else float("nan"),
            "phi_pearson": phi,
            "edf_total": edf_total,
            "aic": -2.0 * loglik + 2.0 * edf_total,
            "aicc": compute_aicc(-2.0 * loglik + 2.0 * edf_total, float(edf_total), float(n)),
            "bic": -2.0 * loglik + edf_total * math.log(n),
            "gcv": n * deviance / df_resid**2,
            "df_model": edf_total,
            "df_resid": df_resid,
            "n_obs": int(n),
            "n_params": int(p),
            "pirls_iterations": int(info["iterations"]),
            "converged": bool(info["converged"]),
            "balance_factor": float(y.sum() / mu.sum()),
        }
        return self._fitted_copy(prepared_dataset, _backend=MappingProxyType(backend), dispersion=phi)

    def _pirls(self, x: np.ndarray, y: np.ndarray, offset: np.ndarray, blocks: Sequence[_PenaltyBlock], fixed_log_lam: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[_PenaltyBlock], dict[str, Any]]:
        """IRLS pénalisé : choix des lambdas par GCV à chaque itération, puis convergence à lambdas fixés."""
        n, p = x.shape
        k = len(blocks)
        log_lam = np.zeros(k) if fixed_log_lam is None else np.asarray(fixed_log_lam, dtype=np.float64)
        eta = offset + math.log(y.sum() / np.exp(np.clip(offset, -30.0, 30.0)).sum())
        beta = np.zeros(p)
        def working(eta_: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            """Calcule X'WX, X'Wz et z'Wz du modèle de travail."""
            mu_ = np.exp(np.clip(eta_, -30.0, 30.0))
            z_ = (eta_ - offset) + (y - mu_) / mu_
            xw_ = x * mu_[:, None]
            return x.T @ xw_, xw_.T @ z_, float(np.sum(mu_ * z_ * z_))
        a, b, zwz = working(eta)
        # Chaque pénalité est mise à l'échelle de l'information de son bloc : lambda = 1 les équilibre.
        norm_blocks = [_PenaltyBlock(blk.cols, blk.matrix * np.linalg.norm(a[blk.cols, blk.cols]) / max(np.linalg.norm(blk.matrix), 1e-12)) for blk in blocks]
        iterations, stable = 0, 0
        if k and fixed_log_lam is None:
            for _ in range(self._max_pirls_iter):
                iterations += 1
                new_log_lam = _select_lambdas(a, b, zwz, norm_blocks, log_lam, self._log10_lambda_grid, n)
                stable = stable + 1 if np.array_equal(new_log_lam, log_lam) else 0
                log_lam = new_log_lam
                beta, _, _ = _solve_working(a, b, zwz, _penalty_matrix(p, norm_blocks, 10.0**log_lam))
                a, b, zwz = working(x @ beta + offset)
                if stable >= 2:
                    break
        s = _penalty_matrix(p, norm_blocks, 10.0**log_lam)
        def penalized(bet: np.ndarray) -> float:
            """Déviance pénalisée."""
            return _poisson_deviance(y, np.exp(np.clip(x @ bet + offset, -30.0, 30.0))) + float(bet @ s @ bet)
        obj = penalized(beta) if iterations else math.inf
        converged = False
        for _ in range(self._max_pirls_iter):
            iterations += 1
            beta_new, _, _ = _solve_working(a, b, zwz, s)
            step, cand, obj_new = 1.0, beta_new, penalized(beta_new)
            while obj_new > obj and step > 1e-6:
                step *= 0.5
                cand = beta + step * (beta_new - beta)
                obj_new = penalized(cand)
            done = abs(obj - obj_new) <= self._pirls_tol * (abs(obj_new) + 0.1)
            beta, obj = cand, obj_new
            a, b, zwz = working(x @ beta + offset)
            if done:
                converged = True
                break
        return beta, log_lam, norm_blocks, {"a": a, "iterations": iterations, "converged": converged}

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGAMFrequencyModel must be fitted via fit() before predict()")
        parts = [self._build_design_matrix_predict(dataset)] + [self._smooth_design(dataset, spec) for spec in self._backend["smooth_specs"]]
        eta = np.column_stack(parts) @ self._backend["beta"] + self._total_log_offset(dataset)
        return np.asarray(float(self._backend["balance_factor"]) * np.exp(np.clip(eta, -30.0, 30.0)), dtype=np.float64)

    def _require_fitted(self) -> Mapping[str, Any]:
        """Renvoie les résultats appris ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGAMFrequencyModel must be fitted first")
        return self._backend

    def smooth_summary(self) -> pd.DataFrame:
        """Renvoie, pour chaque terme lisse, les degrés de liberté de la partie non linéaire et le lissage choisi.

        Returns:
            Tableau term, edf_nonlinear, log10_lambda, n_coefficients, x_min, x_max.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        be = self._require_fitted()
        return pd.DataFrame([{"term": s["name"], "edf_nonlinear": s["edf"], "log10_lambda": s["log10_lambda"], "n_coefficients": int(s["null_space"].shape[1]), "x_min": s["x_min"], "x_max": s["x_max"]} for s in be["smooth_specs"]])

    def smooth_effect(self, term: str, grid: Optional[Sequence[float]] = None, *, reference: Optional[float] = None, use_quasipoisson: bool = True) -> pd.DataFrame:
        """Calcule l'effet d'une variable lissée sur le score, relatif à une valeur de référence.

        Args:
            term: Nom du terme lisse, par exemple s(driv_m_age).
            grid: Valeurs où évaluer l'effet (101 points sur le domaine par défaut).
            reference: Valeur de référence où l'effet vaut 0 (médiane de la grille par défaut).
            use_quasipoisson: Si True, les erreurs-types tiennent compte de la surdispersion.

        Returns:
            Tableau x, effect, se, lower, upper, relativity, relativity_lower, relativity_upper.

        Raises:
            KeyError: Si le terme n'existe pas.
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        be = self._require_fitted()
        spec = next((s for s in be["smooth_specs"] if s["name"] == term), None)
        if spec is None:
            raise KeyError(f"unknown smooth term {term!r}; available: {[s['name'] for s in be['smooth_specs']]}")
        xs = np.linspace(spec["x_min"], spec["x_max"], 101) if grid is None else np.asarray(grid, dtype=np.float64)
        ref = float(np.median(xs) if reference is None else reference)
        p = len(be["beta"])
        c0, c1 = spec["cols"]
        def lin_comb(values: np.ndarray) -> np.ndarray:
            """Lignes de design de l'effet complet (pente linéaire plus spline)."""
            rows = np.zeros((values.size, p))
            rows[:, c0:c1] = _bspline_basis(values, spec["knots"], spec["degree"], spec["x_min"], spec["x_max"]) @ spec["null_space"]
            if spec["by"] is None:
                rows[:, be["term_names"].index(spec["feature"])] = values
            return rows
        l_mat = lin_comb(xs) - lin_comb(np.array([ref]))
        cov = np.asarray(be["penalized_covariance_unscaled"]) * (float(be["phi_pearson"]) if use_quasipoisson else 1.0)
        effect = l_mat @ be["beta"]
        se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", l_mat, cov, l_mat), 0.0, None))
        return pd.DataFrame({
            "x": xs, "effect": effect, "se": se, "lower": effect - _Z95 * se, "upper": effect + _Z95 * se,
            "relativity": np.exp(effect), "relativity_lower": np.exp(effect - _Z95 * se), "relativity_upper": np.exp(effect + _Z95 * se),
        })

    def relativity_table(self, use_quasipoisson: bool = True) -> pd.DataFrame:
        """Renvoie la table des coefficients de la partie GLM, sans les coefficients de spline.

        Args:
            use_quasipoisson: Si True, l'intervalle de confiance tient compte de la surdispersion.

        Returns:
            Table des coefficients, relativités et intervalles de confiance.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        be = self._require_fitted()
        table = super().relativity_table(use_quasipoisson=use_quasipoisson)
        return table.loc[~np.asarray(be["is_smooth_coefficient"])].reset_index(drop=True)

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie les principaux diagnostics du GAM.

        Returns:
            Dictionnaire des diagnostics (déviance, edf, AIC, AICC, BIC, GCV, dispersion, équilibre, termes lisses).

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        be = self._require_fitted()
        keys = ("n_obs", "n_params", "edf_total", "df_resid", "log_likelihood", "null_deviance", "deviance", "mean_deviance", "pseudo_r2_mcfadden", "phi_pearson", "aic", "aicc", "bic", "gcv", "balance_factor", "pirls_iterations", "converged")
        out = {k: be[k] if k in be else compute_aicc(float(be["aic"]), float(be["edf_total"]), float(be["n_obs"])) for k in keys}
        out["smooth_terms"] = self.smooth_summary().to_dict("records")
        return out

    def compare_nested(self, larger_model: PoissonGLMFrequencyModel) -> dict[str, float]:
        """Refuse le test emboîté, qui n'est pas valable avec des splines pénalisées.

        Args:
            larger_model: Modèle plus riche.

        Raises:
            NotImplementedError: Toujours ; comparer les modèles par validation croisée ou par AIC.
        """
        raise NotImplementedError("nested deviance tests are not valid with penalized smooths; compare models by cross-validation")

    def _rep_ok(self) -> bool:
        """Vérifie les hyperparamètres des splines puis ceux du GLM."""
        terms = getattr(self, "_smooth_terms", ())
        if not (
            isinstance(terms, tuple)
            and all(isinstance(t, SmoothTerm) for t in terms)
            and len({t.name for t in terms}) == len(terms)
            and isinstance(getattr(self, "_max_pirls_iter", 1), int)
            and getattr(self, "_max_pirls_iter", 1) >= 1
            and getattr(self, "_pirls_tol", 1.0) > 0.0
            and len(getattr(self, "_log10_lambda_grid", (0.0,))) >= 1
            and getattr(self, "_alpha", 0.0) == 0.0
        ):
            return False
        fixed = getattr(self, "_log10_lambdas", None)
        if fixed is not None and len(fixed) != len(terms):
            return False
        features = set(getattr(self, "_features", ()))
        if features and any(t.feature not in features for t in terms):
            return False
        avail = set(PolicyDataset.available_columns())
        allowed_by = features | set(CONTROL_AND_INDICATOR_FEATURES)
        if any(t.by is not None and (t.by not in avail or (features and t.by not in allowed_by)) for t in terms):
            return False
        bins = getattr(self, "_numeric_bins", None)
        if isinstance(bins, Mapping) and any(t.feature in bins for t in terms):
            return False
        if any(t.feature == "driv_m_age" and t.by is None for t in terms) and getattr(self, "_include_quadratic_age", False):
            return False
        return super()._rep_ok()


GAMFrequencyModel = PoissonGAMFrequencyModel
