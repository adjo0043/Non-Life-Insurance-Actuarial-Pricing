"""Modèle additif généralisé (GAM) de Poisson pour la fréquence, dérivé d'une spécification de GLM."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Final, Optional, Self

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.special
import scipy.stats
from scipy.interpolate import BSpline

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import LOG_EXPOSURE_TERM, ExposureTreatment, FrequencyModel
from actuarial_pricing.modeling.frequency.glm import (
    CONTINUOUS_FORMS,
    GLMDesign,
    GLMSpec,
    GLMTerm,
    PoissonGLMFrequencyModel,
    active_mask,
    learn_spec_fusions,
    numeric_values,
)

__all__ = ["GAMFrequencyModel", "PoissonGAMFrequencyModel", "smooth_variables"]

_YEAR: Final[str] = "admi_risk_year"
_LOG10_LAMBDA_GRID: Final[tuple[float, ...]] = tuple(float(v) for v in np.round(np.arange(-3.0, 7.01, 0.5), 2))
_MIN_DISTINCT_FOR_SMOOTH: Final[int] = 6
_CRITERIA: Final[tuple[str, ...]] = ("ubre", "ubre_scaled", "gcv")
_KNOT_MODES: Final[tuple[str, ...]] = ("hybrid", "uniform")

def smooth_variables(spec: GLMSpec) -> tuple[str, ...]:
    """Renvoie les variables continues de `spec` qui reçoivent une spline dans le GAM.

    Args:
        spec: Spécification de GLM de référence.

    Returns:
        Tuple des noms de variables à forme continue.
    """
    return tuple(t.variable for t in spec.terms if t.form in CONTINUOUS_FORMS)

def _parametric_spec(spec: GLMSpec) -> GLMSpec:
    """Construit la spécification paramétrique associée au GAM en conservant les formes linéaires et logarithmiques."""
    terms = tuple(GLMTerm(t.variable, "log" if t.form == "log" else "lin") if t.form in CONTINUOUS_FORMS else t for t in spec.terms)
    return GLMSpec(terms, spec.interactions, spec.interaction_reps)

def _equispaced_knots(x_min: float, x_max: float, n_basis: int, degree: int) -> np.ndarray:
    """Construit des nœuds B-splines équidistants couvrant `[x_min, x_max]`."""
    n_intervals = n_basis - degree
    h = (x_max - x_min) / n_intervals
    return x_min + h * np.arange(-degree, n_intervals + degree + 1, dtype=np.float64)

def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probs: Sequence[float] | np.ndarray) -> np.ndarray:
    """Calcule les quantiles de `values` pondérés par `weights` par interpolation linéaire."""
    order = np.argsort(values, kind="mergesort")
    v, w = values[order], np.maximum(weights[order], 0.0)
    cum = np.cumsum(w)
    total = float(cum[-1]) if cum.size else 0.0
    if total <= 0.0:
        return np.quantile(values, probs)
    mid = (cum - 0.5 * w) / total
    return np.interp(np.asarray(probs, dtype=np.float64), mid, v)

def _domain(u: np.ndarray, w: np.ndarray, boundary: tuple[float, float]) -> tuple[float, float]:
    """Détermine les bornes du domaine de la spline à partir des quantiles d'exposition `boundary`."""
    lo, hi = (float(v) for v in _weighted_quantile(u, w, boundary))
    if not hi > lo:
        lo, hi = float(np.min(u)), float(np.max(u))
    return lo, hi

def _spline_knots(u: np.ndarray, w: np.ndarray, lo: float, hi: float, n_basis: int, degree: int, mode: str) -> np.ndarray:
    """Calcule les nœuds d'une base B-splines équidistante ou hybride sur `[lo, hi]`."""
    if mode == "uniform":
        return _equispaced_knots(lo, hi, n_basis, degree)
    m = n_basis - degree
    probs = np.linspace(0.0, 1.0, m + 1)
    uniform = lo + (hi - lo) * probs
    inside = (u >= lo) & (u <= hi)
    quant = _weighted_quantile(u[inside], w[inside], probs) if inside.sum() > m else uniform
    breaks = 0.5 * (uniform + quant)
    breaks[0], breaks[-1] = lo, hi
    breaks = np.maximum.accumulate(breaks)
    if np.any(np.diff(breaks) <= 1e-9 * max(hi - lo, 1e-12)):
        breaks = uniform
    h0, h1 = breaks[1] - breaks[0], breaks[-1] - breaks[-2]
    left = breaks[0] - h0 * np.arange(degree, 0, -1, dtype=np.float64)
    right = breaks[-1] + h1 * np.arange(1, degree + 1, dtype=np.float64)
    return np.concatenate([left, breaks, right])

def _bspline_basis(x: np.ndarray, knots: np.ndarray, degree: int, x_min: float, x_max: float) -> np.ndarray:
    """Évalue la base B-splines en `x` avec extrapolation linéaire naturelle (C¹) hors `[x_min, x_max]`."""
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.size >= 64:
        uniq, inv = np.unique(x_arr, return_inverse=True)
        if uniq.size * 2 < x_arr.size:
            return _bspline_basis(uniq, knots, degree, x_min, x_max)[inv]
    xc = np.clip(x_arr, x_min, x_max)
    out = BSpline.design_matrix(xc, knots, degree, extrapolate=False).toarray()
    below = x_arr < x_min
    above = x_arr > x_max
    if bool(np.any(below)) or bool(np.any(above)):
        n_basis = knots.size - degree - 1
        d1 = BSpline(knots, np.eye(n_basis, dtype=np.float64), degree).derivative(1)
        if bool(np.any(below)):
            out[below] += (x_arr[below] - x_min)[:, None] * np.asarray(d1(x_min), dtype=np.float64)[None, :]
        if bool(np.any(above)):
            out[above] += (x_arr[above] - x_max)[:, None] * np.asarray(d1(x_max), dtype=np.float64)[None, :]
    return out

def _difference_penalty(n_basis: int, order: int) -> np.ndarray:
    """Construit la matrice de pénalité aux différences finies d'ordre `order`."""
    d = np.diff(np.eye(n_basis), n=order, axis=0)
    return d.T @ d

def _constraint_null_space(constraints: np.ndarray) -> np.ndarray:
    """Calcule une base orthogonale de l'espace nul des contraintes linéaires `constraints`."""
    q, r = np.linalg.qr(constraints.T, mode="complete")
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-10 * max(1.0, float(np.abs(r).max()))))
    return q[:, rank:]

def _row_kron(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Calcule le produit de Kronecker ligne à ligne de deux matrices."""
    return (a[:, :, None] * b[:, None, :]).reshape(a.shape[0], -1)

def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Calcule la déviance de Poisson totale."""
    pos = y > 0.0
    log_part = float(np.dot(y[pos], np.log(y[pos] / mu[pos]))) if bool(np.any(pos)) else 0.0
    return float(2.0 * (log_part - float(np.sum(y)) + float(np.sum(mu))))

def _cholesky(m: np.ndarray) -> tuple[np.ndarray, bool]:
    """Calcule la factorisation de Cholesky avec régularisation diagonale minimale si nécessaire."""
    try:
        return scipy.linalg.cho_factor(m, check_finite=False)
    except np.linalg.LinAlgError:
        m = m.copy()
        m[np.diag_indices_from(m)] += 1e-10 * float(np.trace(m)) / m.shape[0]
        return scipy.linalg.cho_factor(m, check_finite=False)

@dataclass(frozen=True)
class _PenaltyBlock:
    """Bloc de pénalité associé aux colonnes d'un terme lisse."""

    cols: slice
    matrix: np.ndarray

def _penalty_matrix(p: int, blocks: Sequence[_PenaltyBlock], lambdas: np.ndarray) -> np.ndarray:
    """Assemble la matrice de pénalité totale pour un vecteur de paramètres `lambdas`."""
    s = np.zeros((p, p))
    for blk, lam in zip(blocks, lambdas):
        s[blk.cols, blk.cols] += lam * blk.matrix
    return s

def _solve_working(a: np.ndarray, b: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Résout le système pénalisé de travail et renvoie les coefficients."""
    return scipy.linalg.cho_solve(_cholesky(a + s), b, check_finite=False)

def _criterion_value(rss: float, edf: float, n: int, criterion: str, gamma: float, *, phi: float = 1.0) -> float:
    """Évalue le critère de lissage UBRE, UBRE corrigé de la dispersion ou GCV du modèle de travail."""
    if criterion == "gcv":
        return n * rss / max(n - gamma * edf, 1.0) ** 2
    if criterion == "ubre_scaled":
        return rss + 2.0 * gamma * max(phi, 1.0) * edf
    return rss + 2.0 * gamma * edf

def _penalty_factor(matrix: np.ndarray) -> np.ndarray:
    """Factorise une matrice de pénalité symétrique PSD en `V` tel que `V @ V.T == matrix`."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = scipy.linalg.eigh(sym)
    tol = 1e-12 * max(float(eigvals[-1]) if eigvals.size else 0.0, 1.0)
    pos = eigvals > tol
    if not bool(np.any(pos)):
        return np.empty((matrix.shape[0], 0), dtype=np.float64)
    return eigvecs[:, pos] * np.sqrt(eigvals[pos])[None, :]


def _select_lambdas(a: np.ndarray, b: np.ndarray, zwz: float, blocks: Sequence[_PenaltyBlock], log_lambdas: np.ndarray,
                    grid: Sequence[float], n: int, sweeps: int = 2, *, criterion: str = "ubre", gamma: float = 1.5,
                    phi: float = 1.0, block_factors: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    """Sélectionne les paramètres de lissage en minimisant le critère sur la grille `grid`."""
    p = a.shape[0]
    current = log_lambdas.copy()
    factors = [_penalty_factor(blk.matrix) for blk in blocks] if block_factors is None else list(block_factors)
    for _ in range(sweeps):
        changed = False
        for k, blk_k in enumerate(blocks):
            s_other = np.zeros((p, p))
            for j, blk in enumerate(blocks):
                if j != k:
                    s_other[blk.cols, blk.cols] += (10.0 ** current[j]) * blk.matrix
            base_a = a + s_other
            best_val, best_g = math.inf, current[k]
            v_k = factors[k]
            use_woodbury = v_k.shape[1] > 0
            if use_woodbury:
                try:
                    c0 = scipy.linalg.cho_factor(base_a, lower=True, check_finite=False)
                except np.linalg.LinAlgError:
                    use_woodbury = False
            if use_woodbury:
                beta0 = scipy.linalg.cho_solve(c0, b, check_finite=False)
                edf0 = float(np.trace(scipy.linalg.cho_solve(c0, a, check_finite=False)))
                rhs_v = np.zeros((p, v_k.shape[1]), dtype=np.float64)
                rhs_v[blk_k.cols, :] = v_k
                w_mat = scipy.linalg.cho_solve(c0, rhs_v, check_finite=False)
                g_mat = v_k.T @ w_mat[blk_k.cols, :]
                g_mat = 0.5 * (g_mat + g_mat.T)
                e_vals, q_mat = scipy.linalg.eigh(g_mat)
                e_vals = np.maximum(e_vals, 0.0)
                z_mat = w_mat @ q_mat
                c_vec = q_mat.T @ (v_k.T @ beta0[blk_k.cols])
                ab0 = a @ beta0
                az = a @ z_mat
                b0_b = float(beta0 @ b)
                b0_a_b0 = float(beta0 @ ab0)
                z_b = z_mat.T @ b
                z_ab0 = z_mat.T @ ab0
                z_az = z_mat.T @ az
                diag_zaz = np.diag(z_az)
                for g in grid:
                    lam = 10.0 ** g
                    scale_e = lam / (1.0 + lam * e_vals)
                    d = scale_e * c_vec
                    rss = max(zwz - 2.0 * (b0_b - float(d @ z_b)) + (b0_a_b0 - 2.0 * float(d @ z_ab0) + float(d @ (z_az @ d))), 0.0)
                    edf = edf0 - float(scale_e @ diag_zaz)
                    val = _criterion_value(rss, edf, n, criterion, gamma, phi=phi)
                    if val < best_val - 1e-12:
                        best_val, best_g = val, g
            else:
                for g in grid:
                    m_try = base_a.copy()
                    m_try[blk_k.cols, blk_k.cols] += (10.0 ** g) * blk_k.matrix
                    c = _cholesky(m_try)
                    beta = scipy.linalg.cho_solve(c, b, check_finite=False)
                    rss = max(zwz - 2.0 * float(beta @ b) + float(beta @ a @ beta), 0.0)
                    edf = float(np.trace(scipy.linalg.cho_solve(c, a, check_finite=False)))
                    val = _criterion_value(rss, edf, n, criterion, gamma, phi=phi)
                    if val < best_val - 1e-12:
                        best_val, best_g = val, g
            if best_g != current[k]:
                current[k], changed = best_g, True
        if not changed:
            break
    return current

def _pirls(x: np.ndarray, y: np.ndarray, offset: np.ndarray, blocks: Sequence[_PenaltyBlock], grid: Sequence[float],
           max_iter: int, tol: float, *, criterion: str = "ubre", gamma: float = 1.5) -> tuple[np.ndarray, np.ndarray, list[_PenaltyBlock], dict[str, Any]]:
    """Estime les coefficients et paramètres de lissage par IRLS pénalisé."""
    n, p = x.shape
    log_lam = np.zeros(len(blocks))
    beta = np.zeros(p)
    pos = np.flatnonzero(y > 0.0)
    yp = y[pos]
    y_log_y = float(np.dot(yp, np.log(yp))) if pos.size else 0.0
    sum_y = float(np.sum(y))
    beta[0] = math.log(sum_y / float(np.exp(np.clip(offset, -30.0, 30.0)).sum()))

    def _dev(mu_vec: np.ndarray) -> float:
        lp = (y_log_y - float(np.dot(yp, np.log(mu_vec[pos])))) if pos.size else 0.0
        return 2.0 * (lp - sum_y + float(np.sum(mu_vec)))

    xw = np.empty_like(x)

    def working_from_eta(eta: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Calcule les quantités du système quadratique de travail depuis `(eta, mu)`."""
        eta_no_off = eta - offset
        z = eta_no_off + (y - mu) / mu
        np.multiply(x, mu[:, None], out=xw)
        return x.T @ xw, x.T @ (mu * eta_no_off + (y - mu)), float(np.sum(mu * z * z))

    eta = np.clip(x @ beta + offset, -30.0, 30.0)
    mu = np.exp(eta)
    a, b, zwz = working_from_eta(eta, mu)
    # Chaque pénalité est mise à l'échelle de l'information de son bloc : lambda = 1 les équilibre.
    blocks = [_PenaltyBlock(blk.cols, blk.matrix * np.linalg.norm(a[blk.cols, blk.cols]) / max(np.linalg.norm(blk.matrix), 1e-12)) for blk in blocks]
    block_factors = [_penalty_factor(blk.matrix) for blk in blocks]
    iterations, stable = 0, 0
    if blocks:
        for _ in range(max_iter):
            iterations += 1
            phi_cur = max(float(np.sum((y - mu) ** 2 / mu) / max(n - p, 1.0)), 1.0) if criterion == "ubre_scaled" else 1.0
            new_log_lam = _select_lambdas(a, b, zwz, blocks, log_lam, grid, n, criterion=criterion, gamma=gamma, phi=phi_cur, block_factors=block_factors)
            stable = stable + 1 if np.array_equal(new_log_lam, log_lam) else 0
            log_lam = new_log_lam
            s_cur = _penalty_matrix(p, blocks, 10.0**log_lam)
            beta_new = _solve_working(a, b, s_cur)
            obj_cur = _dev(mu) + float(beta @ s_cur @ beta)
            step, cand = 1.0, beta_new
            eta_c = np.clip(x @ cand + offset, -30.0, 30.0)
            mu_c = np.exp(eta_c)
            obj_new = _dev(mu_c) + float(cand @ s_cur @ cand)
            while obj_new > obj_cur and step > 1e-6:
                step *= 0.5
                cand = beta + step * (beta_new - beta)
                eta_c = np.clip(x @ cand + offset, -30.0, 30.0)
                mu_c = np.exp(eta_c)
                obj_new = _dev(mu_c) + float(cand @ s_cur @ cand)
            beta_delta = float(np.max(np.abs(cand - beta)))
            beta, eta, mu = cand, eta_c, mu_c
            a, b, zwz = working_from_eta(eta, mu)
            if stable >= 2 and beta_delta <= max(tol * 1e2, 1e-6):
                break
    s = _penalty_matrix(p, blocks, 10.0**log_lam)

    obj = _dev(mu) + float(beta @ s @ beta)
    converged = False
    for _ in range(max_iter):
        iterations += 1
        beta_new = _solve_working(a, b, s)
        step, cand = 1.0, beta_new
        eta_c = np.clip(x @ cand + offset, -30.0, 30.0)
        mu_c = np.exp(eta_c)
        obj_new = _dev(mu_c) + float(cand @ s @ cand)
        while obj_new > obj and step > 1e-6:
            step *= 0.5
            cand = beta + step * (beta_new - beta)
            eta_c = np.clip(x @ cand + offset, -30.0, 30.0)
            mu_c = np.exp(eta_c)
            obj_new = _dev(mu_c) + float(cand @ s @ cand)
        done = abs(obj - obj_new) <= tol * (abs(obj_new) + 0.1)
        beta, eta, mu, obj = cand, eta_c, mu_c, obj_new
        a, b, zwz = working_from_eta(eta, mu)
        if done:
            converged = True
            break
    return beta, log_lam, blocks, {"a": a, "iterations": iterations, "converged": converged}

class PoissonGAMFrequencyModel(FrequencyModel):
    """GAM de Poisson dérivé d'un GLM avec splines pénalisées sur les variables continues."""

    distribution: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _SUPPORTS_FREE_EXPOSURE: ClassVar[bool] = True

    def __init__(
        self,
        spec: GLMSpec,
        *,
        name: str = "GAM",
        n_basis: int = 12,
        degree: int = 3,
        penalty_order: int = 2,
        log10_lambda_grid: Sequence[float] = _LOG10_LAMBDA_GRID,
        criterion: str = "ubre",
        gamma: float = 1.5,
        knots: str = "uniform",
        boundary_quantiles: tuple[float, float] = (0.01, 0.99),
        interaction_smooths: bool = False,
        n_inter_basis: int = 5,
        reference_prediction_year: int = 2024,
        min_level_exposure: float = 100.0,
        max_pirls_iter: int = 50,
        pirls_tol: float = 1e-8,
        exposure_treatment: ExposureTreatment = "offset",
    ) -> None:
        """Initialise un GAM de Poisson non ajusté à partir d'une spécification de GLM.

        Args:
            spec: Spécification du GLM de départ.
            name: Nom du modèle dans les sorties.
            n_basis: Nombre de fonctions B-splines par variable continue.
            degree: Degré des B-splines (3 pour des splines cubiques).
            penalty_order: Ordre des différences pénalisées (2 pour la courbure).
            log10_lambda_grid: Grille de recherche de `log10(lambda)`.
            criterion: Critère de sélection des paramètres de lissage (`"ubre"` ou `"gcv"`).
            gamma: Facteur de parcimonie du critère (`>= 1`).
            knots: Mode de placement des nœuds intérieurs (`"hybrid"` ou `"uniform"`).
            boundary_quantiles: Quantiles d'exposition bornant le domaine des splines.
            interaction_smooths: Si `True`, ajoute un lissage `ti` aux interactions continue-continue.
            n_inter_basis: Nombre de fonctions B-splines par marge d'un terme `ti`.
            reference_prediction_year: Exercice appliqué aux polices d'un exercice absent de l'apprentissage.
            min_level_exposure: Exposition minimale d'une modalité gardée distincte.
            max_pirls_iter: Nombre maximal d'itérations de l'IRLS pénalisé.
            pirls_tol: Tolérance relative sur la déviance pénalisée.

        Raises:
            TypeError: Si `spec` n'est pas une instance de `GLMSpec`.
            ValueError: Si un hyperparamètre est invalide.
        """
        if not isinstance(spec, GLMSpec):
            raise TypeError(f"spec must be a GLMSpec, got {type(spec).__name__}")
        self._spec = spec
        self._name = name
        self._n_basis = n_basis
        self._degree = degree
        self._penalty_order = penalty_order
        self._log10_lambda_grid = tuple(float(v) for v in log10_lambda_grid)
        self._criterion = criterion
        self._gamma = gamma
        self._knots = knots
        self._boundary_quantiles = tuple(float(q) for q in boundary_quantiles)
        self._interaction_smooths = interaction_smooths
        self._n_inter_basis = n_inter_basis
        self._min_level_exposure = min_level_exposure
        self._max_pirls_iter = max_pirls_iter
        self._pirls_tol = pirls_tol
        self._design: Optional[GLMDesign] = None
        self._smooths: Optional[tuple[Mapping[str, Any], ...]] = None
        self._beta: Optional[np.ndarray] = None
        self._names: Optional[tuple[str, ...]] = None
        self._slices: Optional[Mapping[str, slice]] = None
        self._covariance: Optional[np.ndarray] = None
        self._robust_covariance: Optional[np.ndarray] = None
        self._stats: Optional[Mapping[str, Any]] = None
        self.dispersion: Optional[float] = None
        super().__init__(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            spec.variables,
            include_risk_year=_YEAR in spec.variables,
            reference_prediction_year=reference_prediction_year,
            exposure_treatment=exposure_treatment,
        )

    @classmethod
    def from_glm(cls, glm: PoissonGLMFrequencyModel, name: Optional[str] = None, **kwargs: Any) -> PoissonGAMFrequencyModel:
        """Construit un GAM reprenant la spécification et les réglages de codage d'un GLM.

        Args:
            glm: Modèle GLM de Poisson servant de référence.
            name: Nom optionnel du GAM (dérivé de `glm.name` par défaut).
            **kwargs: Hyperparamètres supplémentaires transmis au constructeur.

        Returns:
            Nouvelle instance non ajustée de `PoissonGAMFrequencyModel`.
        """
        hp = glm.hyperparameters
        kwargs.setdefault("exposure_treatment", glm.exposure_treatment)
        return cls(
            glm.spec,
            name=name or glm.name.replace("GLM", "GAM"),
            reference_prediction_year=glm.reference_prediction_year,
            min_level_exposure=float(hp["min_level_exposure"]),
            **kwargs,
        )

    @property
    def spec(self) -> GLMSpec:
        """Spécification du GLM de départ."""
        return self._spec

    @property
    def name(self) -> str:
        """Nom du modèle."""
        return self._name

    @property
    def smooth_variables(self) -> tuple[str, ...]:
        """Variables lissées."""
        return smooth_variables(self._spec)

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres du GAM."""
        return {
            "name": self._name,
            "spec": json.dumps(self._spec.to_dict(), sort_keys=True, ensure_ascii=True),
            "n_basis": self._n_basis,
            "degree": self._degree,
            "penalty_order": self._penalty_order,
            "log10_lambda_grid": self._log10_lambda_grid,
            "criterion": self._criterion,
            "gamma": self._gamma,
            "knots": self._knots,
            "boundary_quantiles": self._boundary_quantiles,
            "interaction_smooths": self._interaction_smooths,
            "n_inter_basis": self._n_inter_basis,
            "min_level_exposure": self._min_level_exposure,
            "max_pirls_iter": self._max_pirls_iter,
            "pirls_tol": self._pirls_tol,
        }

    def _with_active_features(self, active_features: tuple[str, ...]) -> Self:
        """Retire de la spécification les variables dégénérées de l'échantillon."""
        clone = super()._with_active_features(active_features)
        spec = self._spec
        for v in self._spec.variables:
            if v not in active_features and v in spec.variables:
                spec = spec.without(v)
        object.__setattr__(clone, "_spec", spec)
        object.__setattr__(clone, "_features", spec.variables)
        return clone

    @staticmethod
    def _scale_values(variable: str, ds: PolicyDataset, transform: str, shift: float) -> tuple[np.ndarray, np.ndarray]:
        """Calcule les valeurs `u` sur l'échelle de la spline et le masque d'activité."""
        x = numeric_values(variable, ds)
        act = active_mask(variable, ds) & np.isfinite(x)
        if transform == "log":
            with np.errstate(invalid="ignore", divide="ignore"):
                u = np.log(np.clip(x + shift, 1e-12, None))
        else:
            u = x
        return u, act

    def _learn_smooth(self, variable: str, ds: PolicyDataset, transform: str = "identity", shift: float = 0.0) -> tuple[Optional[dict[str, Any]], Optional[np.ndarray]]:
        """Apprend la base, les contraintes et la pénalité d'une spline, ou `(None, None)` si la variable est trop pauvre."""
        u, act = self._scale_values(variable, ds, transform, shift)
        ua = u[act]
        if np.unique(ua).size < _MIN_DISTINCT_FOR_SMOOTH:
            return None, None
        exposure = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
        w = exposure[act]
        xa = numeric_values(variable, ds)[act]
        lo, hi = _domain(ua, w, self._boundary_quantiles)
        knots = _spline_knots(ua, w, lo, hi, self._n_basis, self._degree, self._knots)
        fill = float(np.median(ua))
        uf = np.where(act, u, fill)
        basis = _bspline_basis(uf, knots, self._degree, lo, hi) * act[:, None]
        w_full = np.where(act, exposure, 0.0)
        # Identifiabilité : spline orthogonale à la constante et à la pente de u, pondérée par l'exposition.
        constraints = np.vstack([w_full @ basis, (uf * w_full) @ basis])
        null_space = _constraint_null_space(constraints)
        penalty = null_space.T @ _difference_penalty(self._n_basis, self._penalty_order) @ null_space
        for arr in (knots, null_space):
            arr.flags.writeable = False
        sm = {"kind": "s", "variable": variable, "transform": transform, "shift": float(shift), "knots": knots,
              "u_min": lo, "u_max": hi, "x_min": float(np.min(xa)), "x_max": float(np.max(xa)),
              "fill": float(np.median(xa)), "u_fill": fill, "null_space": null_space, "penalty": penalty}
        return sm, basis @ null_space

    def _smooth_basis(self, smooth: Mapping[str, Any], u: np.ndarray) -> np.ndarray:
        """Évalue les colonnes contraintes d'une spline aux valeurs `u`."""
        return _bspline_basis(u, smooth["knots"], self._degree, smooth["u_min"], smooth["u_max"]) @ smooth["null_space"]

    def _smooth_columns(self, smooth: Mapping[str, Any], ds: PolicyDataset) -> np.ndarray:
        """Construit les colonnes contraintes d'une spline ou d'un terme tensoriel `ti`."""
        if smooth["kind"] == "ti":
            return self._tensor_columns(smooth, ds)
        u, act = self._scale_values(smooth["variable"], ds, smooth["transform"], smooth["shift"])
        return self._smooth_basis(smooth, np.where(act, u, smooth["u_fill"])) * act[:, None]

    def _tensor_marginal(self, ds: PolicyDataset, sm: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        """Construit une marge B-splines centrée pour un terme produit tensoriel `ti`."""
        u, act = self._scale_values(sm["variable"], ds, sm["transform"], sm["shift"])
        ua = u[act]
        exposure = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
        w = exposure[act]
        knots = _spline_knots(ua, w, sm["u_min"], sm["u_max"], self._n_inter_basis, self._degree, self._knots)
        basis = _bspline_basis(np.where(act, u, sm["u_fill"]), knots, self._degree, sm["u_min"], sm["u_max"]) * act[:, None]
        w_full = np.where(act, exposure, 0.0)
        center = _constraint_null_space((w_full @ basis)[None, :])
        knots.flags.writeable = False
        center.flags.writeable = False
        return (basis @ center) * act[:, None], {"variable": sm["variable"], "transform": sm["transform"], "shift": sm["shift"],
                                                  "u_min": sm["u_min"], "u_max": sm["u_max"], "u_fill": sm["u_fill"],
                                                  "knots": knots, "center": center}

    def _marginal_columns(self, marg: Mapping[str, Any], ds: PolicyDataset) -> np.ndarray:
        """Évalue les colonnes d'une marge centrée sur le jeu de données."""
        u, act = self._scale_values(marg["variable"], ds, marg["transform"], marg["shift"])
        basis = _bspline_basis(np.where(act, u, marg["u_fill"]), marg["knots"], self._degree, marg["u_min"], marg["u_max"])
        return (basis @ marg["center"]) * act[:, None]

    def _learn_tensor(self, sa: Mapping[str, Any], sb: Mapping[str, Any], ds: PolicyDataset, par_col: np.ndarray) -> tuple[Optional[list[dict[str, Any]]], Optional[np.ndarray]]:
        """Apprend la base produit tensoriel `ti` et ses deux pénalités marginales, ou `(None, None)` si la base est vide."""
        ma, marg_a = self._tensor_marginal(ds, sa)
        mb, marg_b = self._tensor_marginal(ds, sb)
        tensor = _row_kron(ma, mb)
        if tensor.shape[1] < 2:
            return None, None
        ua, act_a = self._scale_values(sa["variable"], ds, sa["transform"], sa["shift"])
        ub, act_b = self._scale_values(sb["variable"], ds, sb["transform"], sb["shift"])
        act = act_a & act_b
        if not bool(act.any()):
            return None, None
        exposure = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
        w_full = np.where(act, exposure, 0.0)
        w_act = exposure[act]
        ua_mean = float(np.average(ua[act], weights=w_act))
        ub_mean = float(np.average(ub[act], weights=w_act))
        ua_c = np.where(act, ua - ua_mean, 0.0)
        ub_c = np.where(act, ub - ub_mean, 0.0)
        # Orthogonalité pondérée par l'exposition à [1, u_a, u_b, u_a * u_b, par_col] sur le domaine actif.
        c_rows = np.vstack([w_full, w_full * ua_c, w_full * ub_c, w_full * ua_c * ub_c, w_full * par_col]) @ tensor
        null_space = _constraint_null_space(c_rows)
        if null_space.shape[1] == 0:
            return None, None
        ka, kb = ma.shape[1], mb.shape[1]
        da = marg_a["center"].T @ _difference_penalty(self._n_inter_basis, self._penalty_order) @ marg_a["center"]
        db = marg_b["center"].T @ _difference_penalty(self._n_inter_basis, self._penalty_order) @ marg_b["center"]
        penalties = (null_space.T @ np.kron(da, np.eye(kb)) @ null_space, null_space.T @ np.kron(np.eye(ka), db) @ null_space)
        null_space.flags.writeable = False
        base = {"kind": "ti", "variable": f"ti({sa['variable']},{sb['variable']})", "margins": (marg_a, marg_b), "null_space": null_space}
        parts = [dict(base, penalty=pen) for pen in penalties]
        return parts, tensor @ null_space

    def _tensor_columns(self, smooth: Mapping[str, Any], ds: PolicyDataset) -> np.ndarray:
        """Évalue les colonnes contraintes d'un terme produit tensoriel `ti`."""
        marg_a, marg_b = smooth["margins"]
        return _row_kron(self._marginal_columns(marg_a, ds), self._marginal_columns(marg_b, ds)) @ smooth["null_space"]

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Estime les paramètres du GAM par IRLS pénalisé et calcule les diagnostics d'ajustement."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonGAMFrequencyModel")
        years = self._effective_risk_years(prepared_dataset, fitting=True)
        # Regroupements appris sur la réponse (`fuse_level`) : réappris sur ce seul échantillon, avec le GLM
        # paramétrique de même spécification, pour qu'aucun pli de validation n'y contribue.
        spec = learn_spec_fusions(self._spec, prepared_dataset, make_model=self._fusion_glm)
        par_spec = _parametric_spec(spec)
        design, x_par, names_par, slices = GLMDesign.learn_and_build(par_spec, prepared_dataset, years, self._min_level_exposure, self._reference_prediction_year)
        if self.exposure_treatment == "free":
            slices = {**slices, LOG_EXPOSURE_TERM: slice(len(names_par), len(names_par) + 1)}
            x_par = np.column_stack([x_par, self._log_exposure_covariate(prepared_dataset)[:, None]])
            names_par = (*names_par, LOG_EXPOSURE_TERM)
        smooths, blocks, cols, names = [], [], [x_par], list(names_par)
        start = x_par.shape[1]
        learned: dict[str, dict[str, Any]] = {}
        for v in smooth_variables(spec):
            form = par_spec.term(v).form
            transform = "log" if form == "log" else "identity"
            shift = float(design.bases[v]["shift"]) if transform == "log" else 0.0
            sm, mat = self._learn_smooth(v, prepared_dataset, transform, shift)
            if sm is None or mat is None:
                continue
            learned[v] = sm
            k = mat.shape[1]
            sm["cols"] = slice(start, start + k)
            blocks.append(_PenaltyBlock(sm["cols"], sm.pop("penalty")))
            smooths.append(sm)
            cols.append(mat)
            names.extend(f"s({v}).{j + 1}" for j in range(k))
            start += k
        if self._interaction_smooths:
            for a, b in spec.interactions:
                key = f"{a} x {b}"
                if a not in learned or b not in learned or key not in slices or slices[key].stop - slices[key].start != 1:
                    continue
                parts, mat = self._learn_tensor(learned[a], learned[b], prepared_dataset, x_par[:, slices[key].start])
                if parts is None or mat is None:
                    continue
                k = mat.shape[1]
                sl = slice(start, start + k)
                sm = {key2: val for key2, val in parts[0].items() if key2 != "penalty"}
                sm["cols"] = sl
                for part in parts:
                    blocks.append(_PenaltyBlock(sl, part["penalty"]))
                smooths.append(sm)
                cols.append(mat)
                names.extend(f"{sm['variable']}.{j + 1}" for j in range(k))
                start += k
        x = np.column_stack(cols)
        offset = np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64)
        n, p = x.shape
        # Mise à l'échelle des colonnes pour un système bien conditionné.
        scale = np.sqrt(np.mean(x**2, axis=0))
        scale[scale <= 0.0] = 1.0
        scaled = [_PenaltyBlock(b.cols, b.matrix / np.outer(scale[b.cols], scale[b.cols])) for b in blocks]
        beta_s, log_lam, norm_blocks, info = _pirls(x / scale, y, offset, scaled, self._log10_lambda_grid, self._max_pirls_iter, self._pirls_tol,
                                                    criterion=self._criterion, gamma=self._gamma)
        m_inv_s = scipy.linalg.cho_solve(_cholesky(info["a"] + _penalty_matrix(p, norm_blocks, 10.0**log_lam)), np.eye(p), check_finite=False)
        hat = m_inv_s @ info["a"]
        edf_total = float(np.trace(hat))
        beta = beta_s / scale
        cov = m_inv_s / np.outer(scale, scale)
        mu = np.exp(np.clip(x @ beta + offset, -30.0, 30.0))
        robust_cov = cov @ (x.T @ (x * ((y - mu) ** 2)[:, None])) @ cov
        df_resid = max(n - edf_total, 1.0)
        phi = float(np.sum((y - mu) ** 2 / mu) / df_resid)
        loglik = float(np.sum(y * np.log(mu) - mu - scipy.special.gammaln(y + 1.0)))
        exp_off = np.exp(np.clip(offset, -30.0, 30.0))
        mu0 = exp_off * float(y.sum() / exp_off.sum())
        deviance = _poisson_deviance(y, mu)
        aic = -2.0 * loglik + 2.0 * edf_total
        lam_by_cols: dict[tuple[int, int], list[float]] = {}
        for blk, lam in zip(norm_blocks, log_lam):
            lam_by_cols.setdefault((blk.cols.start, blk.cols.stop), []).append(float(lam))
        for sm in smooths:
            lams = tuple(lam_by_cols[(sm["cols"].start, sm["cols"].stop)])
            sm["log10_lambdas"] = lams
            sm["log10_lambda"] = min(lams)
            sm["edf"] = float(np.trace(hat[sm["cols"], sm["cols"]]))
        stats = {
            "n_obs": int(n), "n_params": int(p), "n_parametric": int(x_par.shape[1]), "edf_total": edf_total,
            "df_resid": df_resid, "deviance": deviance, "mean_deviance": deviance / n, "null_deviance": _poisson_deviance(y, mu0),
            "log_likelihood": loglik, "phi_pearson": phi, "aic": aic,
            "aicc": aic + 2.0 * edf_total * (edf_total + 1.0) / max(n - edf_total - 1.0, 1.0),
            "bic": -2.0 * loglik + edf_total * math.log(n), "gcv": n * deviance / max(n - self._gamma * edf_total, 1.0) ** 2,
            "ubre": deviance / n - 1.0 + 2.0 * self._gamma * edf_total / n,
            "balance": float(y.sum() / mu.sum()), "iterations": int(info["iterations"]), "converged": bool(info["converged"]),
        }
        for arr in (beta, cov, robust_cov):
            arr.flags.writeable = False
        return self._fitted_copy(
            prepared_dataset,
            _spec=spec, _design=design, _smooths=tuple(MappingProxyType(s) for s in smooths), _beta=beta, _names=tuple(names),
            _slices=MappingProxyType(slices), _covariance=cov, _robust_covariance=robust_cov, _stats=MappingProxyType(stats), dispersion=phi,
        )

    def _build_parametric(self, design: GLMDesign, dataset: PolicyDataset, years: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict[str, slice]]:
        """Assemble la partie paramétrique et ajoute le régresseur d'exposition si le mode est libre."""
        x_par, names_par, slices = design.build(dataset, years)
        if self.exposure_treatment == "free":
            col = self._log_exposure_covariate(dataset)[:, None]
            slices = dict(slices)
            slices[LOG_EXPOSURE_TERM] = slice(len(names_par), len(names_par) + 1)
            x_par = np.column_stack([x_par, col])
            names_par = (*names_par, LOG_EXPOSURE_TERM)
        return x_par, names_par, slices

    def _fusion_glm(self, spec: GLMSpec) -> PoissonGLMFrequencyModel:
        """Construit le GLM paramétrique utilisé pour apprendre les regroupements `fuse_level` ou `fuse_steps`."""
        return PoissonGLMFrequencyModel(
            spec,
            name=f"{self._name}_fusion",
            reference_prediction_year=self._reference_prediction_year,
            min_level_exposure=self._min_level_exposure,
            exposure_treatment=self.exposure_treatment,  # type: ignore[arg-type]
        )

    def _design_matrix(self, dataset: PolicyDataset) -> np.ndarray:
        """Assemble la matrice de design complète (partie paramétrique et termes lisses)."""
        assert self._design is not None and self._smooths is not None
        x_par, _, _ = self._build_parametric(self._design, dataset, self._effective_risk_years(dataset))
        return np.column_stack([x_par, *(self._smooth_columns(s, dataset) for s in self._smooths)])

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police du jeu de données."""
        assert self._beta is not None
        eta = self._design_matrix(dataset) @ self._beta + self._total_log_offset(dataset)
        return np.exp(np.clip(eta, -30.0, 30.0))

    def _require_fitted(self) -> None:
        """Vérifie que le modèle est ajusté avant d'accéder aux résultats."""
        if not self._is_fitted:
            raise UnfittedModelError(f"{type(self).__name__} must be fitted first")

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie les diagnostics globaux d'ajustement du GAM.

        Returns:
            Dictionnaire des effectifs, degrés de liberté effectifs, déviances, dispersion, critères
            d'information et ratio d'équilibre.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        self._require_fitted()
        assert self._stats is not None
        return dict(self._stats)

    def smooth_summary(self) -> pd.DataFrame:
        """Résume les degrés de liberté effectifs, le lissage retenu et le domaine de chaque spline.

        Returns:
            Tableau contenant `variable`, `kind` (`s` ou `ti`), `scale` (`identity`, `log` ou `tensor`),
            `edf_nonlinear`, `log10_lambda`, `n_coefficients`, `x_min` et `x_max`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        self._require_fitted()
        assert self._smooths is not None
        return pd.DataFrame(
            [
                {
                    "variable": s["variable"],
                    "kind": s["kind"],
                    "scale": s.get("transform", "tensor"),
                    "edf_nonlinear": s["edf"],
                    "log10_lambda": s["log10_lambda"],
                    "log10_lambdas": s.get("log10_lambdas", (s["log10_lambda"],)),
                    "n_coefficients": int(s["null_space"].shape[1]),
                    "x_min": s.get("x_min", math.nan),
                    "x_max": s.get("x_max", math.nan),
                }
                for s in self._smooths
            ],
            columns=["variable", "kind", "scale", "edf_nonlinear", "log10_lambda", "log10_lambdas", "n_coefficients", "x_min", "x_max"],
        )

    def coefficient_table(self) -> pd.DataFrame:
        """Renvoie les coefficients de la partie paramétrique avec inférence quasi-Poisson.

        Returns:
            Tableau contenant `column`, `term`, `beta`, `relativity`, `ci_low`, `ci_high`,
            `se_quasipoisson` et `p_quasipoisson`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        self._require_fitted()
        assert self._beta is not None and self._covariance is not None and self._robust_covariance is not None and self._names is not None and self._slices is not None
        k = int(self._stats["n_parametric"])
        owner = {0: "(constante)"}
        for term, sl in self._slices.items():
            for i in range(sl.start, sl.stop):
                owner[i] = term
        beta = self._beta[:k]
        phi_eff = max(float(self.dispersion), 1.0)
        df_resid = float(self._stats["df_resid"])
        t_crit = float(scipy.stats.t.ppf(0.975, df=df_resid))
        se = np.sqrt(np.clip(np.diag(self._covariance)[:k], 0.0, None) * phi_eff)
        se_r = np.sqrt(np.clip(np.diag(self._robust_covariance)[:k], 0.0, None))
        with np.errstate(divide="ignore", invalid="ignore"):
            p_q = 2.0 * scipy.stats.t.sf(np.abs(beta / se), df=df_resid)
            p_r = 2.0 * scipy.stats.norm.sf(np.abs(beta / se_r))
        return pd.DataFrame({"column": self._names[:k], "term": [owner[i] for i in range(k)], "beta": beta, "relativity": np.exp(beta),
                             "ci_low": np.exp(beta - t_crit * se), "ci_high": np.exp(beta + t_crit * se),
                             "se_quasipoisson": se, "p_quasipoisson": p_q, "se_robust": se_r, "p_robust": p_r})

    def smooth_effect(self, variable: str, grid: Optional[Sequence[float]] = None, *, reference: Optional[float] = None, robust: bool = False) -> pd.DataFrame:
        """Calcule l'effet principal complet d'une variable lissée relativement à une valeur de référence.

        Args:
            variable: Nom de la variable lissée.
            grid: Valeurs d'évaluation (101 points sur le domaine d'apprentissage par défaut).
            reference: Valeur de référence où la relativité vaut 1 (médiane d'apprentissage par défaut).

        Returns:
            Tableau contenant `x`, `relativity`, `ci_low` et `ci_high` (intervalles quasi-Poisson à 95 %).

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            KeyError: Si `variable` ne correspond pas à un terme lisse.
        """
        self._require_fitted()
        assert self._smooths is not None and self._design is not None and self._beta is not None and self._covariance is not None and self._slices is not None
        sm = next((s for s in self._smooths if s["kind"] == "s" and s["variable"] == variable), None)
        if sm is None:
            raise KeyError(f"{variable!r} is not a smooth term; available: {[s['variable'] for s in self._smooths if s['kind'] == 's']}")
        xs = np.linspace(sm["x_min"], sm["x_max"], 101) if grid is None else np.asarray(grid, dtype=np.float64)
        ref = sm["fill"] if reference is None else float(reference)
        p = self._beta.size

        def rows(values: np.ndarray) -> np.ndarray:
            """Construit les lignes de design paramétrique et lissée évaluées en `values`."""
            out = np.zeros((values.size, p))
            out[:, self._slices[variable]] = self._design.continuous_rows(variable, values)
            u = np.log(np.clip(values + sm["shift"], 1e-12, None)) if sm["transform"] == "log" else values
            out[:, sm["cols"]] = self._smooth_basis(sm, u)
            return out

        lmat = rows(xs) - rows(np.array([ref]))
        eff = lmat @ self._beta
        if robust:
            assert self._robust_covariance is not None
            z_crit = float(scipy.stats.norm.ppf(0.975))
            se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", lmat, self._robust_covariance, lmat), 0.0, None))
            return pd.DataFrame({"x": xs, "relativity": np.exp(eff), "ci_low": np.exp(eff - z_crit * se), "ci_high": np.exp(eff + z_crit * se)})
        phi_eff = max(float(self.dispersion), 1.0)
        t_crit = float(scipy.stats.t.ppf(0.975, df=float(self._stats["df_resid"])))
        se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", lmat, self._covariance * phi_eff, lmat), 0.0, None))
        return pd.DataFrame({"x": xs, "relativity": np.exp(eff), "ci_low": np.exp(eff - t_crit * se), "ci_high": np.exp(eff + t_crit * se)})

    def _rep_ok(self) -> bool:
        """Vérifie la validité des hyperparamètres et la cohérence de l'état d'ajustement."""
        bq = getattr(self, "_boundary_quantiles", (0.0, 1.0))
        if not (
            isinstance(getattr(self, "_spec", None), GLMSpec)
            and isinstance(getattr(self, "_name", None), str)
            and isinstance(getattr(self, "_degree", None), int) and self._degree >= 1
            and isinstance(getattr(self, "_n_basis", None), int) and self._n_basis >= self._degree + 3
            and isinstance(getattr(self, "_penalty_order", None), int) and 1 <= self._penalty_order < self._n_basis
            and len(getattr(self, "_log10_lambda_grid", ())) >= 1
            and getattr(self, "_criterion", None) in _CRITERIA
            and isinstance(getattr(self, "_gamma", None), (int, float)) and math.isfinite(self._gamma) and self._gamma >= 1.0
            and getattr(self, "_knots", None) in _KNOT_MODES
            and len(bq) == 2 and 0.0 <= bq[0] < bq[1] <= 1.0
            and isinstance(getattr(self, "_interaction_smooths", None), bool)
            and isinstance(getattr(self, "_n_inter_basis", None), int) and self._n_inter_basis >= self._degree + 1
            and self._penalty_order < self._n_inter_basis - 1
            and isinstance(getattr(self, "_min_level_exposure", None), (int, float)) and self._min_level_exposure >= 0.0
            and isinstance(getattr(self, "_max_pirls_iter", None), int) and self._max_pirls_iter >= 1
            and isinstance(getattr(self, "_pirls_tol", None), (int, float)) and self._pirls_tol > 0.0
        ):
            return False
        learned = (self._design, self._smooths, self._beta, self._covariance, self._robust_covariance, self._stats, self.dispersion)
        if self.__dict__.get("_is_fitted", False):
            if any(v is None for v in learned):
                return False
        elif any(v is not None for v in learned):
            return False
        return super()._rep_ok()

GAMFrequencyModel = PoissonGAMFrequencyModel
