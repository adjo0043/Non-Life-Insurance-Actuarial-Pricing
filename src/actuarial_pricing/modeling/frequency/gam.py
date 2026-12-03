"""GAM de Poisson pour la fréquence, dérivé d'une spécification de GLM.

Le GAM reprend tels quels les facteurs, la géographie, les regroupements de modalités et les
interactions de la spécification ``GLMSpec`` (même codage que le GLM, appris sur l'échantillon
d'ajustement) et remplace chaque forme continue par sa partie paramétrique plus une spline cubique
pénalisée (P-spline) :

    log mu_i = log(e_i) + x_i' beta + sum_j s_j(u_ij) [+ sum_(a,b) ti(u_ia, u_ib)],

où ``u = log(x + shift)`` si la forme du GLM est ``log`` et ``u = x`` sinon. La partie paramétrique est
la pente de ``u`` (le logarithme standardisé du GLM pour une forme ``log``), et chaque ``s_j`` est
orthogonale, sur l'échantillon d'ajustement, à la constante et à cette pente (restreintes au
sous-ensemble où la variable est définie). Quand le lissage devient infini, le GAM retombe donc
exactement sur le GLM pour les formes ``lin`` et ``log`` (Slide 99) : il ne peut que s'en écarter là
où les données le justifient.

Les nœuds intérieurs sont la moyenne de nœuds équidistants et de quantiles d'exposition de ``u``
(``knots="hybrid"``), sur le domaine borné aux quantiles d'exposition 1 % et 99 % : au-delà, la spline
reste constante et seule la partie paramétrique prolonge l'effet (extrapolation linéaire en ``u``
dans les queues peu exposées).

L'estimation maximise la log-vraisemblance de Poisson pénalisée par ``sum_j lambda_j beta_j' S_j beta_j``
(IRLS pénalisé). Les ``lambda_j`` minimisent par défaut le critère UBRE (C_p de Mallows, échelle de
Poisson connue ``phi = 1``) du modèle de travail, ``RSS + 2 gamma edf`` avec ``gamma = 1.5`` : le
facteur ``gamma > 1`` corrige la tendance de ces critères à sous-lisser des comptages rares. Le
critère GCV ``n RSS / (n - gamma edf)^2`` reste disponible. La constante n'étant pas pénalisée, la
somme des prédictions égale la somme des sinistres observés. L'inférence est quasi-Poisson, avec la
covariance bayésienne ``(X'WX + S)^{-1}``.

Option ``interaction_smooths`` : chaque interaction continue x continue de la spécification reçoit en
plus un lissage produit tensoriel ``ti(u_a, u_b)`` (marges B-splines centrées, deux pénalités),
orthogonal à la colonne d'interaction paramétrique du GLM (ML Slides 111-112).

La comparaison au GLM dont il dérive isole donc l'apport du lissage des variables continues.
"""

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
from actuarial_pricing.modeling.base import FrequencyModel
from actuarial_pricing.modeling.frequency.glm import (
    CONTINUOUS_FORMS,
    GLMDesign,
    GLMSpec,
    GLMTerm,
    PoissonGLMFrequencyModel,
    active_mask,
    numeric_values,
)

__all__ = ["GAMFrequencyModel", "PoissonGAMFrequencyModel", "smooth_variables"]

_YEAR: Final[str] = "admi_risk_year"
_LOG10_LAMBDA_GRID: Final[tuple[float, ...]] = tuple(float(v) for v in np.round(np.arange(-3.0, 7.01, 0.5), 2))
_Z95: Final[float] = 1.959963984540054
_MIN_DISTINCT_FOR_SMOOTH: Final[int] = 6
_CRITERIA: Final[tuple[str, ...]] = ("ubre", "gcv")
_KNOT_MODES: Final[tuple[str, ...]] = ("hybrid", "uniform")


def smooth_variables(spec: GLMSpec) -> tuple[str, ...]:
    """Variables de ``spec`` dont la forme est continue : elles reçoivent une spline dans le GAM."""
    return tuple(t.variable for t in spec.terms if t.form in CONTINUOUS_FORMS)


def _parametric_spec(spec: GLMSpec) -> GLMSpec:
    """Partie paramétrique du GAM : pente de ``log(x + shift)`` pour une forme ``log``, pente de ``x`` sinon.

    Les facteurs, la géographie, les fusions, les interactions et leurs représentations sont inchangés.
    """
    terms = tuple(GLMTerm(t.variable, "log" if t.form == "log" else "lin") if t.form in CONTINUOUS_FORMS else t for t in spec.terms)
    return GLMSpec(terms, spec.interactions, spec.interaction_reps)


# ---------------------------------------------------------------------------------------------
# Bases de splines et pénalités
# ---------------------------------------------------------------------------------------------


def _equispaced_knots(x_min: float, x_max: float, n_basis: int, degree: int) -> np.ndarray:
    """Nœuds équidistants couvrant ``[x_min, x_max]``."""
    n_intervals = n_basis - degree
    h = (x_max - x_min) / n_intervals
    return x_min + h * np.arange(-degree, n_intervals + degree + 1, dtype=np.float64)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probs: Sequence[float] | np.ndarray) -> np.ndarray:
    """Quantiles de ``values`` pondérés par ``weights`` (fonction de répartition empirique interpolée)."""
    order = np.argsort(values, kind="mergesort")
    v, w = values[order], np.maximum(weights[order], 0.0)
    cum = np.cumsum(w)
    total = float(cum[-1]) if cum.size else 0.0
    if total <= 0.0:
        return np.quantile(values, probs)
    mid = (cum - 0.5 * w) / total
    return np.interp(np.asarray(probs, dtype=np.float64), mid, v)


def _domain(u: np.ndarray, w: np.ndarray, boundary: tuple[float, float]) -> tuple[float, float]:
    """Domaine de la spline : quantiles d'exposition ``boundary`` de ``u`` (min et max à défaut)."""
    lo, hi = (float(v) for v in _weighted_quantile(u, w, boundary))
    if not hi > lo:
        lo, hi = float(np.min(u)), float(np.max(u))
    return lo, hi


def _spline_knots(u: np.ndarray, w: np.ndarray, lo: float, hi: float, n_basis: int, degree: int, mode: str) -> np.ndarray:
    """Nœuds d'une base B-splines sur ``[lo, hi]`` : équidistants ou hybrides (moyenne avec les quantiles d'exposition).

    Les nœuds extérieurs prolongent l'espacement du premier et du dernier intervalle.
    """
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
    """Base B-splines évaluée en ``x`` ramené dans ``[x_min, x_max]``."""
    xc = np.clip(np.asarray(x, dtype=np.float64), x_min, x_max)
    return BSpline.design_matrix(xc, knots, degree, extrapolate=False).toarray()


def _difference_penalty(n_basis: int, order: int) -> np.ndarray:
    """Pénalité des différences d'ordre ``order`` des coefficients."""
    d = np.diff(np.eye(n_basis), n=order, axis=0)
    return d.T @ d


def _constraint_null_space(constraints: np.ndarray, n_basis: int) -> np.ndarray:
    """Base des coefficients qui annulent les contraintes linéaires ``constraints``."""
    q, r = np.linalg.qr(constraints.T, mode="complete")
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-10 * max(1.0, float(np.abs(r).max()))))
    return q[:, rank:]


def _row_kron(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Produit de Kronecker ligne à ligne (base produit tensoriel)."""
    return (a[:, :, None] * b[:, None, :]).reshape(a.shape[0], -1)


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Déviance de Poisson totale."""
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0.0, y * np.log(y / mu), 0.0)
    return float(2.0 * np.sum(term - (y - mu)))


def _cholesky(m: np.ndarray) -> tuple[np.ndarray, bool]:
    """Factorisation de Cholesky, avec une petite diagonale en cas d'échec numérique."""
    try:
        return scipy.linalg.cho_factor(m, check_finite=False)
    except np.linalg.LinAlgError:
        m = m.copy()
        m[np.diag_indices_from(m)] += 1e-10 * float(np.trace(m)) / m.shape[0]
        return scipy.linalg.cho_factor(m, check_finite=False)


@dataclass(frozen=True)
class _PenaltyBlock:
    """Pénalité d'un terme lisse sur ses colonnes."""

    cols: slice
    matrix: np.ndarray


def _penalty_matrix(p: int, blocks: Sequence[_PenaltyBlock], lambdas: np.ndarray) -> np.ndarray:
    """Pénalité totale pour des lambdas donnés."""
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


def _criterion_value(rss: float, edf: float, n: int, criterion: str, gamma: float) -> float:
    """Critère de lissage du modèle de travail.

    ``ubre`` : ``RSS + 2 gamma edf`` (C_p de Mallows à échelle connue ``phi = 1``, à une constante près) ;
    ``gcv`` : ``n RSS / (n - gamma edf)^2``.
    """
    if criterion == "gcv":
        return n * rss / max(n - gamma * edf, 1.0) ** 2
    return rss + 2.0 * gamma * edf


def _select_lambdas(a: np.ndarray, b: np.ndarray, zwz: float, blocks: Sequence[_PenaltyBlock], log_lambdas: np.ndarray,
                    grid: Sequence[float], n: int, sweeps: int = 2, *, criterion: str = "ubre", gamma: float = 1.5) -> np.ndarray:
    """Minimise le critère de lissage (UBRE par défaut) terme par terme sur une grille de log10(lambda)."""
    p = a.shape[0]
    current = log_lambdas.copy()
    for _ in range(sweeps):
        changed = False
        for k in range(len(blocks)):
            best_val, best_g = math.inf, current[k]
            for g in grid:
                trial = current.copy()
                trial[k] = g
                _, rss, edf = _solve_working(a, b, zwz, _penalty_matrix(p, blocks, 10.0**trial))
                val = _criterion_value(rss, edf, n, criterion, gamma)
                if val < best_val - 1e-12:
                    best_val, best_g = val, g
            if best_g != current[k]:
                current[k], changed = best_g, True
        if not changed:
            break
    return current


def _pirls(x: np.ndarray, y: np.ndarray, offset: np.ndarray, blocks: Sequence[_PenaltyBlock], grid: Sequence[float],
           max_iter: int, tol: float, *, criterion: str = "ubre", gamma: float = 1.5) -> tuple[np.ndarray, np.ndarray, list[_PenaltyBlock], dict[str, Any]]:
    """IRLS pénalisé : lambdas choisis par le critère tant qu'ils bougent, puis convergence à lambdas fixés."""
    n, p = x.shape
    log_lam = np.zeros(len(blocks))
    beta = np.zeros(p)
    beta[0] = math.log(float(y.sum()) / float(np.exp(np.clip(offset, -30.0, 30.0)).sum()))

    def working(bet: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        eta = np.clip(x @ bet + offset, -30.0, 30.0)
        mu = np.exp(eta)
        z = (eta - offset) + (y - mu) / mu
        xw = x * mu[:, None]
        return x.T @ xw, xw.T @ z, float(np.sum(mu * z * z))

    a, b, zwz = working(beta)
    # Chaque pénalité est mise à l'échelle de l'information de son bloc : lambda = 1 les équilibre.
    blocks = [_PenaltyBlock(blk.cols, blk.matrix * np.linalg.norm(a[blk.cols, blk.cols]) / max(np.linalg.norm(blk.matrix), 1e-12)) for blk in blocks]
    iterations, stable = 0, 0
    if blocks:
        for _ in range(max_iter):
            iterations += 1
            new_log_lam = _select_lambdas(a, b, zwz, blocks, log_lam, grid, n, criterion=criterion, gamma=gamma)
            stable = stable + 1 if np.array_equal(new_log_lam, log_lam) else 0
            log_lam = new_log_lam
            beta, _, _ = _solve_working(a, b, zwz, _penalty_matrix(p, blocks, 10.0**log_lam))
            a, b, zwz = working(beta)
            if stable >= 2:
                break
    s = _penalty_matrix(p, blocks, 10.0**log_lam)

    def penalized(bet: np.ndarray) -> float:
        return _poisson_deviance(y, np.exp(np.clip(x @ bet + offset, -30.0, 30.0))) + float(bet @ s @ bet)

    obj = penalized(beta)
    converged = False
    for _ in range(max_iter):
        iterations += 1
        beta_new, _, _ = _solve_working(a, b, zwz, s)
        step, cand, obj_new = 1.0, beta_new, penalized(beta_new)
        while obj_new > obj and step > 1e-6:
            step *= 0.5
            cand = beta + step * (beta_new - beta)
            obj_new = penalized(cand)
        done = abs(obj - obj_new) <= tol * (abs(obj_new) + 0.1)
        beta, obj = cand, obj_new
        a, b, zwz = working(beta)
        if done:
            converged = True
            break
    return beta, log_lam, blocks, {"a": a, "iterations": iterations, "converged": converged}


# ---------------------------------------------------------------------------------------------
# Modèle
# ---------------------------------------------------------------------------------------------


class PoissonGAMFrequencyModel(FrequencyModel):
    """GAM de Poisson dérivé d'un GLM : codage paramétrique du GLM, splines pénalisées pour le continu.

    Args:
        spec: Spécification du GLM de départ.
        name: Nom du modèle dans les sorties.
        n_basis: Nombre de fonctions B-splines par variable continue.
        degree: Degré des B-splines (3 : cubiques).
        penalty_order: Ordre des différences pénalisées (2 : courbure).
        log10_lambda_grid: Grille de recherche de log10(lambda).
        criterion: Critère de choix des lambdas, ``"ubre"`` (défaut) ou ``"gcv"``.
        gamma: Facteur de parcimonie du critère (>= 1 ; 1.5 par défaut).
        knots: Placement des nœuds intérieurs, ``"hybrid"`` (défaut : moyenne des nœuds équidistants et
            des quantiles d'exposition) ou ``"uniform"``.
        boundary_quantiles: Quantiles d'exposition qui bornent le domaine des splines (au-delà, seule la
            partie paramétrique prolonge l'effet).
        interaction_smooths: Si True, ajoute un lissage ``ti`` à chaque interaction continue x continue.
        n_inter_basis: Nombre de fonctions B-splines de chaque marge d'un ``ti``.
        reference_prediction_year: Exercice appliqué aux polices d'un exercice absent de l'apprentissage.
        min_level_exposure: Exposition minimale d'une modalité gardée distincte (comme le GLM).
        max_pirls_iter: Nombre maximal d'itérations de l'IRLS pénalisé.
        pirls_tol: Tolérance relative sur la déviance pénalisée.

    Raises:
        TypeError: Si ``spec`` n'est pas une GLMSpec.
        ValueError: Si un hyperparamètre est invalide.
    """

    distribution: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"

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
        knots: str = "hybrid",
        boundary_quantiles: tuple[float, float] = (0.01, 0.99),
        interaction_smooths: bool = False,
        n_inter_basis: int = 5,
        reference_prediction_year: int = 2024,
        min_level_exposure: float = 100.0,
        max_pirls_iter: int = 50,
        pirls_tol: float = 1e-8,
    ) -> None:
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
        self._stats: Optional[Mapping[str, Any]] = None
        self.dispersion: Optional[float] = None
        super().__init__(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            spec.variables,
            include_risk_year=_YEAR in spec.variables,
            reference_prediction_year=reference_prediction_year,
            exposure_treatment="offset",
        )

    @classmethod
    def from_glm(cls, glm: PoissonGLMFrequencyModel, name: Optional[str] = None, **kwargs: Any) -> PoissonGAMFrequencyModel:
        """GAM de même spécification et de mêmes réglages de codage qu'un GLM."""
        hp = glm.hyperparameters
        return cls(glm.spec, name=name or glm.name.replace("GLM", "GAM"), reference_prediction_year=glm.reference_prediction_year,
                   min_level_exposure=float(hp["min_level_exposure"]), **kwargs)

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

    # --- termes lisses ---------------------------------------------------------------------

    @staticmethod
    def _scale_values(variable: str, ds: PolicyDataset, transform: str, shift: float) -> tuple[np.ndarray, np.ndarray]:
        """Valeurs ``u`` de la variable sur l'échelle de la spline et masque des polices où elle est définie."""
        x = numeric_values(variable, ds)
        act = active_mask(variable, ds) & np.isfinite(x)
        if transform == "log":
            with np.errstate(invalid="ignore", divide="ignore"):
                u = np.log(np.clip(x + shift, 1e-12, None))
        else:
            u = x
        return u, act

    def _learn_smooth(self, variable: str, ds: PolicyDataset, transform: str = "identity", shift: float = 0.0) -> Optional[dict[str, Any]]:
        """Base, contraintes et pénalité de la spline d'une variable ; None si la variable est trop pauvre."""
        u, act = self._scale_values(variable, ds, transform, shift)
        ua = u[act]
        if np.unique(ua).size < _MIN_DISTINCT_FOR_SMOOTH:
            return None
        w = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)[act]
        xa = numeric_values(variable, ds)[act]
        lo, hi = _domain(ua, w, self._boundary_quantiles)
        knots = _spline_knots(ua, w, lo, hi, self._n_basis, self._degree, self._knots)
        fill = float(np.median(ua))
        uf = np.where(act, u, fill)
        basis = _bspline_basis(uf, knots, self._degree, lo, hi) * act[:, None]
        # Identifiabilité : spline orthogonale à la constante et à la pente de u sur le sous-ensemble actif.
        constraints = np.vstack([act.astype(np.float64) @ basis, (uf * act) @ basis])
        null_space = _constraint_null_space(constraints, self._n_basis)
        penalty = null_space.T @ _difference_penalty(self._n_basis, self._penalty_order) @ null_space
        for arr in (knots, null_space):
            arr.flags.writeable = False
        return {"kind": "s", "variable": variable, "transform": transform, "shift": float(shift), "knots": knots,
                "u_min": lo, "u_max": hi, "x_min": float(np.min(xa)), "x_max": float(np.max(xa)),
                "fill": float(np.median(xa)), "u_fill": fill, "null_space": null_space, "penalty": penalty}

    def _smooth_basis(self, smooth: Mapping[str, Any], u: np.ndarray) -> np.ndarray:
        """Colonnes contraintes d'une spline aux valeurs ``u`` (échelle de la spline)."""
        return _bspline_basis(u, smooth["knots"], self._degree, smooth["u_min"], smooth["u_max"]) @ smooth["null_space"]

    def _smooth_columns(self, smooth: Mapping[str, Any], ds: PolicyDataset) -> np.ndarray:
        """Colonnes contraintes d'une spline (ou d'un ``ti``) selon la base apprise."""
        if smooth["kind"] == "ti":
            return self._tensor_columns(smooth, ds)
        u, act = self._scale_values(smooth["variable"], ds, smooth["transform"], smooth["shift"])
        return self._smooth_basis(smooth, np.where(act, u, smooth["u_fill"])) * act[:, None]

    def _tensor_marginal(self, ds: PolicyDataset, sm: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        """Marge centrée d'un ``ti`` : B-splines à ``n_inter_basis`` fonctions sur le domaine de la spline principale."""
        u, act = self._scale_values(sm["variable"], ds, sm["transform"], sm["shift"])
        ua = u[act]
        w = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)[act]
        knots = _spline_knots(ua, w, sm["u_min"], sm["u_max"], self._n_inter_basis, self._degree, self._knots)
        basis = _bspline_basis(np.where(act, u, sm["u_fill"]), knots, self._degree, sm["u_min"], sm["u_max"]) * act[:, None]
        center = _constraint_null_space((act.astype(np.float64) @ basis)[None, :], self._n_inter_basis)
        knots.flags.writeable = False
        center.flags.writeable = False
        return (basis @ center) * act[:, None], {"variable": sm["variable"], "transform": sm["transform"], "shift": sm["shift"],
                                                  "u_min": sm["u_min"], "u_max": sm["u_max"], "u_fill": sm["u_fill"],
                                                  "knots": knots, "center": center}

    def _marginal_columns(self, marg: Mapping[str, Any], ds: PolicyDataset) -> np.ndarray:
        u, act = self._scale_values(marg["variable"], ds, marg["transform"], marg["shift"])
        basis = _bspline_basis(np.where(act, u, marg["u_fill"]), marg["knots"], self._degree, marg["u_min"], marg["u_max"])
        return (basis @ marg["center"]) * act[:, None]

    def _learn_tensor(self, sa: Mapping[str, Any], sb: Mapping[str, Any], ds: PolicyDataset, par_col: np.ndarray) -> Optional[list[dict[str, Any]]]:
        """Lissage ``ti(u_a, u_b)`` : produit des marges centrées, orthogonal à la constante, aux effets principaux,
        au plan bilinéaire ``u_a * u_b`` (espace nul des pénalités) et à la colonne d'interaction paramétrique.

        Renvoie un élément par pénalité (deux, sur les mêmes colonnes), ou None si la base est vide.
        """
        ma, marg_a = self._tensor_marginal(ds, sa)
        mb, marg_b = self._tensor_marginal(ds, sb)
        tensor = _row_kron(ma, mb)
        if tensor.shape[1] < 2:
            return None
        ua, act_a = self._scale_values(sa["variable"], ds, sa["transform"], sa["shift"])
        ub, act_b = self._scale_values(sb["variable"], ds, sb["transform"], sb["shift"])
        act = act_a & act_b
        if not bool(act.any()):
            return None
        ua_c = np.where(act, ua - float(np.mean(ua[act])), 0.0)
        ub_c = np.where(act, ub - float(np.mean(ub[act])), 0.0)
        # Orthogonalité à [1, u_a, u_b, u_a * u_b, par_col] sur le domaine actif : garantit une moyenne nulle,
        # la séparation des effets principaux et l'absence de composante non pénalisée quand lambda -> +infini.
        c_rows = np.vstack([act.astype(np.float64), ua_c, ub_c, ua_c * ub_c, par_col]) @ tensor
        null_space = _constraint_null_space(c_rows, tensor.shape[1])
        if null_space.shape[1] == 0:
            return None
        ka, kb = ma.shape[1], mb.shape[1]
        da = marg_a["center"].T @ _difference_penalty(self._n_inter_basis, self._penalty_order) @ marg_a["center"]
        db = marg_b["center"].T @ _difference_penalty(self._n_inter_basis, self._penalty_order) @ marg_b["center"]
        penalties = (null_space.T @ np.kron(da, np.eye(kb)) @ null_space, null_space.T @ np.kron(np.eye(ka), db) @ null_space)
        null_space.flags.writeable = False
        base = {"kind": "ti", "variable": f"ti({sa['variable']},{sb['variable']})", "margins": (marg_a, marg_b), "null_space": null_space}
        return [dict(base, penalty=pen) for pen in penalties]

    def _tensor_columns(self, smooth: Mapping[str, Any], ds: PolicyDataset) -> np.ndarray:
        marg_a, marg_b = smooth["margins"]
        return _row_kron(self._marginal_columns(marg_a, ds), self._marginal_columns(marg_b, ds)) @ smooth["null_space"]

    # --- estimation ------------------------------------------------------------------------

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonGAMFrequencyModel")
        years = self._effective_risk_years(prepared_dataset, fitting=True)
        par_spec = _parametric_spec(self._spec)
        design = GLMDesign.learn(par_spec, prepared_dataset, years, self._min_level_exposure, self._reference_prediction_year)
        x_par, names_par, slices = design.build(prepared_dataset, years)
        smooths, blocks, cols, names = [], [], [x_par], list(names_par)
        start = x_par.shape[1]
        learned: dict[str, dict[str, Any]] = {}
        for v in smooth_variables(self._spec):
            form = par_spec.term(v).form
            transform = "log" if form == "log" else "identity"
            shift = float(design.bases[v]["shift"]) if transform == "log" else 0.0
            sm = self._learn_smooth(v, prepared_dataset, transform, shift)
            if sm is None:
                continue
            learned[v] = sm
            mat = self._smooth_columns(sm, prepared_dataset)
            k = mat.shape[1]
            sm["cols"] = slice(start, start + k)
            blocks.append(_PenaltyBlock(sm["cols"], sm.pop("penalty")))
            smooths.append(sm)
            cols.append(mat)
            names.extend(f"s({v}).{j + 1}" for j in range(k))
            start += k
        if self._interaction_smooths:
            for a, b in self._spec.interactions:
                key = f"{a} x {b}"
                if a not in learned or b not in learned or key not in slices or slices[key].stop - slices[key].start != 1:
                    continue
                parts = self._learn_tensor(learned[a], learned[b], prepared_dataset, x_par[:, slices[key].start])
                if parts is None:
                    continue
                mat = self._tensor_columns(parts[0], prepared_dataset)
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
        df_resid = max(n - edf_total, 1.0)
        phi = float(np.sum((y - mu) ** 2 / mu) / df_resid)
        loglik = float(np.sum(y * np.log(mu) - mu - scipy.special.gammaln(y + 1.0)))
        mu0 = np.exp(offset) * float(y.sum() / np.exp(offset).sum())
        deviance = _poisson_deviance(y, mu)
        aic = -2.0 * loglik + 2.0 * edf_total
        lam_by_cols: dict[tuple[int, int], list[float]] = {}
        for blk, lam in zip(norm_blocks, log_lam):
            lam_by_cols.setdefault((blk.cols.start, blk.cols.stop), []).append(float(lam))
        for sm in smooths:
            sm["log10_lambda"] = min(lam_by_cols[(sm["cols"].start, sm["cols"].stop)])
            sm["edf"] = float(np.trace(hat[sm["cols"], sm["cols"]]))
        stats = {
            "n_obs": int(n), "n_params": int(p), "n_parametric": int(x_par.shape[1]), "edf_total": edf_total,
            "df_resid": df_resid, "deviance": deviance, "mean_deviance": deviance / n, "null_deviance": _poisson_deviance(y, mu0),
            "log_likelihood": loglik, "phi_pearson": phi, "aic": aic,
            "aicc": aic + 2.0 * edf_total * (edf_total + 1.0) / max(n - edf_total - 1.0, 1.0),
            "bic": -2.0 * loglik + edf_total * math.log(n), "gcv": n * deviance / df_resid**2,
            "ubre": deviance / n - 1.0 + 2.0 * self._gamma * edf_total / n,
            "balance": float(y.sum() / mu.sum()), "iterations": int(info["iterations"]), "converged": bool(info["converged"]),
        }
        for arr in (beta, cov):
            arr.flags.writeable = False
        return self._fitted_copy(
            prepared_dataset,
            _design=design, _smooths=tuple(MappingProxyType(s) for s in smooths), _beta=beta, _names=tuple(names),
            _slices=MappingProxyType(slices), _covariance=cov, _stats=MappingProxyType(stats), dispersion=phi,
        )

    def _design_matrix(self, dataset: PolicyDataset) -> np.ndarray:
        assert self._design is not None and self._smooths is not None
        x_par, _, _ = self._design.build(dataset, self._effective_risk_years(dataset))
        return np.column_stack([x_par, *(self._smooth_columns(s, dataset) for s in self._smooths)])

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        assert self._beta is not None
        eta = self._design_matrix(dataset) @ self._beta + self._total_log_offset(dataset)
        return np.exp(np.clip(eta, -30.0, 30.0))

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise UnfittedModelError(f"{type(self).__name__} must be fitted first")

    # --- résultats -------------------------------------------------------------------------

    def diagnostics_summary(self) -> dict[str, Any]:
        """Effectifs, edf, déviances, dispersion, critères d'information et équilibre."""
        self._require_fitted()
        assert self._stats is not None
        return dict(self._stats)

    def smooth_summary(self) -> pd.DataFrame:
        """Pour chaque lissage : edf de la partie non linéaire, log10(lambda) retenu et domaine.

        Returns:
            Tableau ``variable, kind, scale, edf_nonlinear, log10_lambda, n_coefficients, x_min, x_max`` ;
            ``kind`` vaut ``s`` (spline d'une variable) ou ``ti`` (produit tensoriel d'une interaction),
            ``scale`` l'échelle de la spline (``identity`` ou ``log``).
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
                    "n_coefficients": int(s["null_space"].shape[1]),
                    "x_min": s.get("x_min", math.nan),
                    "x_max": s.get("x_max", math.nan),
                }
                for s in self._smooths
            ],
            columns=["variable", "kind", "scale", "edf_nonlinear", "log10_lambda", "n_coefficients", "x_min", "x_max"],
        )

    def coefficient_table(self) -> pd.DataFrame:
        """Coefficients de la partie paramétrique (sans les coefficients de spline), inférence quasi-Poisson.

        Returns:
            Tableau ``column, term, beta, relativity, ci_low, ci_high, se_quasipoisson, p_quasipoisson``.
        """
        self._require_fitted()
        assert self._beta is not None and self._covariance is not None and self._names is not None and self._slices is not None
        k = int(self._stats["n_parametric"])
        owner = {0: "(constante)"}
        for term, sl in self._slices.items():
            for i in range(sl.start, sl.stop):
                owner[i] = term
        beta = self._beta[:k]
        se = np.sqrt(np.clip(np.diag(self._covariance)[:k], 0.0, None) * float(self.dispersion))
        with np.errstate(divide="ignore", invalid="ignore"):
            p_q = 2.0 * scipy.stats.t.sf(np.abs(beta / se), df=float(self._stats["df_resid"]))
        return pd.DataFrame({"column": self._names[:k], "term": [owner[i] for i in range(k)], "beta": beta, "relativity": np.exp(beta),
                             "ci_low": np.exp(beta - _Z95 * se), "ci_high": np.exp(beta + _Z95 * se), "se_quasipoisson": se, "p_quasipoisson": p_q})

    def smooth_effect(self, variable: str, grid: Optional[Sequence[float]] = None, *, reference: Optional[float] = None) -> pd.DataFrame:
        """Effet principal complet (partie paramétrique plus spline) d'une variable lissée, relatif à une référence.

        Args:
            variable: Variable lissée.
            grid: Valeurs où évaluer l'effet (101 points du domaine d'apprentissage par défaut).
            reference: Valeur où la relativité vaut 1 (médiane d'apprentissage par défaut).

        Returns:
            Tableau ``x, relativity, ci_low, ci_high`` (intervalles quasi-Poisson à 95 %).

        Raises:
            KeyError: Si ``variable`` n'est pas lissée.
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
            out = np.zeros((values.size, p))
            out[:, self._slices[variable]] = self._design.continuous_rows(variable, values)
            u = np.log(np.clip(values + sm["shift"], 1e-12, None)) if sm["transform"] == "log" else values
            out[:, sm["cols"]] = self._smooth_basis(sm, u)
            return out

        lmat = rows(xs) - rows(np.array([ref]))
        eff = lmat @ self._beta
        se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", lmat, self._covariance * float(self.dispersion), lmat), 0.0, None))
        return pd.DataFrame({"x": xs, "relativity": np.exp(eff), "ci_low": np.exp(eff - _Z95 * se), "ci_high": np.exp(eff + _Z95 * se)})

    def _rep_ok(self) -> bool:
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
        learned = (self._design, self._smooths, self._beta, self._covariance, self._stats, self.dispersion)
        if self.__dict__.get("_is_fitted", False):
            if any(v is None for v in learned):
                return False
        elif any(v is not None for v in learned):
            return False
        return super()._rep_ok()


GAMFrequencyModel = PoissonGAMFrequencyModel
