"""Modèle additif généralisé (GAM) Gamma à P-splines pénalisées (PIRLS + GCV) pour la sévérité."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Optional, Self

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.optimize
from scipy.interpolate import BSpline

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, NUMERIC_FEATURES, SeverityModel

from ._design import (
    SeverityDesign,
    _active_mask,
    profile_gamma_dispersion,
    severity_log_likelihood,
    weighted_gamma_deviance,
)

if TYPE_CHECKING:
    from .glm import GammaGLMSeverityModel

__all__ = ["GAMSeverityModel"]

_GEO_GRANULARITIES: Final[frozenset[str]] = frozenset({"region", "province", "postcode"})
_SMOOTHING_METHODS: Final[frozenset[str]] = frozenset({"gcv", "fixed"})
_CONTINUOUS_FORMS: Final[frozenset[str]] = frozenset({"lin", "log", "quad"})
_LOG_LAM_BOUNDS: Final[tuple[float, float]] = (-8.0, 15.0)
_COARSE_LOG_LAMS: Final[tuple[float, ...]] = (-2.0, 0.0, 2.0, 4.0, 7.0, 11.0)


def _is_int(x: object, minimum: int = 1) -> bool:
    """Vérifie que `x` est un entier (hors booléen) supérieur ou égal à `minimum`."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    """Vérifie que `x` est un réel fini compris dans l'intervalle spécifié."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


def _freeze_tuple(x: object) -> object:
    """Convertit une séquence en tuple immuable de tuples."""
    if isinstance(x, (str, bytes)) or not isinstance(x, Sequence):
        return x
    return tuple(tuple(e) if isinstance(e, list) else e for e in x)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Calcule les quantiles pondérés de `values` par interpolation linéaire."""
    order = np.argsort(values, kind="mergesort")
    v, w = values[order], np.maximum(weights[order], 0.0)
    cum = np.cumsum(w)
    total = float(cum[-1]) if cum.size else 0.0
    if total <= 0.0:
        return np.quantile(values, probs)
    mid = (cum - 0.5 * w) / total
    return np.interp(probs, mid, v)


def _hybrid_knots(u: np.ndarray, w: np.ndarray, lo: float, hi: float, n_basis: int, degree: int) -> np.ndarray:
    """Construit des nœuds B-splines hybrides (moyenne équidistants + quantiles pondérés) sur `[lo, hi]`."""
    m = max(n_basis - degree, 1)
    probs = np.linspace(0.0, 1.0, m + 1)
    uniform = lo + (hi - lo) * probs
    inside = (u >= lo) & (u <= hi)
    quant = _weighted_quantile(u[inside], w[inside], probs) if int(inside.sum()) > m else uniform
    breaks = 0.5 * (uniform + quant)
    breaks[0], breaks[-1] = lo, hi
    breaks = np.maximum.accumulate(breaks)
    if bool(np.any(np.diff(breaks) <= 1e-9 * max(hi - lo, 1e-12))):
        breaks = uniform
    h0, h1 = breaks[1] - breaks[0], breaks[-1] - breaks[-2]
    left = breaks[0] - h0 * np.arange(degree, 0, -1, dtype=np.float64)
    right = breaks[-1] + h1 * np.arange(1, degree + 1, dtype=np.float64)
    return np.concatenate([left, breaks, right])


def _bspline_basis(u: np.ndarray, knots: np.ndarray, degree: int, u_lo: float, u_hi: float) -> np.ndarray:
    """Évalue la base B-splines sur `u` borné dans `[u_lo, u_hi]`."""
    uc = np.clip(np.asarray(u, dtype=np.float64), u_lo, u_hi)
    return BSpline.design_matrix(uc, knots, degree, extrapolate=False).toarray()


def _constraint_null_space(constraints: np.ndarray) -> np.ndarray:
    """Calcule une base orthogonale de l'espace nul des contraintes linéaires."""
    q, r = np.linalg.qr(constraints.T, mode="complete")
    rank = int(np.sum(np.abs(np.diag(r)) > 1e-10 * max(1.0, float(np.abs(r).max()))))
    return q[:, rank:]


def _learn_pspline_term(
    col: str,
    raw_x: np.ndarray,
    active: np.ndarray,
    weights: np.ndarray,
    *,
    lo: float,
    hi: float,
    median: float,
    form: str,
    n_splines: int,
    spline_order: int,
) -> Mapping[str, Any]:
    """Apprend la tendance paramétrique (`lin` ou `log`) et la déviation B-spline orthogonalisée."""
    use_log = form == "log"
    shift = 0.0 if (not use_log or lo > 0.0) else (1.0 - lo)
    xc_all = np.clip(np.where(active, raw_x, median), lo, hi)
    u_all = np.log(np.maximum(xc_all + shift, 1e-12)) if use_log else xc_all
    u_act = u_all[active]
    w_act = weights[active]
    u_lo = float(math.log(max(lo + shift, 1e-12))) if use_log else float(lo)
    u_hi = float(math.log(max(hi + shift, 1e-12))) if use_log else float(hi)
    u_mean = float(np.average(u_act, weights=w_act)) if u_act.size else 0.0
    u_var = float(np.average((u_act - u_mean) ** 2, weights=w_act)) if u_act.size else 1.0
    u_std = math.sqrt(u_var) if u_var > 1e-16 else 1.0

    n_uniq = int(np.unique(u_act).size)
    deg = min(int(spline_order), max(1, n_uniq - 2))
    nb = min(max(int(n_splines), deg + 2), max(deg + 2, n_uniq - 1))

    z_null: Optional[np.ndarray] = None
    knots: Optional[np.ndarray] = None
    penalty: Optional[np.ndarray] = None
    if n_uniq >= deg + 3 and u_hi > u_lo + 1e-12:
        knots_arr = _hybrid_knots(u_act, w_act, u_lo, u_hi, nb, deg)
        b_all = _bspline_basis(u_all, knots_arr, deg, u_lo, u_hi) * active[:, None]
        z_trend = ((u_all - u_mean) / u_std) * active
        w_full = np.where(active, weights, 0.0)
        constraints = np.vstack([w_full @ b_all, (z_trend * w_full) @ b_all])
        z_cand = _constraint_null_space(constraints)
        if z_cand.shape[1] > 0:
            pen_order = 2 if nb >= 3 else 1
            d_mat = np.diff(np.eye(nb), n=pen_order, axis=0)
            pen_raw = z_cand.T @ (d_mat.T @ d_mat) @ z_cand
            b_orth = b_all @ z_cand
            fisher_tr = float(np.trace(b_orth.T @ (b_orth * w_full[:, None]))) / max(b_orth.shape[1], 1)
            pen_tr = float(np.trace(pen_raw)) / max(pen_raw.shape[0], 1)
            pen_arr = pen_raw * (fisher_tr / max(pen_tr, 1e-12))
            knots_arr.flags.writeable = False
            z_cand.flags.writeable = False
            pen_arr.flags.writeable = False
            knots, z_null, penalty = knots_arr, z_cand, pen_arr

    return MappingProxyType(
        {
            "variable": col,
            "lo": float(lo),
            "hi": float(hi),
            "median": float(median),
            "use_log": use_log,
            "shift": float(shift),
            "u_lo": float(u_lo),
            "u_hi": float(u_hi),
            "u_mean": float(u_mean),
            "u_std": float(u_std),
            "degree": int(deg),
            "knots": knots,
            "z_null": z_null,
            "penalty": penalty,
            "n_spline_cols": 0 if z_null is None else int(z_null.shape[1]),
        }
    )


def _eval_pspline_term(
    term: Mapping[str, Any],
    raw_x: np.ndarray,
    active: np.ndarray,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Évalue la colonne de tendance paramétrique et le bloc B-spline orthogonalisé."""
    xc = np.clip(np.where(active, raw_x, float(term["median"])), float(term["lo"]), float(term["hi"]))
    u = np.log(np.maximum(xc + float(term["shift"]), 1e-12)) if term["use_log"] else xc
    z_lin = (((u - float(term["u_mean"])) / float(term["u_std"])) * active)[:, None]
    if term["z_null"] is None or term["knots"] is None:
        return z_lin, None
    b_raw = _bspline_basis(u, term["knots"], int(term["degree"]), float(term["u_lo"]), float(term["u_hi"]))
    b_orth = (b_raw @ term["z_null"]) * active[:, None]
    return z_lin, b_orth


def _cholesky_safe(mat: np.ndarray) -> tuple[np.ndarray, bool]:
    """Factorise `mat` par Cholesky avec stabilisation diagonale minimale en cas de quasi-singularité."""
    try:
        return scipy.linalg.cho_factor(mat, check_finite=False)
    except scipy.linalg.LinAlgError:
        m = mat.copy()
        jitter = max(1e-8 * float(np.trace(m)) / max(m.shape[0], 1), 1e-8)
        m[np.diag_indices_from(m)] += jitter
        return scipy.linalg.cho_factor(m, check_finite=False)


class GAMSeverityModel(SeverityModel):
    """Modèle additif généralisé (GAM) Gamma à lien logarithmique et P-splines pénalisées (PIRLS + GCV)."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        spline_terms: Optional[Sequence[str]] = None,
        tensor_terms: Optional[Sequence[tuple[str, str]]] = None,
        n_splines: int = 8,
        spline_order: int = 3,
        smoothing_lambda: float = 10.0,
        smoothing_method: Literal["gcv", "fixed"] = "gcv",
        gamma_gcv: float = 1.5,
        continuous_forms: Optional[Mapping[str, str]] = None,
        geo_granularity: Literal["region", "province", "postcode"] = "region",
        min_level_claims: float = 10.0,
        winsorize_quantile: Optional[float] = None,
        recalibrate_balance: bool = True,
        by_interactions: Optional[Mapping[str, str]] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
        min_severity_floor: float = 0.0,
    ) -> None:
        """Initialise un modèle GAM de sévérité non ajusté.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            spline_terms: Variables numériques modélisées par P-splines univariées.
            tensor_terms: Paires de variables numériques lissées conjointement (non prises en charge).
            n_splines: Nombre de fonctions de base B-splines par variable lissée.
            spline_order: Degré des B-splines (entre 1 et 5).
            smoothing_lambda: Pénalité de lissage utilisée en mode `'fixed'` (> 0.0).
            smoothing_method: Sélection de la pénalité (`'gcv'` automatique par terme ou `'fixed'`).
            gamma_gcv: Facteur de parcimonie du critère GCV (>= 1.0).
            continuous_forms: Forme de la tendance paramétrique (`'lin'` ou `'log'`) par variable continue.
            geo_granularity: Granularité géographique (`'region'`, `'province'` ou `'postcode'`).
            min_level_claims: Nombre minimal de sinistres pour conserver une modalité.
            winsorize_quantile: Quantile supérieur d'écrêtage de la cible lors de l'ajustement, ou None.
            recalibrate_balance: Recalibre les prédictions pour assurer l'équilibre global en euros si True.
            by_interactions: Interactions optionnelles entre variables lissées et facteurs (non prises en charge).
            include_risk_year: Inclut `admi_risk_year` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction hors apprentissage.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Modélise le ratio `severite / veh_value` si True.
            min_severity_floor: Plancher minimal appliqué aux prédictions de sévérité.

        Raises:
            ValueError: Si un hyperparamètre est invalide.
            NotImplementedError: Si `tensor_terms` ou `by_interactions` est fourni.
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
            model_value_ratio=model_value_ratio,
            min_severity_floor=min_severity_floor,
        )
        self._tensor_terms = () if tensor_terms is None else _freeze_tuple(tensor_terms)
        in_tensor = (
            {f for pair in self._tensor_terms for f in pair}
            if isinstance(self._tensor_terms, tuple)
            else set()
        )
        default_splines = tuple(f for f in self._features if f in NUMERIC_FEATURES and f not in in_tensor)
        self._spline_terms = default_splines if spline_terms is None else _freeze_tuple(spline_terms)
        self._n_splines = n_splines
        self._spline_order = spline_order
        self._smoothing_lambda = (
            float(smoothing_lambda)
            if isinstance(smoothing_lambda, int) and not isinstance(smoothing_lambda, bool)
            else smoothing_lambda
        )
        self._smoothing_method = smoothing_method
        self._gamma_gcv = (
            float(gamma_gcv)
            if isinstance(gamma_gcv, int) and not isinstance(gamma_gcv, bool)
            else gamma_gcv
        )
        self._continuous_forms = MappingProxyType(dict(continuous_forms or {}))
        self._geo_granularity = geo_granularity
        self._min_level_claims = (
            float(min_level_claims)
            if isinstance(min_level_claims, int) and not isinstance(min_level_claims, bool)
            else min_level_claims
        )
        self._winsorize_quantile = winsorize_quantile
        self._recalibrate_balance = recalibrate_balance
        self._by_interactions = MappingProxyType(dict(by_interactions or {}))

        # Attributs renseignés uniquement via _fitted_copy pour préserver l'immuabilité
        self._design: Optional[SeverityDesign] = None
        self._pspline_terms: tuple[Mapping[str, Any], ...] = ()
        self._beta: Optional[np.ndarray] = None
        self._balance_factor: float = 1.0
        self._diagnostics: Optional[Mapping[str, Any]] = None

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GAMSeverityModel")
        if self._tensor_terms or self._by_interactions:
            raise NotImplementedError("GAMSeverityModel ne prend pas en charge tensor_terms ni by_interactions.")
        assert self._rep_ok()

    @classmethod
    def from_glm(
        cls,
        glm: GammaGLMSeverityModel,
        *,
        n_splines: int = 8,
        spline_order: int = 3,
        gamma_gcv: float = 1.5,
        smoothing_method: Literal["gcv", "fixed"] = "gcv",
        smoothing_lambda: float = 10.0,
        extra_smooth_features: Sequence[str] = (),
    ) -> GAMSeverityModel:
        """Construit un GAM Gamma P-splines dérivé de la spécification d'un `GammaGLMSeverityModel`."""
        hp = dict(glm.hyperparameters)
        merged_feats = tuple(dict.fromkeys([*glm.features, *extra_smooth_features]))
        smooth_terms = tuple(f for f in merged_feats if f in NUMERIC_FEATURES)
        forms = dict(hp.get("continuous_forms", {}))
        return cls(
            glm.phase,
            merged_feats,
            spline_terms=smooth_terms,
            n_splines=n_splines,
            spline_order=spline_order,
            smoothing_lambda=smoothing_lambda,
            smoothing_method=smoothing_method,
            gamma_gcv=gamma_gcv,
            continuous_forms=forms,
            geo_granularity=str(hp.get("geo_granularity", "region")),  # type: ignore[arg-type]
            min_level_claims=float(hp.get("min_level_claims", 10.0)),
            winsorize_quantile=hp.get("winsorize_quantile"),
            recalibrate_balance=bool(hp.get("recalibrate_balance", True)),
            include_risk_year=glm.include_risk_year,
            reference_prediction_year=glm.reference_prediction_year,
            base_model=glm.base_model,
            model_value_ratio=glm.model_value_ratio,
            min_severity_floor=glm.min_severity_floor,
        )

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres spécifiques au GAM."""
        return {
            "spline_terms": self._spline_terms,
            "tensor_terms": self._tensor_terms,
            "n_splines": self._n_splines,
            "spline_order": self._spline_order,
            "smoothing_lambda": self._smoothing_lambda,
            "smoothing_method": self._smoothing_method,
            "gamma_gcv": self._gamma_gcv,
            "continuous_forms": dict(self._continuous_forms),
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "winsorize_quantile": self._winsorize_quantile,
            "recalibrate_balance": self._recalibrate_balance,
            "by_interactions": dict(self._by_interactions),
        }

    def _assemble_full_matrix(
        self,
        dataset: PolicyDataset,
        design: SeverityDesign,
        pspline_terms: Sequence[Mapping[str, Any]],
        *,
        effective_years: np.ndarray,
        overrides: Optional[Mapping[str, float]] = None,
    ) -> np.ndarray:
        """Construit la matrice complète `[paramétrique | tendances lisses | déviations B-splines]`."""
        x_param = design.build_parametric(dataset, effective_years=effective_years)
        lin_blocks: list[np.ndarray] = []
        sp_blocks: list[np.ndarray] = []
        n = dataset.size()
        for term in pspline_terms:
            col = str(term["variable"])
            if overrides is not None and col in overrides:
                raw_x = np.full(n, float(overrides[col]), dtype=np.float64)
                act = np.ones(n, dtype=bool)
            else:
                raw_x = np.asarray(dataset.column_array(col), dtype=np.float64)
                act = _active_mask(col, dataset) & np.isfinite(raw_x)
            z_lin, b_orth = _eval_pspline_term(term, raw_x, act)
            lin_blocks.append(z_lin)
            if b_orth is not None:
                sp_blocks.append(b_orth)
        blocks = [x_param, *lin_blocks, *sp_blocks]
        return np.hstack(blocks) if len(blocks) > 1 else x_param

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GAM Gamma par PIRLS pénalisé avec sélection automatique des lissages par GCV."""
        y_raw_target = np.asarray(self._observed_target(prepared_dataset), dtype=np.float64)
        weights = np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        eff_years = self._effective_risk_years(prepared_dataset, fitting=True)

        y_fit = np.maximum(y_raw_target, 1e-8)
        if self._winsorize_quantile is not None:
            y_fit = np.minimum(y_fit, float(np.quantile(y_fit, self._winsorize_quantile)))

        smooth_requested = list(self._spline_terms)
        design = SeverityDesign.learn(
            prepared_dataset,
            self.features,
            effective_years=eff_years,
            include_risk_year=self.include_risk_year,
            reference_year=self.reference_prediction_year,
            weights=weights,
            smooth_features=smooth_requested,
            continuous_forms=self._continuous_forms,
            geo_granularity=self._geo_granularity,
            min_level_claims=self._min_level_claims,
        )

        pspline_terms: list[Mapping[str, Any]] = []
        for spec in design.smooth_specs:
            col = str(spec["variable"])
            raw_x = np.asarray(prepared_dataset.column_array(col), dtype=np.float64)
            act = _active_mask(col, prepared_dataset) & np.isfinite(raw_x)
            pspline_terms.append(
                _learn_pspline_term(
                    col,
                    raw_x,
                    act,
                    weights,
                    lo=float(spec["lo"]),
                    hi=float(spec["hi"]),
                    median=float(spec["median"]),
                    form=str(self._continuous_forms.get(col, "lin")),
                    n_splines=self._n_splines,
                    spline_order=self._spline_order,
                )
            )
        pspline_tuple = tuple(pspline_terms)

        x_full = self._assemble_full_matrix(prepared_dataset, design, pspline_tuple, effective_years=eff_years)
        n_obs, p = x_full.shape
        w_sum = float(np.sum(weights))

        # Localise les blocs de pénalité B-splines dans x_full
        n_param = len(design.column_names)
        col_cursor = n_param + len(pspline_tuple)
        pen_blocks: list[tuple[slice, np.ndarray]] = []
        for term in pspline_tuple:
            nc = int(term["n_spline_cols"])
            if nc > 0 and term["penalty"] is not None:
                pen_blocks.append((slice(col_cursor, col_cursor + nc), term["penalty"]))
                col_cursor += nc

        # Pour une loi Gamma à lien log, la matrice d'information X^T W X est constante au fil du PIRLS.
        xw = x_full * weights[:, None]
        xtwx = x_full.T @ xw
        init_scale = float(np.sum(weights * y_fit) / max(float(np.sum(weights * np.exp(np.clip(offset, -30.0, 30.0)))), 1e-12))
        beta_init = np.zeros(p, dtype=np.float64)
        beta_init[0] = math.log(max(init_scale, 1e-12))

        def _solve_pirls(log_lams: np.ndarray) -> tuple[np.ndarray, float, float, bool]:
            s_pen = np.zeros((p, p), dtype=np.float64)
            for j_idx, (sl, pen_j) in enumerate(pen_blocks):
                lam_j = math.exp(float(np.clip(log_lams[j_idx], _LOG_LAM_BOUNDS[0], _LOG_LAM_BOUNDS[1])))
                s_pen[sl, sl] = lam_j * pen_j
            cho = _cholesky_safe(xtwx + s_pen)

            beta = beta_init.copy()
            eta = np.clip(x_full @ beta + offset, -30.0, 30.0)
            mu = np.exp(eta)
            obj = 0.5 * w_sum * weighted_gamma_deviance(y_fit, mu, weights) + 0.5 * float(beta @ (s_pen @ beta))
            converged = False

            for _ in range(100):
                z = (eta - offset) + (y_fit - mu) / mu
                cand_full = scipy.linalg.cho_solve(cho, xw.T @ z, check_finite=False)
                step = 1.0
                cand, eta_c, mu_c, obj_c = beta, eta, mu, obj
                while True:
                    cand = beta + step * (cand_full - beta)
                    eta_c = np.clip(x_full @ cand + offset, -30.0, 30.0)
                    mu_c = np.exp(eta_c)
                    obj_c = 0.5 * w_sum * weighted_gamma_deviance(y_fit, mu_c, weights) + 0.5 * float(cand @ (s_pen @ cand))
                    if obj_c <= obj + 1e-9 * (abs(obj) + 1.0) or step < 1e-5:
                        break
                    step *= 0.5
                rel_chg = abs(obj - obj_c) / (abs(obj_c) + 0.1)
                beta, eta, mu, obj = cand, eta_c, mu_c, obj_c
                if rel_chg <= 1e-8:
                    converged = True
                    break

            edf_val = float(np.clip(np.trace(scipy.linalg.cho_solve(cho, xtwx, check_finite=False)), 1.0, float(p)))
            dev_fit = float(w_sum * weighted_gamma_deviance(y_fit, mu, weights))
            denom = max(float(n_obs) - self._gamma_gcv * edf_val, 1.0)
            gcv_val = float(n_obs) * dev_fit / (denom * denom)
            return beta, edf_val, gcv_val, converged

        m_pen = len(pen_blocks)
        if m_pen == 0:
            opt_log_lams = np.zeros(0, dtype=np.float64)
        elif self._smoothing_method == "fixed":
            opt_log_lams = np.full(m_pen, math.log(max(float(self._smoothing_lambda), 1e-8)), dtype=np.float64)
        elif m_pen == 1:
            best_g = math.inf
            best_v = 4.0
            for g in _COARSE_LOG_LAMS:
                _, _, gv, _ = _solve_pirls(np.array([g], dtype=np.float64))
                if gv < best_g:
                    best_g, best_v = gv, g
            lo_b = max(_LOG_LAM_BOUNDS[0], best_v - 3.0)
            hi_b = min(_LOG_LAM_BOUNDS[1], best_v + 3.0)
            res_1d = scipy.optimize.minimize_scalar(
                lambda v: _solve_pirls(np.array([float(v)], dtype=np.float64))[2],
                bounds=(lo_b, hi_b),
                method="bounded",
                options={"xatol": 0.1, "maxiter": 30},
            )
            opt_v = float(res_1d.x) if res_1d.success and math.isfinite(float(res_1d.x)) else best_v
            opt_log_lams = np.array([float(np.clip(opt_v, _LOG_LAM_BOUNDS[0], _LOG_LAM_BOUNDS[1]))], dtype=np.float64)
        else:
            best_g = math.inf
            best_vec = np.full(m_pen, 4.0, dtype=np.float64)
            for g in _COARSE_LOG_LAMS:
                vec = np.full(m_pen, g, dtype=np.float64)
                _, _, gv, _ = _solve_pirls(vec)
                if gv < best_g:
                    best_g, best_vec = gv, vec
            res_nd = scipy.optimize.minimize(
                lambda v: _solve_pirls(np.clip(v, _LOG_LAM_BOUNDS[0], _LOG_LAM_BOUNDS[1]))[2],
                best_vec,
                method="Nelder-Mead",
                options={"maxiter": 60, "xatol": 0.15, "fatol": 1e-4},
            )
            opt_log_lams = np.clip(res_nd.x, _LOG_LAM_BOUNDS[0], _LOG_LAM_BOUNDS[1])

        beta, edf_total, gcv_score, converged = _solve_pirls(opt_log_lams)
        learned_lams = tuple(float(math.exp(v)) for v in opt_log_lams.tolist())
        beta_frozen = beta.copy()
        beta_frozen.flags.writeable = False

        raw_preds = np.exp(np.clip(x_full @ beta_frozen + offset, -30.0, 30.0))
        if not bool(np.all(np.isfinite(raw_preds))):
            raise ValueError("GAMSeverityModel a produit des prédictions non finies lors de l'ajustement.")
        raw_preds = np.maximum(raw_preds, 1e-8)

        balance_factor = 1.0
        veh_val = np.asarray(prepared_dataset.column_array("veh_value"), dtype=np.float64) if self.model_value_ratio else None
        if self._recalibrate_balance:
            if veh_val is not None:
                balance_factor = float(
                    np.sum(weights * y_raw_target * veh_val)
                    / max(float(np.sum(weights * raw_preds * veh_val)), 1e-12)
                )
            else:
                balance_factor = float(
                    np.sum(weights * y_raw_target) / max(float(np.sum(weights * raw_preds)), 1e-12)
                )

        cal_preds = np.maximum(balance_factor * raw_preds, 1e-8)
        eval_obs = y_raw_target * veh_val if veh_val is not None else y_raw_target
        eval_preds = np.maximum(cal_preds * veh_val, 1e-8) if veh_val is not None else cal_preds
        scale_null = np.exp(np.clip(offset, -30.0, 30.0)) * (veh_val if veh_val is not None else 1.0)
        dev_total = float(w_sum * weighted_gamma_deviance(eval_obs, eval_preds, weights))
        mu0_scale = float(np.sum(weights * eval_obs) / max(float(np.sum(weights * scale_null)), 1e-12))
        null_dev = float(w_sum * weighted_gamma_deviance(eval_obs, np.maximum(mu0_scale * scale_null, 1e-12), weights))
        df_resid = max(float(n_obs) - edf_total, 1.0)
        phi = max(float(np.sum(weights * ((eval_obs - eval_preds) / eval_preds) ** 2) / df_resid), 1e-8)
        phi_mle = profile_gamma_dispersion(eval_obs, eval_preds, weights)
        ll = severity_log_likelihood(eval_obs, eval_preds, weights, phi_mle, distribution="gamma")
        k_ll = edf_total + 1.0
        aic = -2.0 * ll + 2.0 * k_ll
        aicc = aic + 2.0 * k_ll * (k_ll + 1.0) / max(float(n_obs) - k_ll - 1.0, 1.0)
        bic = -2.0 * ll + math.log(max(n_obs, 1)) * k_ll

        diagnostics = MappingProxyType(
            {
                "n_obs": n_obs,
                "total_claims": w_sum,
                "edf_total": edf_total,
                "n_smooth_terms": len(pspline_tuple),
                "smooth_variables": tuple(str(t["variable"]) for t in pspline_tuple),
                "smoothing_method": self._smoothing_method,
                "gamma_gcv": self._gamma_gcv,
                "smoothing_lambdas": learned_lams,
                "gcv": gcv_score,
                "deviance": dev_total,
                "null_deviance": null_dev,
                "dispersion": phi,
                "log_likelihood": ll,
                "aic": aic,
                "aicc": aicc,
                "bic": bic,
                "converged": converged,
            }
        )

        return self._fitted_copy(
            prepared_dataset,
            _design=design,
            _pspline_terms=pspline_tuple,
            _beta=beta_frozen,
            _balance_factor=balance_factor,
            _diagnostics=diagnostics,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        if self._design is None or self._beta is None:
            raise UnfittedModelError("GAMSeverityModel must be fitted before predict()")
        eff_years = self._effective_risk_years(dataset, fitting=False)
        x_full = self._assemble_full_matrix(dataset, self._design, self._pspline_terms, effective_years=eff_years)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        preds = np.exp(np.clip(x_full @ self._beta + offset, -30.0, 30.0)) * self._balance_factor
        if not bool(np.all(np.isfinite(preds))):
            raise ValueError("GAMSeverityModel a produit des prédictions non finies.")
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie les principaux diagnostics statistiques du modèle GAM ajusté.

        Returns:
            Dictionnaire contenant notamment `edf_total`, les déviances, la dispersion, `gcv` et les lissages.

        Raises:
            UnfittedModelError: Si le modèle n'a pas encore été ajusté.
        """
        if not self._is_fitted or self._diagnostics is None:
            raise UnfittedModelError("GAMSeverityModel must be fitted before diagnostics_summary()")
        return dict(self._diagnostics)

    def smooth_effect(
        self,
        dataset: PolicyDataset,
        variable: str,
        grid: Optional[Sequence[float]] = None,
        *,
        reference: Optional[float] = None,
    ) -> pd.DataFrame:
        """Calcule la courbe d'effet partiel et la relativité centrée d'une variable lissée.

        Args:
            dataset: Jeu de données utilisé pour évaluer l'effet marginal.
            variable: Nom de la variable continue lissée.
            grid: Grille de points d'évaluation optionnelle.
            reference: Valeur de référence pour normaliser la relativité (médiane par défaut).

        Returns:
            DataFrame contenant les colonnes `x`, `severity` et `relativity`.

        Raises:
            UnfittedModelError: Si le modèle n'a pas encore été ajusté.
            KeyError: Si `variable` ne fait pas partie des variables lissées actives.
        """
        if not self._is_fitted or self._design is None or self._beta is None:
            raise UnfittedModelError("GAMSeverityModel must be fitted before smooth_effect()")
        smooth_map = {str(t["variable"]): t for t in self._pspline_terms}
        if variable not in smooth_map:
            raise KeyError(f"{variable!r} is not an active smooth variable; available: {sorted(smooth_map)}")
        spec = smooth_map[variable]
        pts = (
            np.linspace(float(spec["lo"]), float(spec["hi"]), 40)
            if grid is None
            else np.asarray(grid, dtype=np.float64)
        )
        ref_val = float(spec["median"]) if reference is None else float(reference)
        all_pts = np.unique(np.concatenate([pts, [ref_val]]))

        sub = dataset.filter_positive_claims() if int(np.sum(dataset.column_array("claim_number") >= 1)) > 0 else dataset
        eff_years = self._effective_risk_years(sub, fitting=False)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(sub), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        veh_val = np.asarray(sub.column_array("veh_value"), dtype=np.float64) if self.model_value_ratio else None

        means: dict[float, float] = {}
        for v in all_pts.tolist():
            x_v = self._assemble_full_matrix(
                sub,
                self._design,
                self._pspline_terms,
                effective_years=eff_years,
                overrides={variable: float(v)},
            )
            p = np.exp(np.clip(x_v @ self._beta + offset, -30.0, 30.0)) * self._balance_factor
            if veh_val is not None:
                p = p * float(v) if variable == "veh_value" else p * veh_val
            means[float(v)] = float(np.mean(p))

        ref_mean = max(means[ref_val], 1e-12)
        return pd.DataFrame(
            {
                "x": pts,
                "severity": [means[float(v)] for v in pts.tolist()],
                "relativity": [means[float(v)] / ref_mean for v in pts.tolist()],
            }
        )

    def _rep_ok(self) -> bool:
        """Vérifie l'invariant de représentation et la validité des hyperparamètres du GAM."""
        if not super()._rep_ok():
            return False
        numeric = frozenset(self._features) & NUMERIC_FEATURES
        if not (isinstance(self._spline_terms, tuple) and all(isinstance(t, str) and t in numeric for t in self._spline_terms)):
            return False
        if not isinstance(self._tensor_terms, tuple) or not all(
            isinstance(p, tuple) and len(p) == 2 and all(isinstance(t, str) and t in numeric for t in p)
            for p in self._tensor_terms
        ):
            return False
        smoothed = list(self._spline_terms) + [t for pair in self._tensor_terms for t in pair]
        if (numeric and not smoothed) or len(set(smoothed)) != len(smoothed):
            return False
        wins_ok = self._winsorize_quantile is None or _is_real(self._winsorize_quantile, 0.5, 1.0, low_open=True)
        by_ok = isinstance(self._by_interactions, MappingProxyType) and all(
            isinstance(k, str) and isinstance(v, str) for k, v in self._by_interactions.items()
        )
        forms_ok = isinstance(self._continuous_forms, MappingProxyType) and all(
            isinstance(k, str) and v in _CONTINUOUS_FORMS for k, v in self._continuous_forms.items()
        )
        return (
            _is_int(self._spline_order, 1)
            and self._spline_order <= 5
            and _is_int(self._n_splines, self._spline_order + 1)
            and _is_real(self._smoothing_lambda, 0.0, low_open=True)
            and self._smoothing_method in _SMOOTHING_METHODS
            and _is_real(self._gamma_gcv, 1.0)
            and forms_ok
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
            and wins_ok
            and by_ok
            and isinstance(self._recalibrate_balance, bool)
        )
