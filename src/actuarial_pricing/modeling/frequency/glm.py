"""GLM de Poisson pour la fréquence des sinistres, fusion de modalités et sélection par phases."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Optional, Self

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover
    def _threadpool_limits(limits: int = 1):  # type: ignore[misc]
        return nullcontext()

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.special
import scipy.stats

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import LOG_EXPOSURE_TERM, ExposureTreatment, FrequencyModel
from actuarial_pricing.modeling.frequency.glm_design import (
    CONTINUOUS_FORMS,
    INTERACTION_REPS,
    GLMDesign,
    GLMSpec,
    GLMTerm,
    _HINGES,
    _MAX_NUMERIC_FACTOR_LEVELS,
    _PARENT,
    _YEAR,
    _FormUnavailable,
    _allowed_forms,
    _continuous_columns,
    _factor_codes,
    _interaction_block,
    _interaction_rep,
    _is_factor,
    _kind,
    _learn_term,
    _province,  # noqa: F401 - ré-exporté pour les modules consommateurs
    _region,  # noqa: F401 - ré-exporté pour les modules consommateurs
    _term_block,
    active_mask,
    numeric_values,
    phase_variables,
)
from actuarial_pricing.modeling.validation import paired_fold_comparison

__all__ = [
    "CONTINUOUS_FORMS", "GLMDesign", "GLMSpec", "GLMTerm", "INTERACTION_REPS",
    "PhasedGLMSelection", "PoissonGLMFrequencyModel", "SelectionConfig", "SelectionResult",
    "active_mask", "annual_stability", "closest_pair_stat", "learn_fusion",
    "learn_spec_fusions", "load_glm", "merge_groups", "numeric_values", "phase_variables",
]

_Z95: Final[float] = 1.959963984540054
_MAX_ROUNDS: Final[int] = 100


# Estimation IRLS
def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Calcule la déviance de Poisson totale."""
    pos = y > 0.0
    log_part = float(np.dot(y[pos], np.log(y[pos] / mu[pos]))) if bool(np.any(pos)) else 0.0
    return float(2.0 * (log_part - float(np.sum(y)) + float(np.sum(mu))))


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Résout le système linéaire `a x = b` par Cholesky, stabilisation diagonale ou moindres carrés."""
    try:
        return scipy.linalg.cho_solve(scipy.linalg.cho_factor(a, check_finite=False), b, check_finite=False)
    except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
        if a.shape[0] > 1:
            jitter = np.zeros(a.shape[0], dtype=np.float64)
            jitter[1:] = 1e-8
            try:
                return scipy.linalg.cho_solve(scipy.linalg.cho_factor(a + np.diag(jitter), check_finite=False), b, check_finite=False)
            except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
                pass
        return np.linalg.lstsq(a, b, rcond=None)[0]


@dataclass(frozen=True)
class _Fit:
    """Résultat interne d'un ajustement IRLS."""

    beta: np.ndarray
    mu: np.ndarray
    information: np.ndarray
    iterations: int
    converged: bool


def _irls(x: np.ndarray, y: np.ndarray, offset: np.ndarray, *, ridge: float, beta0: Optional[np.ndarray] = None, max_iter: int = 50, tol: float = 1e-10, compute_info: bool = True) -> _Fit:
    """Estime les coefficients du GLM de Poisson à lien log par IRLS avec pénalité ridge hors constante."""
    p = x.shape[1]
    pen = np.full(p, float(ridge))
    pen[0] = 0.0  # constante non pénalisée pour préserver l'équilibre global
    diag_idx = np.diag_indices(p)
    pos = np.flatnonzero(y > 0.0)
    yp = y[pos]
    y_log_y = float(np.dot(yp, np.log(yp))) if pos.size else 0.0
    sum_y = float(np.sum(y))

    def _dev(mu_vec: np.ndarray) -> float:
        lp = (y_log_y - float(np.dot(yp, np.log(mu_vec[pos])))) if pos.size else 0.0
        return 2.0 * (lp - sum_y + float(np.sum(mu_vec)))

    if beta0 is None:
        beta = np.zeros(p)
        beta[0] = math.log(sum_y / float(np.exp(offset).sum()))
    else:
        beta = np.asarray(beta0, dtype=np.float64).copy()
    eta = np.clip(x @ beta + offset, -30.0, 30.0)
    mu = np.exp(eta)
    obj = _dev(mu) + float(np.sum(pen * beta * beta))
    converged, it = False, 0
    xw = np.empty_like(x)
    for it in range(1, max_iter + 1):
        np.multiply(x, mu[:, None], out=xw)
        info = x.T @ xw
        info[diag_idx] += pen
        rhs = x.T @ (mu * (eta - offset) + (y - mu))
        beta_new = _solve(info, rhs)
        step = 1.0
        while True:
            cand = beta + step * (beta_new - beta)
            eta_c = np.clip(x @ cand + offset, -30.0, 30.0)
            mu_c = np.exp(eta_c)
            obj_c = _dev(mu_c) + float(np.sum(pen * cand * cand))
            if obj_c <= obj + 1e-12 * (abs(obj) + 1.0) or step < 1e-6:
                break
            step *= 0.5
        done = abs(obj - obj_c) <= tol * (abs(obj_c) + 0.1)
        beta, eta, mu, obj = cand, eta_c, mu_c, obj_c
        if done:
            converged = True
            break
    if compute_info:
        np.multiply(x, mu[:, None], out=xw)
        final_info = x.T @ xw
        final_info[diag_idx] += pen
    else:
        final_info = np.empty((0, 0), dtype=np.float64)
    return _Fit(beta, mu, final_info, it, converged)


# Modèle GLM
class PoissonGLMFrequencyModel(FrequencyModel):
    """GLM de Poisson à lien logarithmique avec offset d'exposition et inférence Huber-White."""

    distribution: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _SUPPORTS_FREE_EXPOSURE: ClassVar[bool] = True

    def __init__(
        self,
        spec: GLMSpec,
        *,
        name: str = "GLM",
        reference_prediction_year: int = 2024,
        min_level_exposure: float = 100.0,
        ridge: float = 0.0,
        max_iter: int = 50,
        tol: float = 1e-10,
        exposure_treatment: ExposureTreatment = "offset",
    ) -> None:
        if not isinstance(spec, GLMSpec):
            raise TypeError(f"spec must be a GLMSpec, got {type(spec).__name__}")
        self._spec, self._name = spec, name
        self._min_level_exposure, self._ridge = min_level_exposure, ridge
        self._max_iter, self._tol = max_iter, tol
        self._design: Optional[GLMDesign] = None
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

    @property
    def spec(self) -> GLMSpec:
        return self._spec

    @property
    def name(self) -> str:
        return self._name

    def with_spec(self, spec: GLMSpec, name: Optional[str] = None) -> PoissonGLMFrequencyModel:
        """Crée un modèle non ajusté partageant les mêmes réglages pour une autre spécification."""
        return PoissonGLMFrequencyModel(
            spec,
            name=self._name if name is None else name,
            reference_prediction_year=self._reference_prediction_year,
            min_level_exposure=self._min_level_exposure,
            ridge=self._ridge,
            max_iter=self._max_iter,
            tol=self._tol,
            exposure_treatment=self.exposure_treatment,  # type: ignore[arg-type]
        )

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {
            "name": self._name,
            "spec": json.dumps(self._spec.to_dict(), sort_keys=True, ensure_ascii=True),
            "min_level_exposure": self._min_level_exposure,
            "ridge": self._ridge,
            "max_iter": self._max_iter,
            "tol": self._tol,
        }

    def _with_active_features(self, active_features: tuple[str, ...]) -> Self:
        clone = super()._with_active_features(active_features)
        spec = self._spec
        for v in self._spec.variables:
            if v not in active_features and v in spec.variables:
                spec = spec.without(v)
        object.__setattr__(clone, "_spec", spec)
        object.__setattr__(clone, "_features", spec.variables)
        return clone

    def _build_design(self, design: GLMDesign, dataset: PolicyDataset, years: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict[str, slice]]:
        x, names, slices = design.build(dataset, years)
        if self.exposure_treatment == "free":
            slices = {**slices, LOG_EXPOSURE_TERM: slice(len(names), len(names) + 1)}
            x = np.column_stack([x, self._log_exposure_covariate(dataset)[:, None]])
            names = (*names, LOG_EXPOSURE_TERM)
        return x, names, slices

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonGLMFrequencyModel")
        years = self._effective_risk_years(prepared_dataset, fitting=True)
        spec = learn_spec_fusions(self._spec, prepared_dataset, make_model=self.with_spec)
        design, x, names, slices = GLMDesign.learn_and_build(spec, prepared_dataset, years, self._min_level_exposure, self._reference_prediction_year)
        if self.exposure_treatment == "free":
            slices = {**slices, LOG_EXPOSURE_TERM: slice(len(names), len(names) + 1)}
            x = np.column_stack([x, self._log_exposure_covariate(prepared_dataset)[:, None]])
            names = (*names, LOG_EXPOSURE_TERM)
        offset = np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64)
        fit = _irls(x, y, offset, ridge=self._ridge, max_iter=self._max_iter, tol=self._tol)
        n, p = x.shape
        mu = fit.mu
        cov = np.linalg.pinv(fit.information)
        edf = float(p) if self._ridge == 0.0 else float(np.trace(cov @ (x.T @ (x * mu[:, None]))))
        phi = float(np.sum((y - mu) ** 2 / mu) / max(n - edf, 1.0))
        loglik = float(np.sum(y * np.log(mu) - mu - scipy.special.gammaln(y + 1.0)))
        exp_off = np.exp(np.clip(offset, -30.0, 30.0))
        mu0 = exp_off * float(y.sum() / exp_off.sum())
        aic = -2.0 * loglik + 2.0 * edf
        stats = {
            "n_obs": int(n), "n_params": int(p), "edf": edf, "deviance": _poisson_deviance(y, mu),
            "null_deviance": _poisson_deviance(y, mu0), "log_likelihood": loglik, "phi_pearson": phi,
            "aic": aic, "aicc": aic + 2.0 * edf * (edf + 1.0) / max(n - edf - 1.0, 1.0),
            "bic": -2.0 * loglik + edf * math.log(n), "balance": float(y.sum() / mu.sum()),
            "iterations": fit.iterations, "converged": fit.converged,
        }
        # Covariance sandwich Huber-White (HC0), robuste à l'hétéroscédasticité des courtes expositions.
        robust = cov @ (x.T @ (x * ((y - mu) ** 2)[:, None])) @ cov
        for arr in (fit.beta, cov, robust):
            arr.flags.writeable = False
        return self._fitted_copy(
            prepared_dataset,
            _spec=spec, _design=design, _beta=fit.beta, _names=names, _slices=MappingProxyType(slices),
            _covariance=cov, _robust_covariance=robust, _stats=MappingProxyType(stats), dispersion=phi,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        assert self._design is not None and self._beta is not None
        x, _, _ = self._build_design(self._design, dataset, self._effective_risk_years(dataset))
        return np.exp(np.clip(x @ self._beta + self._total_log_offset(dataset), -30.0, 30.0))

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise UnfittedModelError(f"{type(self).__name__} must be fitted first")

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie les statistiques globales d'ajustement du modèle."""
        self._require_fitted()
        assert self._stats is not None
        out = dict(self._stats)
        out["mean_deviance"] = out["deviance"] / out["n_obs"]
        out["df_model"] = out["n_params"] - 1
        out["df_resid"] = out["n_obs"] - out["n_params"]
        return out

    def coefficient_table(self) -> pd.DataFrame:
        """Construit la table des coefficients, relativités, erreurs-types et p-valeurs de Wald."""
        self._require_fitted()
        assert self._beta is not None and self._covariance is not None and self._robust_covariance is not None
        assert self._names is not None and self._slices is not None and self._stats is not None
        se_p = np.sqrt(np.clip(np.diag(self._covariance), 0.0, None))
        phi_eff = max(float(self.dispersion), 1.0)
        se_q = se_p * math.sqrt(phi_eff)
        se_r = np.sqrt(np.clip(np.diag(self._robust_covariance), 0.0, None))
        df = max(float(self._stats["n_obs"]) - float(self._stats.get("edf", self._stats["n_params"])), 1.0)
        owner = {0: "(constante)", **{i: term for term, sl in self._slices.items() for i in range(sl.start, sl.stop)}}
        with np.errstate(divide="ignore", invalid="ignore"):
            p_p = 2.0 * scipy.stats.norm.sf(np.abs(self._beta / se_p))
            p_q = 2.0 * scipy.stats.t.sf(np.abs(self._beta / se_q), df=df)
            p_r = 2.0 * scipy.stats.norm.sf(np.abs(self._beta / se_r))
        return pd.DataFrame({
            "column": self._names, "term": [owner[i] for i in range(len(self._names))], "beta": self._beta,
            "relativity": np.exp(self._beta), "ci_low": np.exp(self._beta - _Z95 * se_r), "ci_high": np.exp(self._beta + _Z95 * se_r),
            "se_poisson": se_p, "p_poisson": p_p, "se_quasipoisson": se_q, "p_quasipoisson": p_q, "se_robust": se_r, "p_robust": p_r,
        })

    def term_tests(self) -> pd.DataFrame:
        """Calcule les tests de Wald de nullité de chaque bloc de termes."""
        self._require_fitted()
        assert self._beta is not None and self._covariance is not None and self._robust_covariance is not None
        assert self._slices is not None and self._stats is not None
        phi = max(float(self.dispersion), 1.0)
        df_res = max(float(self._stats["n_obs"]) - float(self._stats.get("edf", self._stats["n_params"])), 1.0)
        rows = []
        for term, sl in self._slices.items():
            b = self._beta[sl]
            k = b.size
            if k == 0:
                continue
            w = float(b @ np.linalg.pinv(self._covariance[sl, sl]) @ b)
            w_r = float(b @ np.linalg.pinv(self._robust_covariance[sl, sl]) @ b)
            rows.append({
                "term": term, "df": k, "wald_chi2": w, "p_poisson": float(scipy.stats.chi2.sf(w, k)),
                "F_quasipoisson": w / (k * phi), "p_quasipoisson": float(scipy.stats.f.sf(w / (k * phi), k, df_res)),
                "wald_robust": w_r, "p_robust": float(scipy.stats.chi2.sf(w_r, k)),
            })
        return pd.DataFrame(rows, columns=["term", "df", "wald_chi2", "p_poisson", "F_quasipoisson", "p_quasipoisson", "wald_robust", "p_robust"])

    def level_relativities(self) -> pd.DataFrame:
        """Calcule les relativités des modalités de tous les termes en facteur, référence comprise."""
        self._require_fitted()
        assert self._design is not None and self._beta is not None and self._robust_covariance is not None and self._slices is not None
        rows = []
        for t in self._spec.terms:
            basis = self._design.bases[t.variable]
            if basis["kind"] != "factor":
                continue
            sl = self._slices[t.variable]
            members: dict[str, list[str]] = {}
            for lev, grp in basis["groups"].items():
                members.setdefault(grp, []).append(lev)
            for grp, expo in sorted(basis["exposure"].items(), key=lambda kv: -kv[1]):
                if grp in basis["levels"]:
                    i = sl.start + basis["levels"].index(grp)
                    b, se, target = float(self._beta[i]), math.sqrt(max(float(self._robust_covariance[i, i]), 0.0)), grp
                else:
                    b, se, target = 0.0, 0.0, basis["reference"]
                rows.append({
                    "variable": t.variable, "form": t.form, "group": grp, "coded_as": target,
                    "levels": ", ".join(sorted(members.get(grp, [grp]))), "exposure": expo,
                    "relativity": math.exp(b), "ci_low": math.exp(b - _Z95 * se), "ci_high": math.exp(b + _Z95 * se),
                })
        return pd.DataFrame(rows, columns=["variable", "form", "group", "coded_as", "levels", "exposure", "relativity", "ci_low", "ci_high"])

    def continuous_effect(self, variable: str, grid: Optional[Sequence[float]] = None, *, reference: Optional[float] = None) -> pd.DataFrame:
        """Calcule la courbe de relativité d'un effet principal continu par rapport à une référence."""
        self._require_fitted()
        assert self._design is not None and self._beta is not None and self._robust_covariance is not None and self._slices is not None
        basis = self._design.bases[variable]
        if basis["kind"] != "continuous":
            raise KeyError(f"{variable!r} is not a continuous term")
        xs = np.linspace(basis["x_min"], basis["x_max"], 101) if grid is None else np.asarray(grid, dtype=np.float64)
        ref = basis["center"] if reference is None else float(reference)
        sl = self._slices[variable]
        rows = _continuous_columns(basis, xs) - _continuous_columns(basis, np.array([ref]))
        eff = rows @ self._beta[sl]
        se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", rows, self._robust_covariance[sl, sl], rows), 0.0, None))
        return pd.DataFrame({"x": xs, "relativity": np.exp(eff), "ci_low": np.exp(eff - _Z95 * se), "ci_high": np.exp(eff + _Z95 * se)})

    def design_matrix(self, dataset: PolicyDataset) -> tuple[np.ndarray, tuple[str, ...], Mapping[str, slice]]:
        """Construit la matrice de design de `dataset` selon le codage appris."""
        self._require_fitted()
        assert self._design is not None
        return self._build_design(self._design, dataset, self._effective_risk_years(dataset))

    def to_json(self, path: str | Path, **extra: Any) -> None:
        """Écrit la spécification et les réglages du modèle au format JSON."""
        payload = {
            "name": self._name, "spec": self._spec.to_dict(),
            "reference_prediction_year": self._reference_prediction_year,
            "min_level_exposure": self._min_level_exposure, "ridge": self._ridge,
            "exposure_treatment": self.exposure_treatment, **extra,
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _rep_ok(self) -> bool:
        if not (
            isinstance(getattr(self, "_spec", None), GLMSpec)
            and isinstance(getattr(self, "_name", None), str)
            and isinstance(getattr(self, "_min_level_exposure", None), (int, float)) and self._min_level_exposure >= 0.0
            and isinstance(getattr(self, "_ridge", None), (int, float)) and self._ridge >= 0.0
            and isinstance(getattr(self, "_max_iter", None), int) and self._max_iter >= 1
            and isinstance(getattr(self, "_tol", None), (int, float)) and self._tol > 0.0
        ):
            return False
        learned = (self._design, self._beta, self._covariance, self._robust_covariance, self._stats, self.dispersion)
        if self.__dict__.get("_is_fitted", False):
            return all(v is not None for v in learned) and super()._rep_ok()
        return all(v is None for v in learned) and super()._rep_ok()


# Fusion de modalités apprise sur la réponse
def _strip_fuse_levels(spec: GLMSpec, *, reset_groups: bool = False) -> GLMSpec:
    """Retire `fuse_level` et `fuse_steps` de tous les termes pour éviter les réapprentissages imbriqués."""
    if not any(t.fuse_level is not None or t.fuse_steps is not None for t in spec.terms):
        return spec
    terms = tuple(
        GLMTerm(t.variable, t.form, () if (reset_groups and (t.fuse_level is not None or t.fuse_steps is not None)) else t.groups)
        for t in spec.terms
    )
    return GLMSpec(terms, spec.interactions, spec.interaction_reps)


def _group_token_key(token: str) -> tuple[int, float, str]:
    """Clé de tri plaçant les valeurs numériques par ordre croissant avant les libellés textuels."""
    try:
        return (0, float(token), token)
    except ValueError:
        return (1, 0.0, token)


def closest_pair_stat(model: PoissonGLMFrequencyModel, term: GLMTerm) -> Optional[tuple[tuple[str, str], float]]:
    """Renvoie le couple de groupes le plus proche et sa statistique de Wald robuste (HC0)."""
    assert model._design is not None and model._beta is not None and model._covariance is not None and model._slices is not None
    basis = model._design.bases[term.variable]
    groups = [basis["reference"], *basis["levels"]]
    if len(groups) < 3:
        return None
    sl = model._slices[term.variable]
    idx = {g: (None if g == basis["reference"] else sl.start + basis["levels"].index(g)) for g in groups}
    cov_mat = model._robust_covariance if model._robust_covariance is not None else model._covariance * max(float(model.dispersion or 1.0), 1.0)
    if _kind(term.variable) == "continuous":
        ordered = sorted(groups, key=lambda g: _group_token_key(g.split("+")[0])[1] if _group_token_key(g.split("+")[0])[0] == 0 else math.inf)
        pairs = list(zip(ordered[:-1], ordered[1:]))
    else:
        pairs = list(combinations(groups, 2))
    best, best_stat = None, math.inf
    for a, b in pairs:
        ia, ib = idx[a], idx[b]
        ba, bb = (0.0 if ia is None else float(model._beta[ia])), (0.0 if ib is None else float(model._beta[ib]))
        var = (0.0 if ia is None else cov_mat[ia, ia]) + (0.0 if ib is None else cov_mat[ib, ib])
        if ia is not None and ib is not None:
            var -= 2.0 * cov_mat[ia, ib]
        stat = (ba - bb) ** 2 / max(float(var), 1e-12)
        if stat < best_stat:
            best, best_stat = (a, b), stat
    return None if best is None else (best, float(best_stat))


def merge_groups(term: GLMTerm, model: PoissonGLMFrequencyModel, data: PolicyDataset, a: str, b: str) -> GLMTerm:
    """Fusionne deux groupes d'un terme en facteur sur les modalités observées dans `data`."""
    assert model._design is not None
    basis = model._design.bases[term.variable]
    labels = set(_factor_codes(term, data, np.asarray(data.column_array(_YEAR), dtype=np.int64))[0])
    gmap = {lab: basis["groups"].get(lab, lab) for lab in labels}
    new = "+".join(sorted({*a.split("+"), *b.split("+")}, key=_group_token_key))
    gmap = {lab: (new if grp in (a, b) else grp) for lab, grp in gmap.items()}
    return GLMTerm(term.variable, term.form, tuple((lab, grp) for lab, grp in gmap.items() if grp != lab))


def _closest_pair_from_cov(
    variable: str,
    reference: str,
    levels: Sequence[str],
    beta: np.ndarray,
    cov_mat: np.ndarray,
    sl_start: int,
) -> Optional[tuple[tuple[str, str], float]]:
    """Calcule la paire de groupes la plus proche au sens de Wald robuste."""
    groups = [reference, *levels]
    if len(groups) < 3:
        return None
    idx = {g: (None if g == reference else sl_start + i) for i, g in enumerate(levels)}
    idx[reference] = None
    if _kind(variable) == "continuous":
        ordered = sorted(groups, key=lambda g: _group_token_key(g.split("+")[0])[1] if _group_token_key(g.split("+")[0])[0] == 0 else math.inf)
        pairs = list(zip(ordered[:-1], ordered[1:]))
    else:
        pairs = list(combinations(groups, 2))
    best, best_stat = None, math.inf
    for a, b in pairs:
        ia, ib = idx[a], idx[b]
        ba, bb = (0.0 if ia is None else float(beta[ia])), (0.0 if ib is None else float(beta[ib]))
        var = (0.0 if ia is None else cov_mat[ia, ia]) + (0.0 if ib is None else cov_mat[ib, ib])
        if ia is not None and ib is not None:
            var -= 2.0 * cov_mat[ia, ib]
        stat = (ba - bb) ** 2 / max(float(var), 1e-12)
        if stat < best_stat:
            best, best_stat = (a, b), stat
    return None if best is None else (best, float(best_stat))


def learn_fusion(
    spec: GLMSpec,
    term: GLMTerm,
    data: PolicyDataset,
    *,
    level: Optional[float] = None,
    max_steps: Optional[int] = None,
    make_model: Callable[[GLMSpec], PoissonGLMFrequencyModel],
    start_term: Optional[GLMTerm] = None,
) -> GLMTerm:
    """Apprend le regroupement d'un terme en facteur sur `data` par tests de Wald robustes."""
    threshold = None if level is None else float(scipy.stats.chi2.ppf(1.0 - level, 1))
    steps_limit = _MAX_ROUNDS if max_steps is None else min(int(max_steps), _MAX_ROUNDS)
    base = _strip_fuse_levels(spec)
    current = GLMTerm(term.variable, term.form) if start_term is None else GLMTerm(term.variable, term.form, start_term.groups)
    if steps_limit <= 0:
        return current

    # Repli sur la boucle complète si le terme participe à une interaction dans `base`.
    if any(term.variable in pair for pair in base.interactions):
        for _ in range(steps_limit):
            try:
                model = make_model(base.with_term(current)).fit(data)
            except (_FormUnavailable, ValueError, np.linalg.LinAlgError):
                break
            found = closest_pair_stat(model, current)
            if found is None or (threshold is not None and found[1] >= threshold):
                break
            current = merge_groups(current, model, data, *found[0])
        return current

    probe = make_model(base.with_term(current))
    try:
        y = np.asarray(probe._claim_counts(data), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            return current
        years = probe._effective_risk_years(data, fitting=True)
        offset = np.asarray(probe._total_log_offset(data), dtype=np.float64)
        exposure = np.asarray(data.column_array("admi_risk_exposure"), dtype=np.float64)
        fixed_spec = base.without(term.variable)
        _, x_fixed, fixed_names, _ = GLMDesign.learn_and_build(
            fixed_spec, data, years, probe._min_level_exposure, probe._reference_prediction_year,
        )
        if probe.exposure_treatment == "free":
            x_fixed = np.column_stack([x_fixed, probe._log_exposure_covariate(data)[:, None]])
            fixed_names = (*fixed_names, LOG_EXPOSURE_TERM)
    except (_FormUnavailable, ValueError, np.linalg.LinAlgError):
        return current

    u_labels, inv = _factor_codes(term, data, years)
    if not u_labels:
        return current
    u_expo = np.bincount(inv, weights=exposure, minlength=len(u_labels))
    init_gmap = current.group_map()
    gmap = {lab: init_gmap.get(lab, lab) for lab in u_labels}
    n_obs = inv.size
    n_fixed = x_fixed.shape[1]
    prev_beta: Optional[dict[str, float]] = None

    for _ in range(steps_limit):
        u_groups = [gmap[lab] for lab in u_labels]
        names_sorted = sorted(set(u_groups))
        grp_pos = {g: i for i, g in enumerate(names_sorted)}
        u_to_grp = np.array([grp_pos[g] for g in u_groups], dtype=np.int64)
        expo = np.bincount(u_to_grp, weights=u_expo, minlength=len(names_sorted))
        if _kind(term.variable) == "year":
            ref_str = str(probe._reference_prediction_year)
            reference = ref_str if ref_str in names_sorted else max(names_sorted, key=int)
            kept = [n for n in names_sorted if n != reference]
        else:
            reference = names_sorted[int(np.argmax(expo))]
            kept = [n for n, e in zip(names_sorted, expo) if n != reference and e >= probe._min_level_exposure]
        if not kept or len(kept) < 2:
            break

        pos_map = {lev: i + 1 for i, lev in enumerate(kept)}
        u_codes = np.array([pos_map.get(gmap[lab], 0) for lab in u_labels], dtype=np.int64)
        codes = u_codes[inv]
        x_term = np.zeros((n_obs, len(kept)), dtype=np.float64)
        hit = codes > 0
        x_term[np.flatnonzero(hit), codes[hit] - 1] = 1.0
        x_cur = np.column_stack([x_fixed, x_term])
        cur_names = (*fixed_names, *(f"{term.variable}[{lev}]" for lev in kept))
        beta0 = None if prev_beta is None else np.array([prev_beta.get(nm, 0.0) for nm in cur_names], dtype=np.float64)
        try:
            fit = _irls(x_cur, y, offset, ridge=probe._ridge, beta0=beta0, max_iter=probe._max_iter, tol=probe._tol, compute_info=True)
            cov = np.linalg.pinv(fit.information)
        except (ValueError, np.linalg.LinAlgError):
            break
        prev_beta = dict(zip(cur_names, fit.beta.tolist()))
        xw_r = x_cur * ((y - fit.mu) ** 2)[:, None]
        robust = cov @ (x_cur.T @ xw_r) @ cov
        found = _closest_pair_from_cov(term.variable, reference, kept, fit.beta, robust, n_fixed)
        if found is None or (threshold is not None and found[1] >= threshold):
            break
        a, b = found[0]
        new = "+".join(sorted({*a.split("+"), *b.split("+")}, key=_group_token_key))
        gmap = {lab: (new if grp in (a, b) else grp) for lab, grp in gmap.items()}
        current = GLMTerm(term.variable, term.form, tuple((lab, grp) for lab, grp in gmap.items() if grp != lab))
    return current


def learn_spec_fusions(spec: GLMSpec, data: PolicyDataset, *, make_model: Callable[[GLMSpec], PoissonGLMFrequencyModel]) -> GLMSpec:
    """Apprend sur `data` le regroupement de chaque terme muni de `fuse_level` ou `fuse_steps`."""
    fuse_terms = [t for t in spec.terms if t.fuse_level is not None or t.fuse_steps is not None]
    if not fuse_terms:
        return spec
    working = _strip_fuse_levels(spec, reset_groups=True)
    for t in fuse_terms:
        learned = learn_fusion(working, t, data, level=t.fuse_level, max_steps=t.fuse_steps, make_model=make_model)
        working = working.with_term(learned)
        spec = spec.with_term(GLMTerm(t.variable, t.form, learned.groups, t.fuse_level, t.fuse_steps))
    return spec


def load_glm(path: str | Path) -> PoissonGLMFrequencyModel:
    """Recrée un modèle GLM non ajusté à partir d'un fichier JSON écrit par `to_json`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return PoissonGLMFrequencyModel(
        GLMSpec.from_dict(data["spec"]),
        name=str(data.get("name", "GLM")),
        reference_prediction_year=int(data.get("reference_prediction_year", 2024)),
        min_level_exposure=float(data.get("min_level_exposure", 100.0)),
        ridge=float(data.get("ridge", 0.0)),
        exposure_treatment=str(data.get("exposure_treatment", "offset")),  # type: ignore[arg-type]
    )


def annual_stability(model: PoissonGLMFrequencyModel, dataset: PolicyDataset) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare le modèle commun à des modèles réestimés exercice par exercice sur le même codage."""
    if not model.is_fitted:
        raise UnfittedModelError("annual_stability needs a fitted model")
    x, names, slices = model.design_matrix(dataset)
    y = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    offset = np.asarray(model._total_log_offset(dataset), dtype=np.float64)
    years = np.asarray(dataset.column_array(_YEAR), dtype=np.int64)
    year_cols = {
        idx
        for term, sl in slices.items()
        if term == _YEAR or term.startswith(f"{_YEAR} x ") or term.endswith(f" x {_YEAR}")
        for idx in range(sl.start, sl.stop)
    }
    keep = [j for j in range(x.shape[1]) if j not in year_cols]
    stats = model.diagnostics_summary()
    assert model._beta is not None
    mu_pooled = np.maximum(np.exp(np.clip(x @ model._beta + offset, -30.0, 30.0)), 1e-12)
    pooled_dev = _poisson_deviance(y, mu_pooled)
    rows, dev_sep, p_sep = [], 0.0, 0
    for yr in np.unique(years):
        m = years == yr
        xs = x[m][:, keep]
        used = [j for j in range(xs.shape[1]) if np.any(xs[:, j] != 0.0) and (j == 0 or np.ptp(xs[:, j]) > 0.0)]
        fit = _irls(xs[:, used], y[m], offset[m], ridge=float(model.hyperparameters["ridge"]), compute_info=False)
        dev_sep += _poisson_deviance(y[m], fit.mu)
        p_sep += len(used)
        rows.extend({"year": int(yr), "column": names[keep[j]], "beta": float(b), "relativity": float(np.exp(b))} for j, b in zip(used, fit.beta))
    df = p_sep - int(stats["n_params"])
    phi_eff = max(float(np.sum((y - mu_pooled) ** 2 / mu_pooled) / max(y.size - float(stats.get("edf", stats["n_params"])), 1.0)), 1.0)
    dev_diff = max(pooled_dev - dev_sep, 0.0)
    df_num, df_den = max(df, 1), max(int(y.size) - p_sep, 1)
    f_stat = (dev_diff / df_num) / phi_eff
    return pd.DataFrame(rows), {
        "pooled_deviance": float(pooled_dev), "separate_deviance": dev_sep, "df": float(df),
        "scaled_statistic": dev_diff / phi_eff, "f_statistic": float(f_stat),
        "p_value": float(scipy.stats.f.sf(f_stat, df_num, df_den)) if df > 0 else 1.0,
    }


# Sélection par phases
@dataclass(frozen=True)
class SelectionConfig:
    """Réglages de la sélection par phases d'un GLM de fréquence."""

    n_std_errors: float = 1.0
    min_level_exposure: float = 100.0
    max_interaction_df: int = 20
    ridge: float = 0.0
    reference_prediction_year: int = 2024
    include_redundant_ycf: bool = False
    allow_year_interactions: bool = False
    transform_interactions: bool = True
    reentry: bool = True
    prefuse_level: float = 0.05

    def model(self, spec: GLMSpec, name: str = "GLM") -> PoissonGLMFrequencyModel:
        """Instancie un GLM non ajusté configuré avec ces réglages."""
        return PoissonGLMFrequencyModel(
            spec, name=name, reference_prediction_year=self.reference_prediction_year,
            min_level_exposure=self.min_level_exposure, ridge=self.ridge,
        )


@dataclass(frozen=True)
class _Eval:
    """Évaluation hors pli d'une spécification en validation croisée."""

    spec: GLMSpec
    fold_deviance: np.ndarray
    n_params: int
    betas: tuple[Mapping[str, float], ...]

    @property
    def total(self) -> float:
        return float(self.fold_deviance.sum())


@dataclass(frozen=True)
class SelectionResult:
    """Résultat complet de la sélection par phases."""

    spec: GLMSpec
    trace: pd.DataFrame
    path: pd.DataFrame


@dataclass
class _Fold:
    """Données d'un pli de validation croisée et cache de ses blocs de colonnes."""

    train: PolicyDataset
    valid: PolicyDataset
    y_train: np.ndarray
    y_valid: np.ndarray
    off_train: np.ndarray
    off_valid: np.ndarray
    years_train: np.ndarray
    years_valid: np.ndarray
    exposure_train: np.ndarray
    blocks: dict[GLMTerm, Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...], Mapping[str, Any]]]] = field(default_factory=dict)
    fusions: dict[tuple[GLMTerm, GLMSpec], GLMTerm] = field(default_factory=dict)
    inter_reps: dict[tuple[GLMTerm, str], tuple[tuple[np.ndarray, tuple[str, ...]], tuple[np.ndarray, tuple[str, ...]]]] = field(default_factory=dict)


class PhasedGLMSelection:
    """Sélection pas à pas par phases d'un GLM de fréquence selon la règle d'un écart-type hors pli."""

    def __init__(
        self,
        folds: Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]],
        reference: PolicyDataset,
        *,
        config: SelectionConfig = SelectionConfig(),
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        if len(folds) < 2:
            raise ValueError("the selection needs at least two folds")
        self.config = config
        self.reference = reference
        self._log = log or (lambda _msg: None)
        self._folds = [self._make_fold(tr, va) for tr, va, _ in folds]
        self._cache_lock = threading.Lock()
        self._trace: list[dict[str, Any]] = []
        self._path: list[dict[str, Any]] = []
        self._step = 0

    @staticmethod
    def _make_fold(train: PolicyDataset, valid: PolicyDataset) -> _Fold:
        """Prépare les vecteurs de réponse, d'exposition et d'exercice d'un pli."""
        exp_tr = np.asarray(train.column_array("admi_risk_exposure"), dtype=np.float64)
        exp_va = np.asarray(valid.column_array("admi_risk_exposure"), dtype=np.float64)
        return _Fold(
            train, valid,
            np.asarray(train.column_array("claim_number"), dtype=np.float64),
            np.asarray(valid.column_array("claim_number"), dtype=np.float64),
            np.log(exp_tr), np.log(exp_va),
            np.asarray(train.column_array(_YEAR), dtype=np.int64),
            np.asarray(valid.column_array(_YEAR), dtype=np.int64),
            exp_tr,
        )

    def _block(self, fold: _Fold, term: GLMTerm) -> Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...], Mapping[str, Any]]]:
        """Calcule et met en cache les blocs d'apprentissage et de validation d'un terme."""
        with self._cache_lock:
            if term in fold.blocks:
                return fold.blocks[term]
        try:
            fcache: dict[str, tuple[list[str], np.ndarray]] = {}
            basis = _learn_term(
                term, fold.train, fold.years_train, fold.exposure_train,
                self.config.min_level_exposure, self.config.reference_prediction_year, factor_cache=fcache,
            )
        except _FormUnavailable:
            result: Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...], Mapping[str, Any]]] = None
        else:
            tr, names = _term_block(term, basis, fold.train, fold.years_train, factor_cache=fcache)
            va, _ = _term_block(term, basis, fold.valid, fold.years_valid)
            result = (tr, va, names, basis)
        with self._cache_lock:
            return fold.blocks.setdefault(term, result)

    def _fold_spec(self, fold: _Fold, spec: GLMSpec) -> GLMSpec:
        """Remplace chaque terme à fusion apprise par le regroupement estimé sur `fold.train`."""
        fuse_terms = [t for t in spec.terms if t.fuse_level is not None or t.fuse_steps is not None]
        if not fuse_terms:
            return spec
        working = _strip_fuse_levels(spec, reset_groups=True)
        for t in fuse_terms:
            cache_key = (t, working)
            with self._cache_lock:
                cached = fold.fusions.get(cache_key)
                prev_learned = None
                if cached is None and t.fuse_steps is not None and t.fuse_steps > 1:
                    prev_key = (GLMTerm(t.variable, t.form, fuse_steps=t.fuse_steps - 1), working)
                    prev_learned = fold.fusions.get(prev_key)
            if cached is None:
                if prev_learned is not None:
                    learned = learn_fusion(
                        working, t, fold.train, level=t.fuse_level, max_steps=1,
                        make_model=self.config.model, start_term=prev_learned,
                    )
                else:
                    learned = learn_fusion(working, t, fold.train, level=t.fuse_level, max_steps=t.fuse_steps, make_model=self.config.model)
                with self._cache_lock:
                    cached = fold.fusions.setdefault(cache_key, learned)
            working = working.with_term(cached)
        return working

    def _matrices(self, fold: _Fold, spec: GLMSpec) -> Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...]]]:
        """Assemble les matrices de design d'apprentissage et de validation d'un pli."""
        spec = self._fold_spec(fold, spec)
        tr_blocks, va_blocks, names, bases = [np.ones((fold.y_train.size, 1))], [np.ones((fold.y_valid.size, 1))], ["(constante)"], {}
        for t in spec.terms:
            blk = self._block(fold, t)
            if blk is None:
                return None
            tr_blocks.append(blk[0])
            va_blocks.append(blk[1])
            names.extend(blk[2])
            bases[t.variable] = blk[3]
        for a, b in spec.interactions:
            rep = []
            for t, r in zip((spec.term(a), spec.term(b)), spec.reps(a, b)):
                if bases[t.variable]["kind"] == "factor":
                    blk = self._block(fold, t)
                    assert blk is not None
                    rep.append(((blk[0], blk[2]), (blk[1], blk[2])))
                else:
                    key = (t, r)
                    with self._cache_lock:
                        cached_rep = fold.inter_reps.get(key)
                    if cached_rep is None:
                        computed_rep = (
                            _interaction_rep(t, bases[t.variable], fold.train, r),
                            _interaction_rep(t, bases[t.variable], fold.valid, r),
                        )
                        with self._cache_lock:
                            cached_rep = fold.inter_reps.setdefault(key, computed_rep)
                    rep.append(cached_rep)
            m_tr, nm = _interaction_block(rep[0][0], rep[1][0])
            m_va, _ = _interaction_block(rep[0][1], rep[1][1])
            tr_blocks.append(m_tr)
            va_blocks.append(m_va)
            names.extend(nm)
        return np.column_stack(tr_blocks), np.column_stack(va_blocks), tuple(names)

    def evaluate(self, spec: GLMSpec, warm: Optional[_Eval] = None) -> Optional[_Eval]:
        """Évalue une spécification par déviance de Poisson hors pli sur tous les plis."""
        devs, betas, n_params = [], [], 0
        for k, fold in enumerate(self._folds):
            mats = self._matrices(fold, spec)
            if mats is None:
                return None
            x_tr, x_va, names = mats
            beta0 = None if warm is None else np.array([warm.betas[k].get(nm, 0.0) for nm in names])
            fit = _irls(x_tr, fold.y_train, fold.off_train, ridge=self.config.ridge, beta0=beta0, compute_info=False)
            mu = np.exp(np.clip(x_va @ fit.beta + fold.off_valid, -30.0, 30.0))
            devs.append(_poisson_deviance(fold.y_valid, mu))
            betas.append(MappingProxyType(dict(zip(names, fit.beta.tolist()))))
            n_params = max(n_params, len(names))
        return _Eval(spec, np.array(devs), n_params, tuple(betas))

    def _choose(self, step: str, phase: str, current: _Eval, candidates: Sequence[tuple[str, _Eval]], *, adds: bool = False) -> Optional[_Eval]:
        """Sélectionne le modèle le plus parcimonieux à moins d'une erreur-type appariée du meilleur."""
        pool = [("(modèle courant)", current), *candidates]
        best = min(pool, key=lambda c: c[1].total)[1]
        n_valid = np.asarray([f.y_valid.size for f in self._folds])
        rows = []
        for label, ev in pool:
            vs_best = paired_fold_comparison(ev.fold_deviance, best.fold_deviance, min_tolerance=0.0, n_std_errors=self.config.n_std_errors)
            vs_cur = paired_fold_comparison(ev.fold_deviance, current.fold_deviance, min_tolerance=0.0, n_std_errors=self.config.n_std_errors)
            rows.append({
                "step": self._step, "phase": phase, "action": step, "candidate": label, "k": ev.n_params,
                "cv_mean_deviance": float(np.mean(ev.fold_deviance / n_valid)), "cv_total_deviance": ev.total,
                "delta_vs_current": vs_cur.delta, "se_vs_current": vs_cur.std_error, "folds_won_vs_current": vs_cur.folds_won,
                "delta_vs_best": vs_best.delta, "tolerance_vs_best": vs_best.tolerance,
                "within_tolerance": vs_best.delta <= vs_best.tolerance,
                "improves_current": vs_cur.delta < -vs_cur.tolerance, "chosen": False, "_ev": ev,
            })
        eligible = [r for r in rows if r["within_tolerance"] and (not adds or r["_ev"] is current or r["improves_current"])]
        chosen = min(eligible, key=lambda r: (r["k"], r["cv_total_deviance"]))
        chosen["chosen"] = True
        ev = chosen["_ev"]
        self._trace.extend({k: v for k, v in r.items() if k != "_ev"} for r in rows)
        self._step += 1
        if ev is current:
            return None
        self._path.append({
            "step": self._step, "phase": phase, "action": step, "change": chosen["candidate"], "k": ev.n_params,
            "cv_mean_deviance": chosen["cv_mean_deviance"], "delta_vs_previous": chosen["delta_vs_current"],
            "se_vs_previous": chosen["se_vs_current"], "spec": ev.spec.describe(),
        })
        self._log(f"  [{phase}] {step} : {chosen['candidate']} (k={ev.n_params}, écart {chosen['delta_vs_current']:+.1f}, ET {chosen['se_vs_current']:.1f})")
        return ev

    def _forms_to_try(self, variable: str) -> tuple[str, ...]:
        """Détermine les formes candidates d'une variable à l'entrée."""
        if _kind(variable) == "continuous":
            distinct = np.unique(np.asarray(self.reference.column_array(variable), dtype=np.float64))
            if np.isfinite(distinct).sum() > _MAX_NUMERIC_FACTOR_LEVELS:
                return CONTINUOUS_FORMS
        return _allowed_forms(variable)

    def _has_mergeable_levels(self, term: GLMTerm) -> bool:
        """Indique si le facteur compte au moins trois modalités suffisamment exposées."""
        years = np.asarray(self.reference.column_array(_YEAR), dtype=np.int64)
        exposure = np.asarray(self.reference.column_array("admi_risk_exposure"), dtype=np.float64)
        u_labels, inv = _factor_codes(term, self.reference, years)
        names_sorted = sorted(set(u_labels))
        pos = {g: i for i, g in enumerate(names_sorted)}
        u_to_grp = np.array([pos[g] for g in u_labels], dtype=np.int64)
        return int(np.sum(np.bincount(u_to_grp[inv], weights=exposure, minlength=len(names_sorted)) >= self.config.min_level_exposure)) >= 3

    def _entry_candidates(self, spec: GLMSpec, variables: Sequence[str], prefuse: bool) -> list[tuple[str, GLMSpec]]:
        """Construit les spécifications candidates à l'ajout d'une variable."""
        present, out = set(spec.variables), []
        for v in variables:
            if v in present:
                if prefuse and _kind(v) == "geo" and spec.term(v).form == "region" and self._has_mergeable_levels(GLMTerm(v, "province")):
                    out.append((f"{v} : region -> province pré-fusionné", spec.with_term(GLMTerm(v, "province", fuse_level=self.config.prefuse_level))))
                continue
            parent, base, prefix = _PARENT.get(v), spec, ""
            if parent is not None and parent not in present:
                if parent not in variables or _allowed_forms(parent) != ("factor",) or _PARENT.get(parent) is not None:
                    continue
                base, prefix = spec.with_term(GLMTerm(parent, "factor")), f"+ {parent}:factor "
            for form in self._forms_to_try(v):
                term = GLMTerm(v, form)
                out.append((f"{prefix}+ {v}:{form}", base.with_term(term)))
                if prefuse and not prefix and _is_factor(term) and v != _YEAR and self._has_mergeable_levels(term):
                    out.append((f"+ {v}:{form} pré-fusionné", base.with_term(GLMTerm(v, form, fuse_level=self.config.prefuse_level))))
        return out

    def _eval_candidates(self, specs: list[tuple[str, GLMSpec]], warm: Optional[_Eval]) -> list[tuple[str, _Eval]]:
        """Évalue une liste de spécifications candidates en parallèle en préservant leur ordre."""
        if not specs:
            return []
        if len(specs) == 1:
            ev = self.evaluate(specs[0][1], warm=warm)
            return [] if ev is None else [(specs[0][0], ev)]

        def _worker(sp: GLMSpec) -> Optional[_Eval]:
            with _threadpool_limits(limits=1):
                return self.evaluate(sp, warm=warm)

        with ThreadPoolExecutor(max_workers=min(4, len(specs))) as pool:
            evals = list(pool.map(_worker, [sp for _, sp in specs]))
        return [(lbl, ev) for (lbl, _), ev in zip(specs, evals) if ev is not None]

    def _forward(self, current: _Eval, phase_name: str, variables: Sequence[str], *, prefuse: bool = False) -> _Eval:
        """Ajoute pas à pas les variables retenues pour une phase."""
        for _ in range(_MAX_ROUNDS):
            cands = self._eval_candidates(self._entry_candidates(current.spec, variables, prefuse), warm=current)
            if not cands or (chosen := self._choose("ajout", phase_name, current, cands, adds=True)) is None:
                return current
            current = chosen
        return current

    def _backward(self, current: _Eval) -> _Eval:
        """Retire pas à pas les variables dont la suppression reste dans la tolérance."""
        for _ in range(_MAX_ROUNDS):
            specs = [(f"- {v}", current.spec.without(v)) for v in current.spec.variables if v != _YEAR]
            cands = self._eval_candidates(specs, warm=current)
            if not cands or (chosen := self._choose("retrait", "vérification", current, cands)) is None:
                return current
            current = chosen
        return current

    def _fuse(self, current: _Eval) -> _Eval:
        """Fusionne pas à pas les modalités proches des termes en facteur, avec apprentissage strict dans chaque pli."""
        for _ in range(_MAX_ROUNDS):
            specs = []
            for t in current.spec.terms:
                if not _is_factor(t) or t.variable == _YEAR or t.fuse_level is not None or not self._has_mergeable_levels(t):
                    continue
                next_steps = (t.fuse_steps or 0) + 1
                specs.append((f"{t.variable} : fusion étape {next_steps}", current.spec.with_term(GLMTerm(t.variable, t.form, fuse_steps=next_steps))))
            cands = [(lbl, ev) for lbl, ev in self._eval_candidates(specs, warm=current) if ev.n_params < current.n_params]
            if not cands or (chosen := self._choose("fusion", "vérification", current, cands)) is None:
                return current
            current = chosen
        return current

    def _reforms(self, current: _Eval) -> _Eval:
        """Réexamine les formes fonctionnelles des variables continues retenues."""
        for _ in range(_MAX_ROUNDS):
            specs = [
                (f"{t.variable} : {t.form} -> {form}", current.spec.with_term(GLMTerm(t.variable, form)))
                for t in current.spec.terms if _kind(t.variable) == "continuous" and t.form != "factor"
                for form in CONTINUOUS_FORMS if form != t.form
            ]
            cands = self._eval_candidates(specs, warm=current)
            if not cands or (chosen := self._choose("forme", "vérification", current, cands)) is None:
                return current
            current = chosen
        return current

    def _rep_width(self, spec: GLMSpec, variable: str) -> Optional[int]:
        """Calcule le nombre de colonnes d'un terme dans une interaction sur le premier pli."""
        fold = self._folds[0]
        blk = self._block(fold, self._fold_spec(fold, spec).term(variable))
        return None if blk is None else (len(blk[3]["levels"]) if blk[3]["kind"] == "factor" else 1)

    def _interaction_reps(self, spec: GLMSpec, a: str, b: str) -> list[tuple[str, str]]:
        """Construit les couples de représentations candidats pour l'interaction `a x b`."""
        opts = [
            ["slope"]
            + (["log"] if self.config.transform_interactions and spec.term(v).form == "log" else [])
            + (["hinge"] if self.config.transform_interactions and spec.term(v).form in CONTINUOUS_FORMS and v in _HINGES else [])
            for v in (a, b)
        ]
        return [(ra, rb) for ra in opts[0] for rb in opts[1]]

    def _interactions(self, current: _Eval) -> _Eval:
        """Ajoute pas à pas les interactions d'ordre deux retenues."""
        for _ in range(_MAX_ROUNDS):
            specs, present = [], set(current.spec.interactions)
            for a, b in combinations(current.spec.variables, 2):
                if (a, b) in present or (b, a) in present or (not self.config.allow_year_interactions and _YEAR in (a, b)):
                    continue
                wa, wb = self._rep_width(current.spec, a), self._rep_width(current.spec, b)
                if wa is None or wb is None or wa * wb > self.config.max_interaction_df:
                    continue
                for ra, rb in self._interaction_reps(current.spec, a, b):
                    specs.append((f"+ {a if ra == 'slope' else f'{ra}({a})'} x {b if rb == 'slope' else f'{rb}({b})'}", current.spec.with_interaction(a, b, (ra, rb))))
            cands = self._eval_candidates(specs, warm=current)
            if not cands or (chosen := self._choose("interaction", "interactions", current, cands, adds=True)) is None:
                return current
            current = chosen
        return current

    def run(self) -> SelectionResult:
        """Exécute la sélection complète par phases et renvoie le résultat."""
        base = GLMSpec((GLMTerm(_YEAR, "factor"),))
        current = self.evaluate(base)
        assert current is not None
        n_valid = np.asarray([f.y_valid.size for f in self._folds])
        self._path.append({
            "step": 0, "phase": "base", "action": "base", "change": f"{_YEAR}:factor", "k": current.n_params,
            "cv_mean_deviance": float(np.mean(current.fold_deviance / n_valid)),
            "delta_vs_previous": float("nan"), "se_vs_previous": float("nan"), "spec": base.describe(),
        })
        labels = {
            ModelingPhase.PHASE_1_DRIVER_VEHICLE: "phase I",
            ModelingPhase.PHASE_2_CONTRACT_HISTORY: "phase II",
            ModelingPhase.PHASE_3_GEOGRAPHIC: "phase III",
        }
        all_variables: list[str] = []
        for phase, variables in phase_variables().items():
            if not self.config.include_redundant_ycf:
                variables = tuple(v for v in variables if v != "veh_years_claim_free")
            all_variables.extend(variables)
            self._log(f"{labels[phase]} : {', '.join(variables)}")
            current = self._forward(current, labels[phase], variables)
        for msg, step_fn in (
            ("vérification : retraits", self._backward),
            ("vérification : formes fonctionnelles", self._reforms),
            ("vérification : fusions de modalités", self._fuse),
        ):
            self._log(msg)
            current = step_fn(current)
        if self.config.reentry:
            self._log("réentrée des variables écartées (phases I à III)")
            before = current
            current = self._forward(current, "réentrée", all_variables, prefuse=True)
            if current is not before:
                self._log("réentrée : fusions de modalités")
                current = self._fuse(current)
        self._log("interactions d'ordre deux")
        current = self._interactions(current)
        return SelectionResult(current.spec, pd.DataFrame(self._trace), pd.DataFrame(self._path))