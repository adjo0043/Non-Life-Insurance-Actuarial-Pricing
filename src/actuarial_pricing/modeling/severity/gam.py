"""Modèle additif généralisé (GAM) Gamma à régression polynomiale locale pour la sévérité."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Optional, Self

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, NUMERIC_FEATURES, SeverityModel

from ._design import (
    SeverityDesign,
    profile_gamma_dispersion,
    severity_log_likelihood,
    weighted_gamma_deviance,
)

if TYPE_CHECKING:
    from .glm import GammaGLMSeverityModel

__all__ = ["GAMSeverityModel"]

_GEO_GRANULARITIES: Final[frozenset[str]] = frozenset({"region", "province", "postcode"})
_MAX_POINTS: Final[int] = 80
_ETA_BOUND: Final[float] = 30.0


class _LocalSmoother:
    """Lisseur par polynôme local : fenêtre des plus proches voisins et poids tricube.

    La valeur lissée en `x0` est la constante d'une régression pondérée de degré `degree` sur la
    part `span` des observations les plus proches de `x0`.
    """

    def __init__(self, x: np.ndarray, weights: np.ndarray, span: float, degree: int) -> None:
        """Calcule la matrice de lissage aux points distincts de `x` (au plus 80, par quantiles)."""
        points, codes = np.unique(x, return_inverse=True)
        if points.size > _MAX_POINTS:
            edges = np.unique(np.quantile(x, np.linspace(0.0, 1.0, _MAX_POINTS + 1)))
            cells = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, edges.size - 2)
            _, codes = np.unique(cells, return_inverse=True)
            points = np.bincount(codes, weights * x) / np.bincount(codes, weights)
        self.points = points
        self.codes = codes
        self._weights = weights
        self._mass = np.bincount(codes, weights, minlength=points.size)
        self._matrix = self._smoothing_matrix(span, degree)

    def _smoothing_matrix(self, span: float, degree: int) -> np.ndarray:
        """Résout une régression locale pondérée par point d'évaluation."""
        size = self.points.size
        target = span * float(self._mass.sum())
        out = np.empty((size, size), dtype=np.float64)
        for i, x0 in enumerate(self.points):
            dist = np.abs(self.points - x0)
            order = np.argsort(dist, kind="stable")
            reach = min(int(np.searchsorted(np.cumsum(self._mass[order]), target - 1e-9)), size - 1)
            # Au moins degree + 2 points dans la fenêtre, sinon la régression locale est indéterminée
            width = 1.0001 * float(dist[order][max(reach, min(degree + 1, size - 1))])
            kernel = np.where(dist < width, (1.0 - np.minimum(dist / width, 1.0) ** 3) ** 3, 0.0) * self._mass
            basis = np.vander((self.points - x0) / width, degree + 1, increasing=True)
            gram = basis.T @ (kernel[:, None] * basis)
            gram[np.diag_indices_from(gram)] += 1e-10 * gram[0, 0]
            out[i] = np.linalg.solve(gram, (basis * kernel[:, None]).T)[0]
        return out

    @property
    def effective_df(self) -> float:
        """Trace du lisseur, moins un degré de liberté absorbé par le centrage."""
        return float(np.trace(self._matrix)) - 1.0

    def smooth(self, residual: np.ndarray) -> np.ndarray:
        """Lisse un résidu partiel et centre la courbe sur l'échantillon."""
        means = np.bincount(self.codes, self._weights * residual, minlength=self.points.size) / self._mass
        curve = self._matrix @ means
        return curve - float(np.sum(self._mass * curve) / self._mass.sum())


def _local_scoring(
    x_param: np.ndarray,
    smoothers: Sequence[_LocalSmoother],
    y: np.ndarray,
    weights: np.ndarray,
    offset: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], np.ndarray, bool]:
    """Ajuste `ln(mu) = offset + X beta + somme f_j(x_j)` par score local et rétro-ajustement.

    Sous une loi Gamma à lien logarithmique, les poids de travail sont constants : les matrices de
    lissage ne changent pas d'une itération à l'autre.

    Returns:
        Coefficients, courbes centrées, score ajusté (offset compris) et indicateur de convergence.
    """
    root = np.sqrt(weights)
    solver = np.linalg.pinv(x_param * root[:, None]) * root[None, :]
    parts = np.zeros((len(smoothers), y.size))
    curves = [np.zeros(s.points.size) for s in smoothers]
    beta = np.zeros(x_param.shape[1])
    eta = offset + math.log(float(np.sum(weights * y) / np.sum(weights * np.exp(offset))))
    for _ in range(100):
        mu = np.exp(eta)
        working = eta - offset + (y - mu) / mu
        for _ in range(50):
            beta = solver @ (working - parts.sum(axis=0))
            linear = x_param @ beta
            previous = parts.copy()
            for j, smoother in enumerate(smoothers):
                partial = working - linear - parts.sum(axis=0) + parts[j]
                curves[j] = smoother.smooth(partial)
                parts[j] = curves[j][smoother.codes]
            if float(np.max(np.abs(parts - previous), initial=0.0)) < 1e-9:
                break
        updated = np.clip(offset + linear + parts.sum(axis=0), -_ETA_BOUND, _ETA_BOUND)
        gap = float(np.max(np.abs(updated - eta)))
        eta = updated
        if gap < 1e-8:
            return beta, tuple(curves), eta, True
    return beta, tuple(curves), eta, False


class GAMSeverityModel(SeverityModel):
    """GAM Gamma à lien logarithmique : partie linéaire et une courbe locale par variable numérique."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        span: float = 0.5,
        degree: int = 1,
        geo_granularity: Literal["region", "province", "postcode"] = "region",
        min_level_claims: float = 10.0,
        pooled_years: Sequence[int] = (),
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
        min_severity_floor: float = 0.0,
    ) -> None:
        """Initialise un modèle GAM de sévérité non ajusté.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues ; chaque variable numérique reçoit une courbe.
            span: Part des sinistres dans la fenêtre de lissage, dans ]0, 1].
            degree: Degré du polynôme local (1 ou 2).
            geo_granularity: Granularité géographique (`'region'`, `'province'` ou `'postcode'`).
            min_level_claims: Nombre minimal de sinistres pour conserver une modalité.
            pooled_years: Exercices regroupés avec l'exercice de référence.
            include_risk_year: Inclut `admi_risk_year` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction hors apprentissage.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Modélise le ratio `severite / veh_value` si True.
            min_severity_floor: Plancher minimal appliqué aux coûts d'apprentissage.

        Raises:
            ValueError: Si un hyperparamètre est invalide.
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
        self._span = float(span)
        self._degree = degree
        self._geo_granularity = geo_granularity
        self._min_level_claims = float(min_level_claims)
        self._pooled_years = tuple(pooled_years)

        # Attributs renseignés uniquement via _fitted_copy pour préserver l'immuabilité
        self._design: Optional[SeverityDesign] = None
        self._beta: Optional[np.ndarray] = None
        self._smoothers: tuple[_LocalSmoother, ...] = ()
        self._curves: tuple[np.ndarray, ...] = ()
        self._balance_factor: float = 1.0
        self._diagnostics: Optional[Mapping[str, Any]] = None
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GAMSeverityModel")

    @classmethod
    def from_glm(
        cls,
        glm: GammaGLMSeverityModel,
        *,
        span: float = 0.5,
        extra_smooth_features: Sequence[str] = (),
    ) -> GAMSeverityModel:
        """Reprend les variables d'un `GammaGLMSeverityModel` et lisse ses variables numériques."""
        hp = dict(glm.hyperparameters)
        return cls(
            glm.phase,
            tuple(dict.fromkeys([*glm.features, *extra_smooth_features])),
            span=span,
            geo_granularity=str(hp.get("geo_granularity", "region")),  # type: ignore[arg-type]
            min_level_claims=float(hp.get("min_level_claims", 10.0)),
            pooled_years=tuple(hp.get("pooled_years", ())),
            include_risk_year=glm.include_risk_year,
            reference_prediction_year=glm.reference_prediction_year,
            base_model=glm.base_model,
            model_value_ratio=glm.model_value_ratio,
            min_severity_floor=glm.min_severity_floor,
        )

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres spécifiques au GAM."""
        return {
            "span": self._span,
            "degree": self._degree,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "pooled_years": self._pooled_years,
        }

    def _clean_offset(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie l'offset logarithmique fini d'un éventuel modèle de base."""
        return np.nan_to_num(np.asarray(self._total_log_offset(dataset), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    def _smooth_columns(self, dataset: PolicyDataset, design: SeverityDesign) -> np.ndarray:
        """Renvoie les variables lissées, bornées au support d'apprentissage."""
        columns = design.build_smooth(dataset, unit_scale=False)
        return np.empty((dataset.size(), 0)) if columns is None else columns

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GAM Gamma par score local, puis rétablit l'équilibre global en euros."""
        target = np.maximum(np.asarray(self._observed_target(prepared_dataset), dtype=np.float64), 1e-8)
        weights = np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64)
        offset = self._clean_offset(prepared_dataset)
        eff_years = self._effective_risk_years(prepared_dataset, fitting=True)
        design = SeverityDesign.learn(
            prepared_dataset,
            self.features,
            effective_years=eff_years,
            include_risk_year=self.include_risk_year,
            reference_year=self.reference_prediction_year,
            weights=weights,
            smooth_features=tuple(f for f in self.features if f in NUMERIC_FEATURES),
            geo_granularity=self._geo_granularity,
            min_level_claims=self._min_level_claims,
            pooled_years=self._pooled_years,
        )
        x_param = design.build_parametric(prepared_dataset, effective_years=eff_years)
        x_smooth = self._smooth_columns(prepared_dataset, design)
        smoothers = tuple(_LocalSmoother(x_smooth[:, j], weights, self._span, self._degree) for j in range(x_smooth.shape[1]))
        beta, curves, eta, converged = _local_scoring(x_param, smoothers, target, weights, offset)

        scale = np.asarray(prepared_dataset.column_array("veh_value"), dtype=np.float64) if self.model_value_ratio else 1.0
        observed, raw = target * scale, np.exp(eta) * scale
        balance = float(np.sum(weights * observed) / np.sum(weights * raw))
        fitted = balance * raw

        n_obs, w_sum = target.size, float(np.sum(weights))
        edf_total = float(np.linalg.matrix_rank(x_param)) + sum(s.effective_df for s in smoothers)
        phi_mle = profile_gamma_dispersion(observed, fitted, weights)
        log_lik = severity_log_likelihood(observed, fitted, weights, phi_mle, distribution="gamma")
        diagnostics = MappingProxyType(
            {
                "n_obs": n_obs,
                "total_claims": w_sum,
                "edf_total": edf_total,
                "smooth_variables": tuple(str(spec["variable"]) for spec in design.smooth_specs),
                "span": self._span,
                "deviance": w_sum * weighted_gamma_deviance(observed, fitted, weights),
                "dispersion": float(np.sum(weights * ((observed - fitted) / fitted) ** 2) / max(n_obs - edf_total, 1.0)),
                "log_likelihood": log_lik,
                "aic": 2.0 * (edf_total + 1.0) - 2.0 * log_lik,
                "converged": converged,
            }
        )
        return self._fitted_copy(
            prepared_dataset,
            _design=design,
            _beta=beta,
            _smoothers=smoothers,
            _curves=curves,
            _balance_factor=balance,
            _diagnostics=diagnostics,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen ; hors du support observé, chaque courbe garde sa valeur au bord."""
        if self._design is None or self._beta is None:
            raise UnfittedModelError("GAMSeverityModel must be fitted before predict()")
        eff_years = self._effective_risk_years(dataset, fitting=False)
        eta = self._clean_offset(dataset) + self._design.build_parametric(dataset, effective_years=eff_years) @ self._beta
        x_smooth = self._smooth_columns(dataset, self._design)
        for j, (smoother, curve) in enumerate(zip(self._smoothers, self._curves)):
            eta = eta + np.interp(x_smooth[:, j], smoother.points, curve)
        preds = self._balance_factor * np.exp(np.clip(eta, -_ETA_BOUND, _ETA_BOUND))
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie les principaux diagnostics statistiques du modèle GAM ajusté.

        Returns:
            Dictionnaire contenant notamment `edf_total`, la fenêtre, la déviance et la dispersion.

        Raises:
            UnfittedModelError: Si le modèle n'a pas encore été ajusté.
        """
        if not self._is_fitted or self._diagnostics is None:
            raise UnfittedModelError("GAMSeverityModel must be fitted before diagnostics_summary()")
        return dict(self._diagnostics)

    def smooth_effect(self, variable: str) -> pd.DataFrame:
        """Renvoie la courbe estimée d'une variable lissée, en relativité par rapport à sa médiane.

        Args:
            variable: Nom de la variable lissée.

        Returns:
            Table `x`, `relativity`.

        Raises:
            UnfittedModelError: Si le modèle n'a pas encore été ajusté.
            ValueError: Si `variable` n'est pas lissée.
        """
        if self._design is None:
            raise UnfittedModelError("GAMSeverityModel must be fitted before smooth_effect()")
        for spec, smoother, curve in zip(self._design.smooth_specs, self._smoothers, self._curves):
            if spec["variable"] == variable:
                reference = float(np.interp(float(spec["median"]), smoother.points, curve))
                return pd.DataFrame({"x": smoother.points, "relativity": np.exp(curve - reference)})
        raise ValueError(f"{variable!r} is not a smooth term of this model")

    def _rep_ok(self) -> bool:
        """Vérifie l'invariant de représentation et la validité des hyperparamètres du GAM."""
        return (
            super()._rep_ok()
            and 0.0 < self._span <= 1.0
            and self._degree in (1, 2)
            and self._geo_granularity in _GEO_GRANULARITIES
            and self._min_level_claims >= 0.0
            and all(isinstance(v, int) for v in self._pooled_years)
        )
