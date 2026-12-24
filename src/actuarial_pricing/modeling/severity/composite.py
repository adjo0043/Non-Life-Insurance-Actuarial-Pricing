"""Modèles composites de sévérité : couche attritionnelle (<= seuil), propension et excès GPD."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, Literal, Optional, Self

import numpy as np
from scipy.optimize import minimize
from scipy.stats import genpareto

from actuarial_pricing.analytics.exposure import severity_inflation_index
from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

from ._design import SeverityDesign

__all__ = [
    "AttritionalSeverityModel",
    "CompositeSplicedSeverityModel",
    "ExceedancePropensityModel",
    "GPDExcessSeverityModel",
]

_GEO_GRANULARITIES: Final[frozenset[str]] = frozenset({"region", "province", "postcode"})

def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False, high_open: bool = False) -> bool:
    """Vérifie qu'une valeur est un nombre réel fini dans l'intervalle spécifié."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and (x < high if high_open else x <= high)

def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Calcule un quantile pondéré par interpolation linéaire sur les valeurs triées."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.size == 1:
        return float(v[0])
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    if np.allclose(w_s, w_s[0]):
        return float(np.quantile(v_s, q))
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / max(float(np.sum(w_s)), 1e-12)
    return float(np.interp(q, cdf, v_s))

def _compute_year_thresholds(
    dataset: PolicyDataset,
    threshold_quantile: float,
    reference_year: int,
    *,
    inflation_cap_quantile: float = 0.95,
) -> tuple[float, Mapping[int, float]]:
    """Apprend sans fuite le seuil de référence `u_ref` et les facteurs d'indexation annuels sur `dataset`."""
    counts = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    amounts = np.asarray(dataset.column_array("claim_amount"), dtype=np.float64)
    years = np.asarray(dataset.column_array("admi_risk_year"), dtype=np.int64)
    hit = counts >= 1.0
    w_hit = counts[hit]
    years_hit = years[hit]
    if bool(np.any(w_hit > 1.0 + 1e-9)):
        warnings.warn(
            "Le découpage par seuil suppose une granularité sinistre individuel (claim_number == 1).",
            UserWarning,
            stacklevel=2,
        )
    present_years = sorted(set(int(y) for y in years_hit.tolist()))
    if len(present_years) <= 1:
        idx_map = {int(y): 1.0 for y in present_years}
    else:
        anchor_year = reference_year if reference_year in present_years else max(present_years)
        idx_map = dict(
            severity_inflation_index(dataset, base_year=anchor_year, cap_quantile=inflation_cap_quantile)
        )
    unit_sev = amounts[hit] / w_hit
    factors = np.array([float(idx_map.get(int(y), 1.0)) for y in years_hit], dtype=np.float64)
    indexed = unit_sev * factors
    u_ref = _weighted_quantile(indexed, w_hit, threshold_quantile)
    # Seuil nominal annuel u_t = u_ref / factor_t pour aligner le dépassement en euros constants
    thresholds_by_year = {int(y): u_ref / max(float(f), 1e-8) for y, f in idx_map.items()}
    return u_ref, MappingProxyType(thresholds_by_year)

def _policy_thresholds(
    years: np.ndarray,
    thresholds_by_year: Mapping[int, float],
    default_u: float,
) -> np.ndarray:
    """Associe à chaque police le seuil correspondant à son année de risque."""
    return np.array([float(thresholds_by_year.get(int(y), default_u)) for y in years], dtype=np.float64)

class AttritionalSeverityModel(SeverityModel):
    """Modèle de sévérité attritionnelle ajustant un `SeverityModel` sur les coûts plafonnés au seuil."""

    def __init__(
        self,
        inner_model: SeverityModel,
        *,
        threshold_quantile: float = 0.95,
    ) -> None:
        """Initialise le modèle de sévérité attritionnelle.

        Args:
            inner_model: Modèle de sévérité interne ajusté sur les coûts écrêtés.
            threshold_quantile: Quantile définissant le seuil de plafonnement des sinistres.

        Raises:
            TypeError: Si `inner_model` n'est pas une instance de `SeverityModel`.
            ValueError: Si les paramètres du modèle sont invalides.
        """
        if not isinstance(inner_model, SeverityModel):
            raise TypeError(f"inner_model must be a SeverityModel, got {type(inner_model).__name__}")
        super().__init__(
            inner_model.phase,
            inner_model.features,
            include_risk_year=inner_model.include_risk_year,
            reference_prediction_year=inner_model.reference_prediction_year,
            base_model=inner_model.base_model,
            model_value_ratio=inner_model.model_value_ratio,
            min_severity_floor=inner_model.min_severity_floor,
        )
        self._inner_template = inner_model
        self._threshold_quantile = float(threshold_quantile) if isinstance(threshold_quantile, int) and not isinstance(threshold_quantile, bool) else threshold_quantile
        self._fitted_inner: Optional[SeverityModel] = None
        self._u_ref: float = 0.0
        self._thresholds_by_year: Optional[Mapping[int, float]] = None
        if not self._rep_ok():
            raise ValueError("Invalid parameters for AttritionalSeverityModel")

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres du modèle attritionnel."""
        return {"threshold_quantile": self._threshold_quantile, "inner": dict(self._inner_template.hyperparameters)}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Plafonne les sinistres au seuil annuel appris puis ajuste le modèle interne."""
        u_ref, u_by_yr = _compute_year_thresholds(
            prepared_dataset, self._threshold_quantile, self.reference_prediction_year
        )
        counts = np.asarray(prepared_dataset.column_array("claim_number"), dtype=np.float64)
        amounts = np.asarray(prepared_dataset.column_array("claim_amount"), dtype=np.float64)
        years = self._effective_risk_years(prepared_dataset, fitting=True)
        u_vec = _policy_thresholds(years, u_by_yr, u_ref)
        capped_amounts = counts * np.minimum(amounts / np.maximum(counts, 1.0), u_vec)
        capped_ds = prepared_dataset._with_col_overrides({"claim_amount": capped_amounts})
        fitted_inner = self._inner_template.fit(capped_ds)
        return self._fitted_copy(
            prepared_dataset,
            _fitted_inner=fitted_inner,
            _u_ref=u_ref,
            _thresholds_by_year=u_by_yr,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit la sévérité attritionnelle via le modèle interne ajusté."""
        if self._fitted_inner is None:
            raise UnfittedModelError("AttritionalSeverityModel must be fitted before predict()")
        return self._fitted_inner.predict(dataset)

    def _rep_ok(self) -> bool:
        """Vérifie la validité du modèle interne et du quantile de seuil."""
        return (
            super()._rep_ok()
            and isinstance(self._inner_template, SeverityModel)
            and _is_real(self._threshold_quantile, 0.5, 1.0, low_open=True, high_open=True)
        )

class ExceedancePropensityModel(ActuarialModel):
    """Modèle de propension au dépassement du seuil par régression logistique régularisée."""

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        threshold_quantile: float = 0.95,
        alpha: float = 1e-2,
        geo_granularity: Literal["region", "province", "postcode"] = "region",
        min_level_claims: float = 20.0,
        pooled_years: Sequence[int] = (),
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
    ) -> None:
        """Initialise le modèle de propension au dépassement de seuil.

        Args:
            phase: Phase de modélisation du tarif.
            features: Liste optionnelle des variables explicatives.
            threshold_quantile: Quantile définissant le seuil de dépassement.
            alpha: Intensité de la pénalisation L2 de la régression logistique.
            geo_granularity: Granularité géographique (`'region'`, `'province'` ou `'postcode'`).
            min_level_claims: Nombre minimal de sinistres pour conserver une modalité.
            pooled_years: Exercices regroupés avec l'exercice de référence.
            include_risk_year: Si `True`, inclut l'année de risque comme variable de contrôle.
            reference_prediction_year: Année de référence utilisée en prédiction.

        Raises:
            ValueError: Si les paramètres du modèle sont invalides.
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
        )
        self._threshold_quantile = float(threshold_quantile) if isinstance(threshold_quantile, int) and not isinstance(threshold_quantile, bool) else threshold_quantile
        self._alpha = float(alpha) if isinstance(alpha, int) and not isinstance(alpha, bool) else alpha
        self._geo_granularity = geo_granularity
        self._min_level_claims = float(min_level_claims) if isinstance(min_level_claims, int) and not isinstance(min_level_claims, bool) else min_level_claims
        self._pooled_years = tuple(pooled_years)
        self._design: Optional[SeverityDesign] = None
        self._beta: Optional[np.ndarray] = None
        if not self._rep_ok():
            raise ValueError("Invalid parameters for ExceedancePropensityModel")

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres du modèle de propension."""
        return {
            "threshold_quantile": self._threshold_quantile,
            "alpha": self._alpha,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
        }

    def _prepare_training_subset(self, dataset: PolicyDataset) -> PolicyDataset:
        """Filtre le jeu de données pour ne conserver que les polices sinistrées."""
        return dataset.filter_positive_claims()

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Estime la probabilité de dépassement du seuil par régression logistique pondérée."""
        u_ref, u_by_yr = _compute_year_thresholds(
            prepared_dataset, self._threshold_quantile, self.reference_prediction_year
        )
        counts = np.asarray(prepared_dataset.column_array("claim_number"), dtype=np.float64)
        amounts = np.asarray(prepared_dataset.column_array("claim_amount"), dtype=np.float64)
        eff_years = self._effective_risk_years(prepared_dataset, fitting=True)
        u_vec = _policy_thresholds(eff_years, u_by_yr, u_ref)
        y_bin = (amounts / np.maximum(counts, 1.0) > u_vec).astype(np.float64)

        design = SeverityDesign.learn(
            prepared_dataset,
            self.features,
            effective_years=eff_years,
            include_risk_year=self.include_risk_year,
            reference_year=self.reference_prediction_year,
            weights=counts,
            geo_granularity=self._geo_granularity,
            min_level_claims=self._min_level_claims,
            pooled_years=self._pooled_years,
        )
        x = design.build_parametric(prepared_dataset, effective_years=eff_years)
        p_cols = x.shape[1]
        w_sum = float(np.sum(counts))
        p_bar = float(np.clip(np.sum(counts * y_bin) / max(w_sum, 1.0), 1e-4, 1.0 - 1e-4))
        beta = np.zeros(p_cols, dtype=np.float64)
        beta[0] = math.log(p_bar / (1.0 - p_bar))
        pen = np.full(p_cols, max(self._alpha, 1e-6) * w_sum, dtype=np.float64)
        pen[0] = 0.0

        def _nll(b: np.ndarray) -> float:
            eta_b = np.clip(x @ b, -15.0, 15.0)
            return float(np.sum(counts * (np.logaddexp(0.0, eta_b) - y_bin * eta_b)) + 0.5 * np.sum(pen * b * b))

        cur_nll = _nll(beta)
        # Optimisation par Newton-Raphson pondéré avec recherche linéaire
        for _ in range(50):
            eta = np.clip(x @ beta, -15.0, 15.0)
            prob = 1.0 / (1.0 + np.exp(-eta))
            w_irls = counts * np.maximum(prob * (1.0 - prob), 1e-6)
            grad = x.T @ (counts * (y_bin - prob)) - pen * beta
            hess = x.T @ (x * w_irls[:, None]) + np.diag(pen)
            try:
                direction = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(hess, grad, rcond=None)[0]
            step_scale = 1.0
            cand = beta
            cand_nll = cur_nll
            while step_scale >= 1e-4:
                cand = beta + step_scale * direction
                cand_nll = _nll(cand)
                if cand_nll <= cur_nll + 1e-10 * (abs(cur_nll) + 1.0):
                    break
                step_scale *= 0.5
            delta = cand - beta
            beta, cur_nll = cand, cand_nll
            if float(np.max(np.abs(delta))) < 1e-7:
                break

        return self._fitted_copy(prepared_dataset, _design=design, _beta=beta)

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit la probabilité qu'un sinistre dépasse le seuil annuel."""
        if self._design is None or self._beta is None:
            raise UnfittedModelError("ExceedancePropensityModel must be fitted before predict()")
        eff_years = self._effective_risk_years(dataset, fitting=False)
        x = self._design.build_parametric(dataset, effective_years=eff_years)
        eta = np.clip(x @ self._beta, -15.0, 15.0)
        return np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-6, 1.0 - 1e-6)

    def _rep_ok(self) -> bool:
        """Vérifie la validité du quantile de seuil et des hyperparamètres."""
        return (
            super()._rep_ok()
            and _is_real(self._threshold_quantile, 0.5, 1.0, low_open=True, high_open=True)
            and _is_real(self._alpha, 0.0)
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
        )

class GPDExcessSeverityModel(SeverityModel):
    """Modèle d'excès moyen au-delà du seuil `u_t` par loi de Pareto généralisée (GPD) indexée."""

    def __init__(
        self,
        phase: ModelingPhase = ModelingPhase.PHASE_1_DRIVER_VEHICLE,
        features: Optional[Sequence[str]] = None,
        *,
        threshold_quantile: float = 0.95,
        max_xi: float = 0.80,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
    ) -> None:
        """Initialise le modèle d'excès de sévérité par loi de Pareto généralisée.

        Args:
            phase: Phase de modélisation du tarif.
            features: Liste optionnelle des variables explicatives.
            threshold_quantile: Quantile définissant le seuil de déclenchement des excès.
            max_xi: Borne supérieure appliquée au paramètre de forme de la loi GPD.
            include_risk_year: Si `True`, réindexe les excès prédits selon l'année de risque.
            reference_prediction_year: Année de référence utilisée pour l'indexation.

        Raises:
            ValueError: Si les paramètres du modèle sont invalides.
        """
        super().__init__(
            phase,
            features,
            include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year,
        )
        self._threshold_quantile = float(threshold_quantile) if isinstance(threshold_quantile, int) and not isinstance(threshold_quantile, bool) else threshold_quantile
        self._max_xi = float(max_xi) if isinstance(max_xi, int) and not isinstance(max_xi, bool) else max_xi
        self._mean_excess_ref: float = 0.0
        self._u_ref: float = 0.0
        self._thresholds_by_year: Optional[Mapping[int, float]] = None
        self._xi: float = 0.0
        self._sigma: float = 0.0
        if not self._rep_ok():
            raise ValueError("Invalid parameters for GPDExcessSeverityModel")

    @property
    def gpd_params(self) -> dict[str, float]:
        """Renvoie les paramètres GPD appris au niveau de l'année de référence.

        Returns:
            Dictionnaire contenant `u_ref`, `xi`, `sigma` et `mean_excess_ref`.

        Raises:
            UnfittedModelError: Si le modèle n'a pas encore été entraîné.
        """
        if not self._is_fitted:
            raise UnfittedModelError("GPDExcessSeverityModel is not fitted")
        return {
            "u_ref": self._u_ref,
            "xi": self._xi,
            "sigma": self._sigma,
            "mean_excess_ref": self._mean_excess_ref,
        }

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres du modèle d'excès GPD."""
        return {"threshold_quantile": self._threshold_quantile, "max_xi": self._max_xi}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste une loi GPD sur les excès indexés à l'année de référence."""
        u_ref, u_by_yr = _compute_year_thresholds(
            prepared_dataset, self._threshold_quantile, self.reference_prediction_year
        )
        counts = np.asarray(prepared_dataset.column_array("claim_number"), dtype=np.float64)
        amounts = np.asarray(prepared_dataset.column_array("claim_amount"), dtype=np.float64)
        eff_years = self._effective_risk_years(prepared_dataset, fitting=True)
        u_vec = _policy_thresholds(eff_years, u_by_yr, u_ref)
        unit_sev = amounts / np.maximum(counts, 1.0)
        # Ramène les excédents au niveau de l'exercice de référence
        scale_to_ref = u_ref / np.maximum(u_vec, 1e-8)
        indexed_sev = unit_sev * scale_to_ref
        exc_mask = indexed_sev > u_ref
        excess = indexed_sev[exc_mask] - u_ref
        w_exc = np.maximum(counts[exc_mask], 1e-12)

        if excess.size >= 15:
            emp_mean = float(np.sum(w_exc * excess) / np.sum(w_exc))
            xi_init, _, sig_init = genpareto.fit(excess, floc=0.0)
            xi0 = float(np.clip(xi_init, -0.40, self._max_xi - 1e-3))
            sig0 = max(float(sig_init), emp_mean * max(1.0 - xi0, 0.1), 1e-6)
            tail_pen = 50.0

            def _gpd_nll(params: np.ndarray) -> float:
                xi_v, log_sig = float(params[0]), float(params[1])
                sig_v = math.exp(float(np.clip(log_sig, -20.0, 20.0)))
                if abs(xi_v) < 1e-6:
                    nll = float(np.sum(w_exc * (log_sig + excess / sig_v)))
                else:
                    t = 1.0 + xi_v * excess / sig_v
                    if bool(np.any(t <= 1e-12)):
                        return 1e18
                    nll = float(np.sum(w_exc * (log_sig + (1.0 + 1.0 / xi_v) * np.log(t))))
                return nll + 0.5 * tail_pen * max(xi_v - 0.5, 0.0) ** 2

            res = minimize(
                _gpd_nll,
                x0=np.array([xi0, math.log(sig0)], dtype=np.float64),
                method="L-BFGS-B",
                bounds=[
                    (-0.45, self._max_xi),
                    (math.log(max(emp_mean * 1e-4, 1e-6)), math.log(max(emp_mean * 1e4, 1.0))),
                ],
            )
            if res.success and bool(np.all(np.isfinite(res.x))):
                xi_eff = float(res.x[0])
                sigma_hat = math.exp(float(res.x[1]))
            else:
                xi_eff = float(np.clip(xi_init, -0.45, self._max_xi))
                sigma_hat = max(emp_mean * (1.0 - xi_eff), 1e-6)
            mean_excess_ref = float(sigma_hat / max(1.0 - xi_eff, 1e-3))
        elif excess.size > 0:
            xi_eff = 0.0
            sigma_hat = float(np.sum(w_exc * excess) / np.sum(w_exc))
            mean_excess_ref = sigma_hat
        else:
            xi_eff, sigma_hat = 0.0, max(0.1 * u_ref, 1.0)
            mean_excess_ref = sigma_hat

        return self._fitted_copy(
            prepared_dataset,
            _mean_excess_ref=max(float(mean_excess_ref), 1.0),
            _u_ref=u_ref,
            _thresholds_by_year=u_by_yr,
            _xi=float(xi_eff),
            _sigma=float(sigma_hat),
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit l'excès moyen au-delà du seuil, réindexé sur l'année de risque si activé."""
        if self._thresholds_by_year is None:
            raise UnfittedModelError("GPDExcessSeverityModel must be fitted before predict()")
        if self.include_risk_year:
            eff_years = self._effective_risk_years(dataset, fitting=False)
            u_vec = _policy_thresholds(eff_years, self._thresholds_by_year, self._u_ref)
            scale_from_ref = u_vec / max(self._u_ref, 1e-8)
            return np.maximum(self._mean_excess_ref * scale_from_ref, 1e-6)
        return np.full(dataset.size(), max(self._mean_excess_ref, 1e-6), dtype=np.float64)

    def _rep_ok(self) -> bool:
        """Vérifie la validité du quantile de seuil et de la borne `max_xi`."""
        return (
            super()._rep_ok()
            and _is_real(self._threshold_quantile, 0.5, 1.0, low_open=True, high_open=True)
            and _is_real(self._max_xi, 0.1, 0.99)
        )

class CompositeSplicedSeverityModel(SeverityModel):
    """Modèle de sévérité composite combinant couche attritionnelle, propension et excès GPD.

    Estime `S_attr + Propension * Exces_GPD` comme un `SeverityModel` unique évaluable en
    validation croisée et expose ses trois composantes ajustées à `TechnicalTariffEngine`.
    """

    def __init__(
        self,
        base_severity_model: SeverityModel,
        *,
        threshold_quantile: float = 0.95,
        propensity_alpha: float = 1e-2,
        recalibrate_total_balance: bool = True,
    ) -> None:
        """Initialise le modèle de sévérité composite à trois composantes.

        Args:
            base_severity_model: Modèle de sévérité utilisé pour la couche attritionnelle.
            threshold_quantile: Quantile définissant le seuil de séparation attritionnel / grave.
            propensity_alpha: Paramètre de régularisation L2 du modèle de propension.
            recalibrate_total_balance: Si `True`, recalibre la prédiction totale pour assurer l'équilibre global.

        Raises:
            TypeError: Si `base_severity_model` n'est pas une instance de `SeverityModel`.
            ValueError: Si les paramètres du modèle sont invalides.
        """
        if not isinstance(base_severity_model, SeverityModel):
            raise TypeError(f"base_severity_model must be a SeverityModel, got {type(base_severity_model).__name__}")
        super().__init__(
            base_severity_model.phase,
            base_severity_model.features,
            include_risk_year=base_severity_model.include_risk_year,
            reference_prediction_year=base_severity_model.reference_prediction_year,
            base_model=base_severity_model.base_model,
            model_value_ratio=base_severity_model.model_value_ratio,
            min_severity_floor=base_severity_model.min_severity_floor,
        )
        self._base_template = base_severity_model
        self._threshold_quantile = float(threshold_quantile) if isinstance(threshold_quantile, int) and not isinstance(threshold_quantile, bool) else threshold_quantile
        self._propensity_alpha = float(propensity_alpha) if isinstance(propensity_alpha, int) and not isinstance(propensity_alpha, bool) else propensity_alpha
        self._recalibrate_total_balance = recalibrate_total_balance

        self._attritional: Optional[AttritionalSeverityModel] = None
        self._propensity: Optional[ExceedancePropensityModel] = None
        self._excess: Optional[GPDExcessSeverityModel] = None
        self._total_balance_factor: float = 1.0

        if not self._rep_ok():
            raise ValueError("Invalid parameters for CompositeSplicedSeverityModel")

    @property
    def components(self) -> tuple[AttritionalSeverityModel, ExceedancePropensityModel, GPDExcessSeverityModel]:
        """Renvoie les trois sous-modèles ajustés du modèle composite.

        Returns:
            Triplet `(attritional, propensity, excess)` des modèles entraînés.

        Raises:
            UnfittedModelError: Si le modèle composite n'a pas encore été entraîné.
        """
        if not self._is_fitted or self._attritional is None or self._propensity is None or self._excess is None:
            raise UnfittedModelError("CompositeSplicedSeverityModel must be fitted before reading components")
        return self._attritional, self._propensity, self._excess

    @property
    def total_balance_factor(self) -> float:
        """Renvoie le facteur multiplicatif assurant l'équilibre exact sur la charge d'apprentissage."""
        return self._total_balance_factor

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres du modèle composite."""
        return {
            "threshold_quantile": self._threshold_quantile,
            "propensity_alpha": self._propensity_alpha,
            "recalibrate_total_balance": self._recalibrate_total_balance,
            "base": dict(self._base_template.hyperparameters),
        }

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste séquentiellement les trois composantes et calcule le facteur d'équilibre global."""
        attr_m = AttritionalSeverityModel(self._base_template, threshold_quantile=self._threshold_quantile).fit(prepared_dataset)
        base_geo = getattr(self._base_template, "geo_granularity", "region")
        base_min_clm = float(self._base_template.hyperparameters.get("min_level_claims", 20.0))
        prop_m = ExceedancePropensityModel(
            self.phase,
            self.features,
            threshold_quantile=self._threshold_quantile,
            alpha=self._propensity_alpha,
            geo_granularity=base_geo,  # type: ignore[arg-type]
            min_level_claims=base_min_clm,
            pooled_years=tuple(self._base_template.hyperparameters.get("pooled_years", ())),
            include_risk_year=self.include_risk_year,
            reference_prediction_year=self.reference_prediction_year,
        ).fit(prepared_dataset)
        exc_m = GPDExcessSeverityModel(
            self.phase,
            self.features,
            threshold_quantile=self._threshold_quantile,
            include_risk_year=self.include_risk_year,
            reference_prediction_year=self.reference_prediction_year,
        ).fit(prepared_dataset)

        bal = 1.0
        if self._recalibrate_total_balance:
            w = np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64)
            y_raw = np.asarray(self._training_average_severity(prepared_dataset), dtype=np.float64)
            raw_total = attr_m.predict(prepared_dataset) + prop_m.predict(prepared_dataset) * exc_m.predict(prepared_dataset)
            bal = float(np.sum(w * y_raw) / max(float(np.sum(w * raw_total)), 1e-12))

        return self._fitted_copy(
            prepared_dataset,
            _attritional=attr_m,
            _propensity=prop_m,
            _excess=exc_m,
            _total_balance_factor=bal,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Combine les prédictions des trois composantes avec le facteur d'équilibre global."""
        if self._attritional is None or self._propensity is None or self._excess is None:
            raise UnfittedModelError("CompositeSplicedSeverityModel must be fitted before predict()")
        combined = (
            self._attritional.predict(dataset)
            + self._propensity.predict(dataset) * self._excess.predict(dataset)
        )
        return np.maximum(self._total_balance_factor * combined, 1e-6)

    def _rep_ok(self) -> bool:
        """Vérifie la validité du modèle de base et des paramètres composites."""
        return (
            super()._rep_ok()
            and isinstance(self._base_template, SeverityModel)
            and _is_real(self._threshold_quantile, 0.5, 1.0, low_open=True, high_open=True)
            and _is_real(self._propensity_alpha, 0.0)
            and isinstance(self._recalibrate_total_balance, bool)
        )
