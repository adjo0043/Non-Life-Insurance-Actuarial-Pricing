"""Modèle linéaire généralisé (GLM) Gamma / Log-Normal à lien logarithmique pour la sévérité."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, Optional, Self

import numpy as np
import pandas as pd
import scipy.stats

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

from ._design import (
    GammaFitResult,
    SeverityDesign,
    fit_gamma_or_lognormal,
    profile_gamma_dispersion,
    severity_log_likelihood,
    weighted_gamma_deviance,
)

__all__ = ["GammaGLMSeverityModel", "load_severity_glm"]

_DISTRIBUTIONS: Final[frozenset[str]] = frozenset({"gamma", "lognormal"})
_GEO_GRANULARITIES: Final[frozenset[str]] = frozenset({"region", "province", "postcode"})
_CONTINUOUS_FORMS: Final[frozenset[str]] = frozenset({"lin", "log", "quad"})

def _is_int(x: object, minimum: int = 1) -> bool:
    """Vérifie que `x` est un entier (hors booléen) supérieur ou égal à `minimum`."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum

def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    """Vérifie que `x` est un réel fini compris dans l'intervalle spécifié."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high

class GammaGLMSeverityModel(SeverityModel):
    """Modèle linéaire généralisé (GLM) Gamma ou Log-Normal à lien logarithmique pour la sévérité."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        alpha: float = 0.0,
        l1_ratio: float = 0.0,
        max_iter: int = 200,
        tol: float = 1e-8,
        distribution_family: Literal["gamma", "lognormal"] = "gamma",
        geo_granularity: Literal["region", "province", "postcode"] = "region",
        min_level_claims: float = 10.0,
        continuous_forms: Optional[Mapping[str, str]] = None,
        winsorize_quantile: Optional[float] = None,
        recalibrate_balance: bool = True,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
        min_severity_floor: float = 0.0,
        pooled_years: Sequence[int] = (),
    ) -> None:
        """Initialise un modèle GLM de sévérité non ajusté.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            alpha: Intensité de la régularisation (>= 0.0).
            l1_ratio: Poids de la pénalité L1 dans l'Elastic-Net, entre 0.0 et 1.0.
            max_iter: Nombre maximal d'itérations d'optimisation (>= 1).
            tol: Tolérance de convergence (> 0.0).
            distribution_family: Famille de distribution (`'gamma'` ou `'lognormal'`).
            geo_granularity: Granularité géographique (`'region'`, `'province'` ou `'postcode'`).
            min_level_claims: Nombre minimal de sinistres pour conserver une modalité.
            continuous_forms: Transformation par variable continue (`'lin'`, `'log'` ou `'quad'`).
            winsorize_quantile: Quantile supérieur d'écrêtage de la cible lors de l'ajustement, ou None.
            recalibrate_balance: Recalibre les prédictions pour assurer l'équilibre global en euros si True.
            include_risk_year: Inclut `admi_risk_year` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction hors apprentissage.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Modélise le ratio `severite / veh_value` si True.
            min_severity_floor: Plancher minimal appliqué aux prédictions de sévérité.
            pooled_years: Exercices regroupés avec l'exercice de référence (modalités fusionnées).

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
        self._alpha = float(alpha) if isinstance(alpha, int) and not isinstance(alpha, bool) else alpha
        self._l1_ratio = float(l1_ratio) if isinstance(l1_ratio, int) and not isinstance(l1_ratio, bool) else l1_ratio
        self._max_iter = max_iter
        self._tol = float(tol) if isinstance(tol, int) and not isinstance(tol, bool) else tol
        self._distribution_family = distribution_family
        self._geo_granularity = geo_granularity
        self._min_level_claims = float(min_level_claims) if isinstance(min_level_claims, int) and not isinstance(min_level_claims, bool) else min_level_claims
        self._continuous_forms = MappingProxyType(dict(continuous_forms or {}))
        self._winsorize_quantile = winsorize_quantile
        self._recalibrate_balance = recalibrate_balance
        self._pooled_years = tuple(pooled_years)

        # Attributs renseignés uniquement via _fitted_copy pour préserver l'immuabilité
        self._design: Optional[SeverityDesign] = None
        self._fit_result: Optional[GammaFitResult] = None
        self._euro_balance_factor: float = 1.0
        self._n_obs: int = 0
        self._total_claims: float = 0.0

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GammaGLMSeverityModel")
        assert self._rep_ok()

    @property
    def distribution_family(self) -> str:
        """Famille de distribution modélisée (`'gamma'` ou `'lognormal'`)."""
        return self._distribution_family

    @property
    def geo_granularity(self) -> str:
        """Granularité géographique appliquée à `geo_postcode_2digits`."""
        return self._geo_granularity

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres spécifiques au GLM."""
        return {
            "alpha": self._alpha,
            "l1_ratio": self._l1_ratio,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "distribution_family": self._distribution_family,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "continuous_forms": dict(self._continuous_forms),
            "winsorize_quantile": self._winsorize_quantile,
            "recalibrate_balance": self._recalibrate_balance,
            "pooled_years": self._pooled_years,
        }

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GLM sur les polices sinistrées pondérées par `claim_number`."""
        y_raw_target = np.asarray(self._observed_target(prepared_dataset), dtype=np.float64)
        weights = np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64)
        offset = np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64)
        eff_years = self._effective_risk_years(prepared_dataset, fitting=True)

        if self._winsorize_quantile is not None:
            cap = float(np.quantile(y_raw_target, self._winsorize_quantile))
            y_fit = np.minimum(y_raw_target, cap)
        else:
            y_fit = y_raw_target

        design = SeverityDesign.learn(
            prepared_dataset,
            self.features,
            effective_years=eff_years,
            include_risk_year=self.include_risk_year,
            reference_year=self.reference_prediction_year,
            weights=weights,
            continuous_forms=self._continuous_forms,
            geo_granularity=self._geo_granularity,
            min_level_claims=self._min_level_claims,
            pooled_years=self._pooled_years,
        )
        x_mat = design.build_parametric(prepared_dataset, effective_years=eff_years)

        fit_res = fit_gamma_or_lognormal(
            x_mat,
            y_fit=y_fit,
            y_balance=y_raw_target,
            weights=weights,
            offset=offset,
            distribution=self._distribution_family,
            alpha=self._alpha,
            l1_ratio=self._l1_ratio,
            max_iter=self._max_iter,
            tol=self._tol,
            recalibrate_balance=self._recalibrate_balance,
        )

        # Garantit l'équilibre global exact en euros (y compris lorsque model_value_ratio=True)
        euro_factor = 1.0
        off_clean = np.nan_to_num(offset, nan=0.0, posinf=0.0, neginf=0.0)
        raw_unit_preds = fit_res.balance_multiplier * np.exp(np.clip(x_mat @ fit_res.beta + off_clean, -30.0, 30.0))
        if self.model_value_ratio:
            veh_val = np.asarray(prepared_dataset.column_array("veh_value"), dtype=np.float64)
            euro_preds = raw_unit_preds * veh_val
            euro_obs = y_raw_target * veh_val
        else:
            veh_val = None
            euro_preds = raw_unit_preds
            euro_obs = y_raw_target
        if self._recalibrate_balance:
            euro_factor = float(np.sum(weights * euro_obs) / max(float(np.sum(weights * euro_preds)), 1e-12))

        if self.model_value_ratio or abs(euro_factor - 1.0) > 1e-12:
            final_euro_preds = np.maximum(euro_factor * euro_preds, 1e-12)
            w_sum = float(np.sum(weights))
            n_obs = prepared_dataset.size()
            edf = fit_res.effective_df if fit_res.effective_df > 0.0 else float(x_mat.shape[1])
            df_resid = max(float(n_obs) - edf, 1.0)
            dev_final = float(w_sum * weighted_gamma_deviance(euro_obs, final_euro_preds, weights))
            scale_null = np.exp(np.clip(off_clean, -30.0, 30.0))
            if veh_val is not None:
                scale_null = scale_null * veh_val
            mu0_scale = float(np.sum(weights * euro_obs) / max(float(np.sum(weights * scale_null)), 1e-12))
            null_dev_final = float(w_sum * weighted_gamma_deviance(euro_obs, np.maximum(mu0_scale * scale_null, 1e-12), weights))
            if self._distribution_family == "lognormal":
                log_loc_euro = x_mat @ fit_res.beta + off_clean + (np.log(np.maximum(veh_val, 1e-12)) if veh_val is not None else 0.0)
                resid_log = np.log(np.maximum(euro_obs, 1e-12)) - log_loc_euro
                disp_final = max(float(np.sum(weights * resid_log * resid_log) / df_resid), 1e-8)
                ll_final = severity_log_likelihood(
                    euro_obs,
                    final_euro_preds,
                    weights,
                    disp_final,
                    distribution="lognormal",
                    log_location=log_loc_euro,
                )
            else:
                disp_final = max(float(np.sum(weights * ((euro_obs - final_euro_preds) / final_euro_preds) ** 2) / df_resid), 1e-8)
                phi_mle_final = profile_gamma_dispersion(euro_obs, final_euro_preds, weights)
                ll_final = severity_log_likelihood(euro_obs, final_euro_preds, weights, phi_mle_final, distribution="gamma")
            cov_final = fit_res.covariance * (disp_final / max(fit_res.dispersion, 1e-8))
            fit_res = dataclasses.replace(
                fit_res,
                covariance=cov_final,
                dispersion=disp_final,
                deviance=dev_final,
                null_deviance=null_dev_final,
                log_likelihood=ll_final,
            )

        return self._fitted_copy(
            prepared_dataset,
            _design=design,
            _fit_result=fit_res,
            _euro_balance_factor=euro_factor,
            _n_obs=prepared_dataset.size(),
            _total_claims=float(np.sum(weights)),
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        if self._design is None or self._fit_result is None:
            raise UnfittedModelError("GammaGLMSeverityModel must be fitted before predict()")
        eff_years = self._effective_risk_years(dataset, fitting=False)
        x_mat = self._design.build_parametric(dataset, effective_years=eff_years)
        offset = np.nan_to_num(self._total_log_offset(dataset), nan=0.0, posinf=0.0, neginf=0.0)
        eta = np.clip(x_mat @ self._fit_result.beta + offset, -30.0, 30.0)
        preds = (self._fit_result.balance_multiplier * self._euro_balance_factor) * np.exp(eta)
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def coefficient_table(self) -> pd.DataFrame:
        """Construit le tableau des coefficients estimés et des relativités du modèle.

        Returns:
            DataFrame contenant les termes, coefficients, erreurs-types, statistiques de Student, p-valeurs et relativités.

        Raises:
            UnfittedModelError: Si le modèle n'a pas encore été ajusté.
        """
        if not self._is_fitted or self._design is None or self._fit_result is None:
            raise UnfittedModelError("GammaGLMSeverityModel must be fitted before coefficient_table()")
        beta = self._fit_result.beta.copy()
        beta[0] += math.log(max(self._fit_result.balance_multiplier * self._euro_balance_factor, 1e-12))
        se = np.sqrt(np.maximum(np.diag(self._fit_result.covariance), 1e-16))
        edf = self._fit_result.effective_df if self._fit_result.effective_df > 0.0 else float(len(self._design.column_names))
        df_resid = max(float(self._n_obs) - edf, 1.0)
        t_stat = beta / se
        p_val = 2.0 * scipy.stats.t.sf(np.abs(t_stat), df=df_resid)
        robust = self._fit_result.robust_covariance
        se_rob = np.sqrt(np.maximum(np.diag(robust), 1e-16)) if robust is not None else np.full(beta.size, np.nan)
        z_rob = beta / se_rob
        return pd.DataFrame(
            {
                "term": list(self._design.column_names),
                "coef": beta,
                "std_error": se,
                "t_value": t_stat,
                "p_value": p_val,
                "std_error_robust": se_rob,
                "z_robust": z_rob,
                "p_robust": 2.0 * scipy.stats.norm.sf(np.abs(z_rob)),
                "relativity": np.exp(np.clip(beta, -20.0, 20.0)),
            }
        )

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie un résumé statistique du modèle GLM ajusté.

        Returns:
            Dictionnaire contenant la distribution, les effectifs, les déviances, la dispersion, la log-vraisemblance, AIC/BIC et la convergence.

        Raises:
            UnfittedModelError: Si le modèle n'a pas encore été ajusté.
        """
        if not self._is_fitted or self._design is None or self._fit_result is None:
            raise UnfittedModelError("GammaGLMSeverityModel must be fitted before diagnostics_summary()")
        k = len(self._design.column_names)
        edf = self._fit_result.effective_df if self._fit_result.effective_df > 0.0 else float(k)
        n = max(self._n_obs, 1)
        dev = self._fit_result.deviance
        phi = max(self._fit_result.dispersion, 1e-8)
        ll = float(self._fit_result.log_likelihood)
        k_ll = edf + 1.0
        aic = -2.0 * ll + 2.0 * k_ll
        aicc = aic + 2.0 * k_ll * (k_ll + 1.0) / max(float(n) - k_ll - 1.0, 1.0)
        bic = -2.0 * ll + math.log(n) * k_ll
        pseudo_aic = dev / phi + 2.0 * edf
        pseudo_bic = dev / phi + math.log(n) * edf
        return {
            "distribution": self._distribution_family,
            "n_obs": self._n_obs,
            "total_claims": self._total_claims,
            "n_params": k,
            "effective_df": edf,
            "deviance": dev,
            "null_deviance": self._fit_result.null_deviance,
            "dispersion": phi,
            "log_likelihood": ll,
            "aic": aic,
            "aicc": aicc,
            "bic": bic,
            "pseudo_aic": pseudo_aic,
            "pseudo_bic": pseudo_bic,
            "converged": self._fit_result.converged,
            "iterations": self._fit_result.iterations,
        }

    def to_json(self, path: str | Path, **extra: Any) -> None:
        """Sauvegarde la configuration du modèle GLM de sévérité au format JSON.

        Args:
            path: Chemin du fichier JSON de destination.
            **extra: Champs supplémentaires ajoutés au document sérialisé.
        """
        payload = {
            "phase": self.phase.name,
            "features": list(self.features),
            "include_risk_year": self.include_risk_year,
            "reference_prediction_year": self.reference_prediction_year,
            "model_value_ratio": self.model_value_ratio,
            "min_severity_floor": self.min_severity_floor,
            "hyperparameters": dict(self._hyperparameters()),
            **extra,
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _rep_ok(self) -> bool:
        """Vérifie l'invariant de représentation et la validité des hyperparamètres du GLM."""
        wins_ok = self._winsorize_quantile is None or _is_real(self._winsorize_quantile, 0.5, 1.0, low_open=True)
        forms_ok = isinstance(self._continuous_forms, MappingProxyType) and all(
            isinstance(k, str) and v in _CONTINUOUS_FORMS for k, v in self._continuous_forms.items()
        )
        return (
            super()._rep_ok()
            and _is_real(self._alpha, 0.0)
            and _is_real(self._l1_ratio, 0.0, 1.0)
            and _is_int(self._max_iter, 1)
            and _is_real(self._tol, 0.0, low_open=True)
            and self._distribution_family in _DISTRIBUTIONS
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
            and forms_ok
            and wins_ok
            and isinstance(self._recalibrate_balance, bool)
            and all(_is_int(v, 1900) for v in self._pooled_years)
        )

def load_severity_glm(path: str | Path) -> GammaGLMSeverityModel:
    """Reconstruit un `GammaGLMSeverityModel` non ajusté depuis un fichier JSON.

    Args:
        path: Chemin du fichier JSON généré par `to_json`.

    Returns:
        Instance non ajustée de `GammaGLMSeverityModel`.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hp = dict(data.get("hyperparameters", {}))
    return GammaGLMSeverityModel(
        ModelingPhase[data["phase"]],
        data["features"],
        include_risk_year=bool(data.get("include_risk_year", True)),
        reference_prediction_year=int(data.get("reference_prediction_year", 2024)),
        model_value_ratio=bool(data.get("model_value_ratio", False)),
        min_severity_floor=float(data.get("min_severity_floor", 0.0)),
        **hp,
    )
