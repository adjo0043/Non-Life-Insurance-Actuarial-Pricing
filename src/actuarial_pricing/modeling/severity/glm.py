"""Squelette du modèle GLM Gamma pour la sévérité (coût moyen) des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Optional, Self

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

__all__ = ["GammaGLMSeverityModel"]


def _is_int(x: object, minimum: int = 1) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


class GammaGLMSeverityModel(SeverityModel):
    """Modèle linéaire généralisé (GLM) Gamma à lien logarithmique pour la sévérité."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        alpha: float = 0.0,
        l1_ratio: float = 0.0,
        max_iter: int = 1000,
        tol: float = 1e-6,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        model_value_ratio: bool = False,
    ) -> None:
        super().__init__(
            phase, features, include_risk_year=include_risk_year,
            reference_prediction_year=reference_prediction_year, base_model=base_model,
            model_value_ratio=model_value_ratio,
        )
        self._alpha = alpha
        self._l1_ratio = l1_ratio
        self._max_iter = max_iter
        self._tol = tol
        self._results = None
        self._fit_columns = None
        self._scaler = None
        
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GammaGLMSeverityModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {"alpha": self._alpha, "l1_ratio": self._l1_ratio, "max_iter": self._max_iter, "tol": self._tol}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        # 1. Récupération de la cible et des poids
        y = self._observed_target(prepared_dataset)
        weights = self._severity_weights(prepared_dataset)
        
        # 2. DataFrame Pandas
        if not self.features:
            X_df = pd.DataFrame(index=range(prepared_dataset.size))
        else:
            data = {col: prepared_dataset.column_array(col) for col in self.features}
            X_df = pd.DataFrame(data)

        # 3. One-Hot Encoding et nettoyage de base
        X_df = pd.get_dummies(X_df, drop_first=True, dtype=float)
        X_df = X_df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        fit_cols = list(X_df.columns)

        # --- NETTOYAGE PRÉALABLE (WINSORISATION) ---
        y_array = np.asarray(y, dtype=float)
        y_array = np.nan_to_num(y_array, nan=1.0, posinf=1.0, neginf=1.0)
        y_array = np.where(y_array <= 0, 1e-6, y_array) 
        
        # On coupe le top 1% pour éviter les valeurs aberrantes
        cap_y = np.percentile(y_array, 99)
        y_array = np.minimum(y_array, cap_y)
        
        # Nettoyage de X
        X_array = X_df.values
        X_array = np.nan_to_num(X_array, nan=0.0, posinf=0.0, neginf=0.0)
        if X_array.shape[1] > 0:
            lower = np.percentile(X_array, 1, axis=0)
            upper = np.percentile(X_array, 99, axis=0)
            X_array = np.clip(X_array, lower, upper)

        # Nettoyage des poids
        weights_array = np.asarray(weights, dtype=float)
        weights_array = np.nan_to_num(weights_array, nan=1.0, posinf=1.0, neginf=1.0)
        weights_array = np.where(weights_array <= 0, 1.0, weights_array)

        # --- STANDARDISATION ---
        scaler = StandardScaler()
        if X_array.shape[1] > 0:
            X_scaled = scaler.fit_transform(X_array)
            X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            X_scaled = X_array
            
        # Ajout de la constante (intercept)
        X_with_const = sm.add_constant(X_scaled, has_constant='add')

        # 5. GLM Gamma
        family = sm.families.Gamma(link=sm.families.links.Log())
        model = sm.GLM(y_array, X_with_const, family=family, freq_weights=weights_array)
        result = model.fit(maxiter=self._max_iter, tol=self._tol)
        
        return self._fitted_copy(
            prepared_dataset, 
            _results=result, 
            _fit_columns=fit_cols, 
            _scaler=scaler
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        # 1. DataFrame
        if not self.features:
            X_df = pd.DataFrame(index=range(dataset.size))
        else:
            data = {col: dataset.column_array(col) for col in self.features}
            X_df = pd.DataFrame(data)
            
        # 2. One-Hot Encoding et nettoyage
        X_df = pd.get_dummies(X_df, drop_first=True, dtype=float)
        X_df = X_df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        
        # 3. Alignement des colonnes
        if self._fit_columns is not None:
            X_df = X_df.reindex(columns=self._fit_columns, fill_value=0.0)

        # 4. Standardisation
        X_array = X_df.values
        if self._scaler is not None and X_array.shape[1] > 0:
            X_scaled = self._scaler.transform(X_array)
            X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            X_scaled = X_array

        X_with_const = sm.add_constant(X_scaled, has_constant='add')

        # 5. Prédiction
        preds = self._results.predict(X_with_const)

        # 6. Offset
        log_offset = self._total_log_offset(dataset)
        log_offset = np.nan_to_num(log_offset, nan=0.0, posinf=0.0, neginf=0.0)
        preds = preds * np.exp(log_offset)

        # 7. Ratio
        if self.model_value_ratio:
            preds = preds * dataset.column_array('veh_value')

        return np.maximum(preds, 1e-6)

    def _rep_ok(self) -> bool:
        return (
            super()._rep_ok()
            and _is_real(self._alpha, 0.0)
            and _is_real(self._l1_ratio, 0.0, 1.0)
            and _is_int(self._max_iter, 1)
            and _is_real(self._tol, 0.0, low_open=True)
        )
