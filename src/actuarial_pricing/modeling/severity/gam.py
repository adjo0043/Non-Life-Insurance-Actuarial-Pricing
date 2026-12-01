"""Squelette du modèle GAM Gamma pour la sévérité (coût moyen) des sinistres."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Optional, Self

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.gam.api import GLMGam, BSplines
from sklearn.preprocessing import StandardScaler

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import ActuarialModel, NUMERIC_FEATURES, SeverityModel

__all__ = ["GAMSeverityModel"]


def _is_int(x: object, minimum: int = 1) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


def _freeze_tuple(x: object) -> object:
    if isinstance(x, (str, bytes)) or not isinstance(x, Sequence):
        return x
    return tuple(tuple(e) if isinstance(e, list) else e for e in x)


class GAMSeverityModel(SeverityModel):
    """Modèle additif généralisé (GAM) Gamma à splines pénalisées pour la sévérité."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        spline_terms: Optional[Sequence[str]] = None,
        tensor_terms: Optional[Sequence[tuple[str, str]]] = None,
        n_splines: int = 10,
        spline_order: int = 3,
        smoothing_lambda: float = 1.0,
        by_interactions: Optional[Mapping[str, str]] = None,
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
        self._tensor_terms = () if tensor_terms is None else _freeze_tuple(tensor_terms)
        in_tensor = {f for pair in self._tensor_terms for f in pair} if isinstance(self._tensor_terms, tuple) else set()
        default_splines = tuple(f for f in self._features if f in NUMERIC_FEATURES and f not in in_tensor)
        self._spline_terms = default_splines if spline_terms is None else _freeze_tuple(spline_terms)
        self._n_splines = n_splines
        self._spline_order = spline_order
        self._smoothing_lambda = smoothing_lambda
        self._by_interactions = MappingProxyType(dict(by_interactions or {}))
        
        # Attributs pour l'immuabilité et la prédiction
        self._results = None
        self._fit_columns = None
        self._scaler = None
        self._spline_cols = []
        
        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GAMSeverityModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {"spline_terms": self._spline_terms, "tensor_terms": self._tensor_terms, "n_splines": self._n_splines, "spline_order": self._spline_order, "smoothing_lambda": self._smoothing_lambda}

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        # 1. Récupération des données
        y = self._observed_target(prepared_dataset)
        weights = self._severity_weights(prepared_dataset)
        
        # 2. DataFrame Pandas
        if not self.features:
            X_df = pd.DataFrame(index=range(prepared_dataset.size))
        else:
            data = {col: prepared_dataset.column_array(col) for col in self.features}
            X_df = pd.DataFrame(data)

        X_df = X_df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        
        # 3. Séparation des variables (Splines vs Linéaires/Catégorielles)
        self._spline_cols = [c for c in self._spline_terms if c in X_df.columns]
        other_cols = [c for c in X_df.columns if c not in self._spline_cols]
        
        # One-Hot Encoding pour les autres variables
        if other_cols:
            X_other = pd.get_dummies(X_df[other_cols], drop_first=True, dtype=float)
        else:
            X_other = pd.DataFrame(index=X_df.index)
            
        X_spline = X_df[self._spline_cols]
        
        # Standardisation des variables continues qui ne sont pas lissées
        numeric_others = [c for c in other_cols if c in NUMERIC_FEATURES]
        if numeric_others:
            scaler = StandardScaler()
            X_other[numeric_others] = scaler.fit_transform(X_other[numeric_others])
        else:
            scaler = None

        self._fit_columns = list(X_other.columns)

        # --- NETTOYAGE Y ---
        y_array = np.asarray(y, dtype=float)
        y_array = np.nan_to_num(y_array, nan=1.0, posinf=1.0, neginf=1.0)
        y_array = np.where(y_array <= 0, 1e-6, y_array) 
        
        # Plafonnement (Winsorisation) à 99% pour stabiliser
        cap_y = np.percentile(y_array, 99)
        y_array = np.minimum(y_array, cap_y)
        
        weights_array = np.asarray(weights, dtype=float)
        weights_array = np.nan_to_num(weights_array, nan=1.0, posinf=1.0, neginf=1.0)
        weights_array = np.where(weights_array <= 0, 1.0, weights_array)

        # 4. Création des B-splines (comme vu en cours)
        if self._spline_cols:
            X_spline_arr = X_spline.values
            bs = BSplines(
                X_spline_arr, 
                df=[self._n_splines] * len(self._spline_cols), 
                degree=[self._spline_order] * len(self._spline_cols)
            )
            exog = X_other.values
        else:
            bs = None
            exog = X_other.values

        # Ajout de la constante (intercept)
        exog = sm.add_constant(exog, has_constant='add')

        # 5. Entraînement du GAM (Famille Gamma)
        family = sm.families.Gamma(link=sm.families.links.Log())
        if bs is not None:
            gam = GLMGam(y_array, exog=exog, smoother=bs, family=family, freq_weights=weights_array)
        else:
            gam = sm.GLM(y_array, exog, family=family, freq_weights=weights_array)

        # Application de la pénalité de lissage (smoothing_lambda)
        result = gam.fit(alpha=self._smoothing_lambda)
        
        return self._fitted_copy(
            prepared_dataset, 
            _results=result, 
            _fit_columns=self._fit_columns, 
            _scaler=scaler
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        # 1. Reconstruction du DataFrame
        if not self.features:
            X_df = pd.DataFrame(index=range(dataset.size))
        else:
            data = {col: dataset.column_array(col) for col in self.features}
            X_df = pd.DataFrame(data)

        X_df = X_df.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        
        # 2. Reconstruction des composantes
        X_spline = X_df[self._spline_cols]
        other_cols = [c for c in X_df.columns if c not in self._spline_cols]
        
        if other_cols:
            X_other = pd.get_dummies(X_df[other_cols], drop_first=True, dtype=float)
        else:
            X_other = pd.DataFrame(index=X_df.index)
            
        # 3. Alignement et Standardisation
        if self._fit_columns is not None:
            X_other = X_other.reindex(columns=self._fit_columns, fill_value=0.0)
            
        numeric_others = [c for c in other_cols if c in NUMERIC_FEATURES]
        if self._scaler is not None and numeric_others:
            existing_num = [c for c in numeric_others if c in X_other.columns]
            if existing_num:
                X_other[existing_num] = self._scaler.transform(X_other[existing_num])

        exog = X_other.values
        exog = sm.add_constant(exog, has_constant='add')
        
        # 4. Prédiction
        if self._spline_cols:
            X_spline_arr = X_spline.values
            preds = self._results.predict(exog, exog_smooth=X_spline_arr)
        else:
            preds = self._results.predict(exog)

        # 5. Offset
        log_offset = self._total_log_offset(dataset)
        log_offset = np.nan_to_num(log_offset, nan=0.0, posinf=0.0, neginf=0.0)
        preds = preds * np.exp(log_offset)

        # 6. Ratio
        if self.model_value_ratio:
            preds = preds * dataset.column_array('veh_value')

        return np.maximum(preds, 1e-6)

    def _rep_ok(self) -> bool:
        if not super()._rep_ok():
            return False
        numeric = frozenset(self._features) & NUMERIC_FEATURES
        if not (isinstance(self._spline_terms, tuple) and all(isinstance(t, str) and t in numeric for t in self._spline_terms)):
            return False
        if not isinstance(self._tensor_terms, tuple) or not all(isinstance(p, tuple) and len(p) == 2 and all(isinstance(t, str) and t in numeric for t in p) for p in self._tensor_terms):
            return False
        smoothed = list(self._spline_terms) + [t for pair in self._tensor_terms for t in pair]
        if (numeric and not smoothed) or len(set(smoothed)) != len(smoothed):
            return False
        return _is_int(self._spline_order, 1) and self._spline_order <= 5 and _is_int(self._n_splines, self._spline_order + 1) and _is_real(self._smoothing_lambda, 0.0, low_open=True)
