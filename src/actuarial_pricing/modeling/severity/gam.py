"""Modèle additif généralisé (GAM) Gamma à B-splines pénalisées pour la sévérité."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, Optional, Self

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.gam.api import BSplines, GLMGam

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, NUMERIC_FEATURES, SeverityModel

from ._design import SeverityDesign, weighted_gamma_deviance

__all__ = ["GAMSeverityModel"]

_GEO_GRANULARITIES: Final[frozenset[str]] = frozenset({"region", "province", "postcode"})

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

class GAMSeverityModel(SeverityModel):
    """Modèle additif généralisé (GAM) Gamma à lien logarithmique et B-splines pénalisées pour la sévérité."""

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
            spline_terms: Variables numériques modélisées par B-splines univariées.
            tensor_terms: Paires de variables numériques lissées conjointement.
            n_splines: Nombre de fonctions de base par spline.
            spline_order: Degré des B-splines (entre 1 et 5).
            smoothing_lambda: Paramètre de pénalisation du lissage (> 0.0).
            geo_granularity: Granularité géographique (`'region'`, `'province'` ou `'postcode'`).
            min_level_claims: Nombre minimal de sinistres pour conserver une modalité.
            winsorize_quantile: Quantile supérieur d'écrêtage de la cible lors de l'ajustement, ou None.
            recalibrate_balance: Recalibre les prédictions pour assurer l'équilibre global en euros si True.
            by_interactions: Interactions optionnelles entre variables lissées et facteurs.
            include_risk_year: Inclut `admi_risk_year` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction hors apprentissage.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Modélise le ratio `severite / veh_value` si True.
            min_severity_floor: Plancher minimal appliqué aux prédictions de sévérité.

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
        self._results: Any = None
        self._has_smoother: bool = False
        self._balance_factor: float = 1.0
        self._diagnostics: Optional[Mapping[str, Any]] = None

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GAMSeverityModel")
        assert self._rep_ok()

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres spécifiques au GAM."""
        return {
            "spline_terms": self._spline_terms,
            "tensor_terms": self._tensor_terms,
            "n_splines": self._n_splines,
            "spline_order": self._spline_order,
            "smoothing_lambda": self._smoothing_lambda,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "winsorize_quantile": self._winsorize_quantile,
            "recalibrate_balance": self._recalibrate_balance,
        }

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GAM Gamma sur les polices sinistrées pondérées par `claim_number`."""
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

        smooth_requested = list(self._spline_terms) + [t for pair in self._tensor_terms for t in pair]
        design = SeverityDesign.learn(
            prepared_dataset,
            self.features,
            effective_years=eff_years,
            include_risk_year=self.include_risk_year,
            reference_year=self.reference_prediction_year,
            weights=weights,
            smooth_features=smooth_requested,
            geo_granularity=self._geo_granularity,
            min_level_claims=self._min_level_claims,
        )

        exog = design.build_parametric(prepared_dataset, effective_years=eff_years)
        x_smooth = design.build_smooth(prepared_dataset)

        family = sm.families.Gamma(link=sm.families.links.Log())
        has_smoother = x_smooth is not None and x_smooth.shape[1] > 0

        if has_smoother:
            assert x_smooth is not None
            n_smooth_cols = x_smooth.shape[1]
            # Réduit le degré et df si une variable a moins de valeurs distinctes que n_splines
            dfs: list[int] = []
            degrees: list[int] = []
            for j in range(n_smooth_cols):
                n_uniq = int(np.unique(x_smooth[:, j]).size)
                deg_j = min(int(self._spline_order), max(1, n_uniq - 2))
                df_j = min(int(self._n_splines), max(deg_j + 1, n_uniq - 1))
                degrees.append(deg_j)
                dfs.append(df_j)
            bs = BSplines(x_smooth, df=dfs, degree=degrees, include_intercept=False)
            gam = GLMGam(
                y_fit,
                exog=exog,
                smoother=bs,
                alpha=[float(self._smoothing_lambda)] * n_smooth_cols,
                family=family,
                freq_weights=weights,
                offset=offset,
            )
            result = gam.fit(maxiter=200)
            raw_preds = np.asarray(result.predict(exog, exog_smooth=x_smooth, offset=offset), dtype=np.float64)
            edf_total = float(np.sum(getattr(result, "edf", np.ones(exog.shape[1]))))
        else:
            glm = sm.GLM(y_fit, exog, family=family, freq_weights=weights, offset=offset)
            result = glm.fit(maxiter=200)
            raw_preds = np.asarray(result.predict(exog, offset=offset), dtype=np.float64)
            edf_total = float(exog.shape[1])

        raw_preds = np.maximum(np.nan_to_num(raw_preds, nan=float(np.mean(y_fit))), 1e-8)

        balance_factor = 1.0
        if self._recalibrate_balance:
            if self.model_value_ratio:
                veh_val = np.asarray(prepared_dataset.column_array("veh_value"), dtype=np.float64)
                balance_factor = float(
                    np.sum(weights * y_raw_target * veh_val)
                    / max(float(np.sum(weights * raw_preds * veh_val)), 1e-12)
                )
            else:
                balance_factor = float(
                    np.sum(weights * y_raw_target) / max(float(np.sum(weights * raw_preds)), 1e-12)
                )

        cal_preds = np.maximum(balance_factor * raw_preds, 1e-8)
        w_sum = float(np.sum(weights))
        dev_total = float(w_sum * weighted_gamma_deviance(y_raw_target, cal_preds, weights))
        mu0_scale = float(np.sum(weights * y_raw_target) / max(float(np.sum(weights * np.exp(np.clip(offset, -30.0, 30.0)))), 1e-12))
        null_dev = float(w_sum * weighted_gamma_deviance(y_raw_target, mu0_scale * np.exp(np.clip(offset, -30.0, 30.0)), weights))
        phi = float(np.sum(weights * ((y_raw_target - cal_preds) / cal_preds) ** 2) / max(w_sum - edf_total, 1.0))

        diagnostics = MappingProxyType(
            {
                "n_obs": prepared_dataset.size(),
                "total_claims": w_sum,
                "edf_total": edf_total,
                "n_smooth_terms": len(design.smooth_specs),
                "smooth_variables": tuple(str(s["variable"]) for s in design.smooth_specs),
                "deviance": dev_total,
                "null_deviance": null_dev,
                "dispersion": max(phi, 1e-8),
                "converged": bool(getattr(result, "converged", True)),
            }
        )

        return self._fitted_copy(
            prepared_dataset,
            _design=design,
            _results=result,
            _has_smoother=has_smoother,
            _balance_factor=balance_factor,
            _diagnostics=diagnostics,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        if self._design is None or self._results is None:
            raise UnfittedModelError("GAMSeverityModel must be fitted before predict()")
        eff_years = self._effective_risk_years(dataset, fitting=False)
        exog = self._design.build_parametric(dataset, effective_years=eff_years)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if self._has_smoother:
            x_smooth = self._design.build_smooth(dataset)
            assert x_smooth is not None
            preds = np.asarray(self._results.predict(exog, exog_smooth=x_smooth, offset=offset), dtype=np.float64)
        else:
            preds = np.asarray(self._results.predict(exog, offset=offset), dtype=np.float64)

        preds = np.nan_to_num(preds, nan=1.0, posinf=1e6, neginf=1e-6) * self._balance_factor
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie les principaux diagnostics statistiques du modèle GAM ajusté.

        Returns:
            Dictionnaire contenant notamment `edf_total`, les déviances, la dispersion et les variables lissées.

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
            grid: Grille de points d'évaluation optionnelle, bornée au support d'apprentissage.
            reference: Valeur de référence pour normaliser la relativité (médiane par défaut).

        Returns:
            DataFrame contenant les colonnes `x`, `severity` et `relativity`.

        Raises:
            UnfittedModelError: Si le modèle n'a pas encore été ajusté.
            KeyError: Si `variable` ne fait pas partie des variables lissées actives.
        """
        if not self._is_fitted or self._design is None:
            raise UnfittedModelError("GAMSeverityModel must be fitted before smooth_effect()")
        smooth_map = {str(s["variable"]): s for s in self._design.smooth_specs}
        if variable not in smooth_map:
            raise KeyError(f"{variable!r} is not an active smooth variable; available: {sorted(smooth_map)}")
        spec = smooth_map[variable]
        pts = (
            np.linspace(float(spec["lo"]), float(spec["hi"]), 40)
            if grid is None
            else np.clip(np.asarray(grid, dtype=np.float64), float(spec["lo"]), float(spec["hi"]))
        )
        ref_val = float(spec["median"]) if reference is None else float(np.clip(reference, float(spec["lo"]), float(spec["hi"])))
        all_pts = np.unique(np.concatenate([pts, [ref_val]]))

        sub = dataset.filter_positive_claims() if int(np.sum(dataset.column_array("claim_number") >= 1)) > 0 else dataset
        eff_years = self._effective_risk_years(sub, fitting=False)
        exog = self._design.build_parametric(sub, effective_years=eff_years)
        base_smooth = self._design.build_smooth(sub)
        assert base_smooth is not None
        col_idx = list(smooth_map).index(variable)

        means: dict[float, float] = {}
        for v in all_pts.tolist():
            xs = base_smooth.copy()
            xs[:, col_idx] = float(v)
            p = np.asarray(self._results.predict(exog, exog_smooth=xs), dtype=np.float64) * self._balance_factor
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
        return (
            _is_int(self._spline_order, 1)
            and self._spline_order <= 5
            and _is_int(self._n_splines, self._spline_order + 1)
            and _is_real(self._smoothing_lambda, 0.0, low_open=True)
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
            and wins_ok
            and isinstance(self._recalibrate_balance, bool)
        )
