"""Modèle Random Forest sur log-sévérité avec calibration en euros (Gamma / Log-Normal)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Optional, Self, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

from ._design import (
    SeverityDesign,
    profile_gamma_dispersion,
    severity_log_likelihood,
    weighted_gamma_deviance,
)

if TYPE_CHECKING:
    from .glm import GammaGLMSeverityModel

__all__ = ["RandomForestSeverityModel", "load_severity_rf"]

_DISTRIBUTIONS: Final[frozenset[str]] = frozenset({"gamma", "lognormal"})
_GEO_GRANULARITIES: Final[frozenset[str]] = frozenset({"region", "province", "postcode"})
_CONTINUOUS_FORMS: Final[frozenset[str]] = frozenset({"lin", "log", "quad"})
_MAX_FEATURES_STR: Final[frozenset[str]] = frozenset({"sqrt", "log2", "auto"})


def _is_int(x: object, minimum: int = 1) -> bool:
    """Vérifie que `x` est un entier (hors booléen) supérieur ou égal à `minimum`."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    """Vérifie que `x` est un réel fini compris dans l'intervalle spécifié."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


class RandomForestSeverityModel(SeverityModel):
    """Random Forest sur log-sévérité avec calibration en euros (Gamma / Log-Normal).

    Notes:
        scikit-learn ne propose pas de critère de perte Gamma pour les forêts aléatoires.
        Le modèle ajuste donc un `RandomForestRegressor` sur la cible transformée
        `log(y / exp(offset))` avec la perte quadratique native (MSE), puis prédit
        `exp(ŷ) * exp(offset)`. Cette transformation correspond exactement au maximum
        de vraisemblance d'une loi Log-Normale ; pour la famille Gamma, c'est une
        approximation cohérente avec le lien logarithmique, dont le biais est corrigé
        par la calibration globale en euros (`balance_factor`).
    """

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 10,
        min_samples_split: int = 2,
        max_features: Union[str, float] = "sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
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
        random_state: int = 42,
    ) -> None:
        """Initialise un modèle Random Forest de sévérité non ajusté.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            n_estimators: Nombre d'arbres de la forêt.
            max_depth: Profondeur maximale des arbres, ou None (non limitée).
            min_samples_leaf: Nombre minimal d'observations par feuille.
            min_samples_split: Nombre minimal d'observations pour tenter un split.
            max_features: Nombre de features candidates par split (`'sqrt'`, `'log2'`
                ou fraction dans (0, 1]).
            bootstrap: Utilise un échantillonnage bootstrap par arbre si True.
            oob_score: Calcule le score out-of-bag si True (requiert `bootstrap=True`).
            distribution_family: Famille de distribution (`'gamma'` ou `'lognormal'`).
            geo_granularity: Granularité géographique (`'region'`, `'province'` ou `'postcode'`).
            min_level_claims: Nombre minimal de sinistres pour conserver une modalité.
            continuous_forms: Transformation par variable continue (`'lin'`, `'log'` ou `'quad'`).
            winsorize_quantile: Quantile supérieur d'écrêtage de la cible, ou None.
            recalibrate_balance: Recalibre les prédictions pour assurer l'équilibre global en euros si True.
            include_risk_year: Inclut `admi_risk_year` comme contrôle temporel si True.
            reference_prediction_year: Année de référence utilisée en prédiction hors apprentissage.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Modélise le ratio `severite / veh_value` si True.
            min_severity_floor: Plancher minimal appliqué aux prédictions de sévérité.
            random_state: Graine aléatoire pour la reproductibilité.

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
        self._n_estimators = n_estimators
        self._max_depth = max_depth
        self._min_samples_leaf = min_samples_leaf
        self._min_samples_split = min_samples_split
        self._max_features = max_features
        self._bootstrap = bootstrap
        self._oob_score = oob_score
        self._distribution_family = distribution_family
        self._geo_granularity = geo_granularity
        self._min_level_claims = (
            float(min_level_claims)
            if isinstance(min_level_claims, int) and not isinstance(min_level_claims, bool)
            else min_level_claims
        )
        self._continuous_forms = MappingProxyType(dict(continuous_forms or {}))
        self._winsorize_quantile = winsorize_quantile
        self._recalibrate_balance = recalibrate_balance
        self._random_state = random_state

        # Attributs renseignés uniquement via _fitted_copy pour préserver l'immuabilité
        self._design: Optional[SeverityDesign] = None
        self._model: Optional[RandomForestRegressor] = None
        self._balance_factor: float = 1.0
        self._diagnostics: Optional[Mapping[str, Any]] = None

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for RandomForestSeverityModel")
        assert self._rep_ok()

    @property
    def distribution_family(self) -> str:
        """Famille de distribution modélisée (`'gamma'` ou `'lognormal'`)."""
        return self._distribution_family

    @property
    def geo_granularity(self) -> str:
        """Granularité géographique appliquée à `geo_postcode_2digits`."""
        return self._geo_granularity

    @classmethod
    def from_glm(
        cls,
        glm: GammaGLMSeverityModel,
        *,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 10,
        min_samples_split: int = 2,
        max_features: Union[str, float] = "sqrt",
        random_state: int = 42,
    ) -> RandomForestSeverityModel:
        """Construit un Random Forest dérivé de la spécification d'un `GammaGLMSeverityModel`.

        Args:
            glm: Modèle GLM de sévérité (ajusté ou non) servant de référence.
            n_estimators: Nombre d'arbres.
            max_depth: Profondeur maximale des arbres.
            min_samples_leaf: Nombre minimal d'observations par feuille.
            min_samples_split: Nombre minimal d'observations pour tenter un split.
            max_features: Nombre de features candidates par split.
            random_state: Graine aléatoire.

        Returns:
            Instance non ajustée de `RandomForestSeverityModel`.
        """
        hp = dict(glm.hyperparameters)
        return cls(
            glm.phase,
            glm.features,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            min_samples_split=min_samples_split,
            max_features=max_features,
            random_state=random_state,
            distribution_family=str(hp.get("distribution_family", "gamma")),  # type: ignore[arg-type]
            geo_granularity=str(hp.get("geo_granularity", "region")),  # type: ignore[arg-type]
            min_level_claims=float(hp.get("min_level_claims", 10.0)),
            continuous_forms=dict(hp.get("continuous_forms", {})),
            winsorize_quantile=hp.get("winsorize_quantile"),
            recalibrate_balance=bool(hp.get("recalibrate_balance", True)),
            include_risk_year=glm.include_risk_year,
            reference_prediction_year=glm.reference_prediction_year,
            base_model=glm.base_model,
            model_value_ratio=glm.model_value_ratio,
            min_severity_floor=glm.min_severity_floor,
        )

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le dictionnaire des hyperparamètres spécifiques au Random Forest."""
        return {
            "n_estimators": self._n_estimators,
            "max_depth": self._max_depth,
            "min_samples_leaf": self._min_samples_leaf,
            "min_samples_split": self._min_samples_split,
            "max_features": self._max_features,
            "bootstrap": self._bootstrap,
            "oob_score": self._oob_score,
            "distribution_family": self._distribution_family,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "continuous_forms": dict(self._continuous_forms),
            "winsorize_quantile": self._winsorize_quantile,
            "recalibrate_balance": self._recalibrate_balance,
            "random_state": self._random_state,
        }

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le Random Forest sur log-sévérité et calibre en euros."""
        y_raw_target = np.asarray(self._observed_target(prepared_dataset), dtype=np.float64)
        y_raw_target = np.nan_to_num(y_raw_target, nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64)
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        if float(np.sum(weights)) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit RandomForestSeverityModel")
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        eff_years = self._effective_risk_years(prepared_dataset, fitting=True)

        # Écrêtage optionnel (même ordre que GAM/GBM/NN : plancher puis plafond)
        y_fit = np.maximum(y_raw_target, 1e-8)
        if self._winsorize_quantile is not None:
            cap = float(np.quantile(y_fit, self._winsorize_quantile))
            y_fit = np.minimum(y_fit, cap)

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
        )
        x_mat = design.build_parametric(prepared_dataset, effective_years=eff_years)

        # Absorption de l'offset : on ajuste sur y_adj = y / exp(offset)
        y_adj = y_fit * np.exp(-np.clip(offset, -30.0, 30.0))

        # Cible log (RF sur MSE dans l'espace log)
        train_target = np.log(np.maximum(y_adj, 1e-12))

        rf = RandomForestRegressor(
            n_estimators=self._n_estimators,
            max_depth=self._max_depth,
            min_samples_leaf=self._min_samples_leaf,
            min_samples_split=self._min_samples_split,
            max_features=self._max_features,
            bootstrap=self._bootstrap,
            oob_score=self._oob_score,
            random_state=self._random_state,
            n_jobs=-1,
        )
        rf.fit(x_mat, train_target, sample_weight=weights)

        # Prédiction sur le train : mu = exp(ŷ_log + offset)
        eta_train = np.clip(rf.predict(x_mat), -30.0, 30.0)
        raw_preds = np.exp(eta_train + np.clip(offset, -30.0, 30.0))
        raw_preds = np.maximum(raw_preds, 1e-8)

        # Calibration globale en euros (identique GAM/GBM/NN)
        balance_factor = 1.0
        veh_val = (
            np.asarray(prepared_dataset.column_array("veh_value"), dtype=np.float64)
            if self.model_value_ratio
            else None
        )
        obs_euro = y_raw_target * veh_val if veh_val is not None else y_raw_target
        pred_euro = raw_preds * veh_val if veh_val is not None else raw_preds
        if self._recalibrate_balance:
            balance_factor = float(
                np.sum(weights * obs_euro) / max(float(np.sum(weights * pred_euro)), 1e-12)
            )

        # Diagnostics (mêmes clés que GAM/GBM/NN)
        cal_preds = np.maximum(balance_factor * raw_preds, 1e-8)
        eval_preds = cal_preds * veh_val if veh_val is not None else cal_preds
        w_sum = float(np.sum(weights))
        dev_total = float(w_sum * weighted_gamma_deviance(obs_euro, eval_preds, weights))

        scale_null = np.exp(np.clip(offset, -30.0, 30.0))
        if veh_val is not None:
            scale_null = scale_null * veh_val
        mu0_scale = float(np.sum(weights * obs_euro) / max(float(np.sum(weights * scale_null)), 1e-12))
        null_preds = np.maximum(mu0_scale * scale_null, 1e-12)
        null_dev = float(w_sum * weighted_gamma_deviance(obs_euro, null_preds, weights))

        n_obs = x_mat.shape[0]
        df_resid = max(float(n_obs) - float(x_mat.shape[1]), 1.0)

        if self._distribution_family == "lognormal":
            if veh_val is not None:
                log_loc_euro = eta_train + np.clip(offset, -30.0, 30.0) + np.log(np.maximum(veh_val, 1e-12))
            else:
                log_loc_euro = eta_train + np.clip(offset, -30.0, 30.0)
            resid_log = np.log(np.maximum(obs_euro, 1e-12)) - log_loc_euro
            phi = max(float(np.sum(weights * resid_log * resid_log) / df_resid), 1e-8)
            ll = severity_log_likelihood(
                obs_euro,
                eval_preds,
                weights,
                phi,
                distribution="lognormal",
                log_location=log_loc_euro,
            )
        else:
            phi = max(
                float(np.sum(weights * ((obs_euro - eval_preds) / eval_preds) ** 2) / df_resid),
                1e-8,
            )
            phi_mle = profile_gamma_dispersion(obs_euro, eval_preds, weights)
            ll = severity_log_likelihood(obs_euro, eval_preds, weights, phi_mle, distribution="gamma")

        oob_value = float(getattr(rf, "oob_score_", float("nan"))) if self._oob_score and self._bootstrap else float("nan")

        diagnostics = MappingProxyType(
            {
                "distribution": self._distribution_family,
                "n_obs": int(n_obs),
                "total_claims": w_sum,
                "n_params": int(x_mat.shape[1]),
                "deviance": dev_total,
                "null_deviance": null_dev,
                "dispersion": phi,
                "log_likelihood": float(ll),
                "balance_factor": balance_factor,
                "n_estimators": int(self._n_estimators),
                "oob_score": oob_value,
                "converged": True,
            }
        )

        return self._fitted_copy(
            prepared_dataset,
            _design=design,
            _model=rf,
            _balance_factor=balance_factor,
            _diagnostics=diagnostics,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        if self._design is None or self._model is None:
            raise UnfittedModelError("RandomForestSeverityModel must be fitted before predict()")
        eff_years = self._effective_risk_years(dataset, fitting=False)
        x_mat = self._design.build_parametric(dataset, effective_years=eff_years)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        eta = np.clip(self._model.predict(x_mat), -30.0, 30.0)
        preds = np.exp(eta + np.clip(offset, -30.0, 30.0)) * self._balance_factor
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def feature_importance(self) -> pd.DataFrame:
        """Retourne l'importance des features du Random Forest.

        Returns:
            DataFrame trié par importance décroissante avec colonnes `feature` et `importance`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        if not self._is_fitted or self._model is None or self._design is None:
            raise UnfittedModelError("RandomForestSeverityModel must be fitted before feature_importance()")
        return (
            pd.DataFrame(
                {"feature": list(self._design.column_names), "importance": self._model.feature_importances_}
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie un résumé statistique du modèle Random Forest ajusté.

        Returns:
            Dictionnaire contenant la distribution, les effectifs, les déviances,
            la dispersion, la log-vraisemblance et les informations sur la forêt.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        if not self._is_fitted or self._diagnostics is None:
            raise UnfittedModelError("RandomForestSeverityModel must be fitted before diagnostics_summary()")
        return dict(self._diagnostics)

    def to_json(self, path: str | Path, **extra: Any) -> None:
        """Sauvegarde la configuration du modèle Random Forest de sévérité au format JSON.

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
        """Vérifie l'invariant de représentation et la validité des hyperparamètres du RF."""
        wins_ok = self._winsorize_quantile is None or _is_real(self._winsorize_quantile, 0.5, 1.0, low_open=True)
        forms_ok = isinstance(self._continuous_forms, MappingProxyType) and all(
            isinstance(k, str) and v in _CONTINUOUS_FORMS for k, v in self._continuous_forms.items()
        )
        mf_ok = (
            (isinstance(self._max_features, str) and self._max_features in _MAX_FEATURES_STR)
            or (isinstance(self._max_features, float) and _is_real(self._max_features, 0.0, 1.0, low_open=True))
            or (isinstance(self._max_features, int) and not isinstance(self._max_features, bool) and self._max_features >= 1)
        )
        bootstrap_ok = isinstance(self._bootstrap, bool)
        oob_ok = isinstance(self._oob_score, bool) and (not self._oob_score or self._bootstrap)
        return (
            super()._rep_ok()
            and _is_int(self._n_estimators, 1)
            and (self._max_depth is None or _is_int(self._max_depth, 1))
            and _is_int(self._min_samples_leaf, 1)
            and _is_int(self._min_samples_split, 2)
            and mf_ok
            and bootstrap_ok
            and oob_ok
            and self._distribution_family in _DISTRIBUTIONS
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
            and forms_ok
            and wins_ok
            and isinstance(self._recalibrate_balance, bool)
            and _is_int(self._random_state, 0)
        )


def load_severity_rf(path: str | Path) -> RandomForestSeverityModel:
    """Reconstruit un `RandomForestSeverityModel` non ajusté depuis un fichier JSON.

    Args:
        path: Chemin du fichier JSON généré par `to_json`.

    Returns:
        Instance non ajustée de `RandomForestSeverityModel`.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hp = dict(data.get("hyperparameters", {}))
    return RandomForestSeverityModel(
        ModelingPhase[data["phase"]],
        data["features"],
        include_risk_year=bool(data.get("include_risk_year", True)),
        reference_prediction_year=int(data.get("reference_prediction_year", 2024)),
        model_value_ratio=bool(data.get("model_value_ratio", False)),
        min_severity_floor=float(data.get("min_severity_floor", 0.0)),
        **hp,
    )
