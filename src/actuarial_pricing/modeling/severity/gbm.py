"""Modèle de gradient boosting (GBM) Gamma / Log-Normal à lien logarithmique pour la sévérité."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Optional, Self

import lightgbm as lgb
import numpy as np
import pandas as pd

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

__all__ = ["GBMSeverityModel", "load_severity_gbm"]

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


class GBMSeverityModel(SeverityModel):
    """Modèle de gradient boosting (LightGBM) Gamma / Log-Normal à lien logarithmique pour la sévérité."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        early_stopping_rounds: Optional[int] = 20,
        validation_fraction: float = 0.1,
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
        """Initialise un modèle GBM de sévérité non ajusté.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            n_estimators: Nombre maximal d'arbres.
            learning_rate: Taux d'apprentissage des arbres.
            max_depth: Profondeur maximale des arbres (-1 : non limitée).
            num_leaves: Nombre maximal de feuilles par arbre.
            min_child_samples: Nombre minimal d'observations par feuille.
            subsample: Fraction d'observations tirée pour chaque arbre (bagging).
            colsample_bytree: Fraction de features tirée pour chaque arbre.
            reg_alpha: Régularisation L1 des feuilles.
            reg_lambda: Régularisation L2 des feuilles.
            early_stopping_rounds: Nombre d'itérations sans amélioration avant arrêt, ou None.
            validation_fraction: Proportion du jeu d'ajustement réservée à l'arrêt anticipé.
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
        self._learning_rate = (
            float(learning_rate)
            if isinstance(learning_rate, int) and not isinstance(learning_rate, bool)
            else learning_rate
        )
        self._max_depth = max_depth
        self._num_leaves = num_leaves
        self._min_child_samples = min_child_samples
        self._subsample = (
            float(subsample)
            if isinstance(subsample, int) and not isinstance(subsample, bool)
            else subsample
        )
        self._colsample_bytree = (
            float(colsample_bytree)
            if isinstance(colsample_bytree, int) and not isinstance(colsample_bytree, bool)
            else colsample_bytree
        )
        self._reg_alpha = (
            float(reg_alpha)
            if isinstance(reg_alpha, int) and not isinstance(reg_alpha, bool)
            else reg_alpha
        )
        self._reg_lambda = (
            float(reg_lambda)
            if isinstance(reg_lambda, int) and not isinstance(reg_lambda, bool)
            else reg_lambda
        )
        self._early_stopping_rounds = early_stopping_rounds
        self._validation_fraction = (
            float(validation_fraction)
            if isinstance(validation_fraction, int) and not isinstance(validation_fraction, bool)
            else validation_fraction
        )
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
        self._booster: Optional[lgb.Booster] = None
        self._balance_factor: float = 1.0
        self._diagnostics: Optional[Mapping[str, Any]] = None

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GBMSeverityModel")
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
        learning_rate: float = 0.05,
        max_depth: int = 5,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        early_stopping_rounds: Optional[int] = 20,
        random_state: int = 42,
    ) -> GBMSeverityModel:
        """Construit un GBM dérivé de la spécification d'un `GammaGLMSeverityModel`.

        Args:
            glm: Modèle GLM de sévérité (ajusté ou non) servant de référence.
            n_estimators: Nombre maximal d'arbres.
            learning_rate: Taux d'apprentissage.
            max_depth: Profondeur maximale des arbres.
            num_leaves: Nombre maximal de feuilles.
            min_child_samples: Nombre minimal d'observations par feuille.
            early_stopping_rounds: Patience de l'arrêt anticipé.
            random_state: Graine aléatoire.

        Returns:
            Instance non ajustée de `GBMSeverityModel`.
        """
        hp = dict(glm.hyperparameters)
        return cls(
            glm.phase,
            glm.features,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            early_stopping_rounds=early_stopping_rounds,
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
        """Renvoie le dictionnaire des hyperparamètres spécifiques au GBM."""
        return {
            "n_estimators": self._n_estimators,
            "learning_rate": self._learning_rate,
            "max_depth": self._max_depth,
            "num_leaves": self._num_leaves,
            "min_child_samples": self._min_child_samples,
            "subsample": self._subsample,
            "colsample_bytree": self._colsample_bytree,
            "reg_alpha": self._reg_alpha,
            "reg_lambda": self._reg_lambda,
            "early_stopping_rounds": self._early_stopping_rounds,
            "validation_fraction": self._validation_fraction,
            "distribution_family": self._distribution_family,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "continuous_forms": dict(self._continuous_forms),
            "winsorize_quantile": self._winsorize_quantile,
            "recalibrate_balance": self._recalibrate_balance,
            "random_state": self._random_state,
        }

    def _build_lgb_params(self) -> dict[str, Any]:
        """Construit le dictionnaire de paramètres LightGBM selon la famille."""
        objective = "gamma" if self._distribution_family == "gamma" else "regression"
        return {
            "objective": objective,
            "learning_rate": self._learning_rate,
            "max_depth": self._max_depth,
            "num_leaves": self._num_leaves,
            "min_child_samples": self._min_child_samples,
            "bagging_fraction": self._subsample,
            "bagging_freq": 1 if self._subsample < 1.0 else 0,
            "feature_fraction": self._colsample_bytree,
            "lambda_l1": self._reg_alpha,
            "lambda_l2": self._reg_lambda,
            "seed": self._random_state,
            "verbose": -1,
        }

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GBM sur les polices sinistrées pondérées par `claim_number`."""
        y_raw_target = np.asarray(self._observed_target(prepared_dataset), dtype=np.float64)
        y_raw_target = np.nan_to_num(y_raw_target, nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64)
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        eff_years = self._effective_risk_years(prepared_dataset, fitting=True)

        # Écrêtage optionnel de la cible (même ordre que GAM : plancher puis plafond)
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

        # Offset absorbé par transformation de cible (invariance d'échelle Gamma)
        y_adj = y_fit * np.exp(-np.clip(offset, -30.0, 30.0))
        if self._distribution_family == "lognormal":
            train_target = np.log(np.maximum(y_adj, 1e-12))
        else:
            train_target = y_adj

        params = self._build_lgb_params()
        n_obs = x_mat.shape[0]
        use_early_stopping = (
            self._early_stopping_rounds is not None
            and self._early_stopping_rounds > 0
            and n_obs >= 20
        )

        if use_early_stopping:
            rng = np.random.default_rng(self._random_state)
            order = rng.permutation(n_obs)
            n_val = max(int(n_obs * self._validation_fraction), 1)
            val_idx, tr_idx = order[:n_val], order[n_val:]
            train_set = lgb.Dataset(
                x_mat[tr_idx],
                label=train_target[tr_idx],
                weight=weights[tr_idx],
                free_raw_data=False,
            )
            valid_set = lgb.Dataset(
                x_mat[val_idx],
                label=train_target[val_idx],
                weight=weights[val_idx],
                reference=train_set,
                free_raw_data=False,
            )
            booster = lgb.train(
                params,
                train_set,
                num_boost_round=self._n_estimators,
                valid_sets=[valid_set],
                callbacks=[lgb.early_stopping(self._early_stopping_rounds, verbose=False)],
            )
        else:
            train_set = lgb.Dataset(
                x_mat,
                label=train_target,
                weight=weights,
                free_raw_data=False,
            )
            booster = lgb.train(params, train_set, num_boost_round=self._n_estimators)

        # Prédiction sur le train pour la calibration en euros
        if self._distribution_family == "lognormal":
            eta_train = booster.predict(x_mat) + np.clip(offset, -30.0, 30.0)
            raw_preds = np.exp(np.clip(eta_train, -30.0, 30.0))
        else:
            raw_preds = booster.predict(x_mat) * np.exp(np.clip(offset, -30.0, 30.0))
        raw_preds = np.maximum(raw_preds, 1e-8)

        # Calibration globale en euros (même logique que GAM)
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

        # Diagnostics (déviance Gamma pondérée après calibration)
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

        df_resid = max(float(n_obs) - float(x_mat.shape[1]), 1.0)

        if self._distribution_family == "lognormal":
            eta_train_full = booster.predict(x_mat) + np.clip(offset, -30.0, 30.0)
            if veh_val is not None:
                log_loc_euro = eta_train_full + np.log(np.maximum(veh_val, 1e-12))
            else:
                log_loc_euro = eta_train_full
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
                "n_trees": int(booster.num_trees()),
                "best_iteration": int(getattr(booster, "best_iteration", 0) or 0),
                "converged": True,
            }
        )

        return self._fitted_copy(
            prepared_dataset,
            _design=design,
            _booster=booster,
            _balance_factor=balance_factor,
            _diagnostics=diagnostics,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        if self._design is None or self._booster is None:
            raise UnfittedModelError("GBMSeverityModel must be fitted before predict()")
        eff_years = self._effective_risk_years(dataset, fitting=False)
        x_mat = self._design.build_parametric(dataset, effective_years=eff_years)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if self._distribution_family == "lognormal":
            preds = np.exp(np.clip(self._booster.predict(x_mat) + offset, -30.0, 30.0))
        else:
            preds = self._booster.predict(x_mat) * np.exp(np.clip(offset, -30.0, 30.0))
        preds = np.maximum(preds, 1e-8) * self._balance_factor
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        """Retourne l'importance des features du booster LightGBM.

        Args:
            importance_type: Type d'importance LightGBM (`'gain'` ou `'split'`).

        Returns:
            DataFrame trié par importance décroissante avec colonnes `feature` et `importance`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        if not self._is_fitted or self._booster is None or self._design is None:
            raise UnfittedModelError("GBMSeverityModel must be fitted before feature_importance()")
        imp = self._booster.feature_importance(importance_type=importance_type)
        return (
            pd.DataFrame({"feature": list(self._design.column_names), "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie un résumé statistique du modèle GBM ajusté.

        Returns:
            Dictionnaire contenant la distribution, les effectifs, les déviances,
            la dispersion, la log-vraisemblance et les informations sur le booster.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        if not self._is_fitted or self._diagnostics is None:
            raise UnfittedModelError("GBMSeverityModel must be fitted before diagnostics_summary()")
        return dict(self._diagnostics)

    def to_json(self, path: str | Path, **extra: Any) -> None:
        """Sauvegarde la configuration du modèle GBM de sévérité au format JSON.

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
        """Vérifie l'invariant de représentation et la validité des hyperparamètres du GBM."""
        wins_ok = self._winsorize_quantile is None or _is_real(self._winsorize_quantile, 0.5, 1.0, low_open=True)
        forms_ok = isinstance(self._continuous_forms, MappingProxyType) and all(
            isinstance(k, str) and v in _CONTINUOUS_FORMS for k, v in self._continuous_forms.items()
        )
        es_ok = self._early_stopping_rounds is None or _is_int(self._early_stopping_rounds, 1)
        return (
            super()._rep_ok()
            and _is_int(self._n_estimators, 1)
            and _is_real(self._learning_rate, 0.0, 1.0, low_open=True)
            and (self._max_depth == -1 or _is_int(self._max_depth, 1))
            and _is_int(self._num_leaves, 2)
            and _is_int(self._min_child_samples, 1)
            and _is_real(self._subsample, 0.0, 1.0, low_open=True)
            and _is_real(self._colsample_bytree, 0.0, 1.0, low_open=True)
            and _is_real(self._reg_alpha, 0.0)
            and _is_real(self._reg_lambda, 0.0)
            and es_ok
            and _is_real(self._validation_fraction, 0.0, 1.0, low_open=True)
            and self._distribution_family in _DISTRIBUTIONS
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
            and forms_ok
            and wins_ok
            and isinstance(self._recalibrate_balance, bool)
            and _is_int(self._random_state, 0)
        )


def load_severity_gbm(path: str | Path) -> GBMSeverityModel:
    """Reconstruit un `GBMSeverityModel` non ajusté depuis un fichier JSON.

    Args:
        path: Chemin du fichier JSON généré par `to_json`.

    Returns:
        Instance non ajustée de `GBMSeverityModel`.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hp = dict(data.get("hyperparameters", {}))
    return GBMSeverityModel(
        ModelingPhase[data["phase"]],
        data["features"],
        include_risk_year=bool(data.get("include_risk_year", True)),
        reference_prediction_year=int(data.get("reference_prediction_year", 2024)),
        model_value_ratio=bool(data.get("model_value_ratio", False)),
        min_severity_floor=float(data.get("min_severity_floor", 0.0)),
        **hp,
    )
