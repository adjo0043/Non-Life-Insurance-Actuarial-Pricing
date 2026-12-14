"""Modèle de gradient boosting (GBM) Gamma à lien logarithmique pour la sévérité."""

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

from ._design import SeverityDesign, weighted_gamma_deviance

if TYPE_CHECKING:
    from .glm import GammaGLMSeverityModel

__all__ = ["GBMSeverityModel", "load_severity_gbm"]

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
    """Modèle de gradient boosting Gamma à lien logarithmique pour la sévérité."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        max_iter: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
        l2_regularization: float = 0.0,
        early_stopping: bool = True,
        validation_fraction: float = 0.1,
        n_iter_no_change: int = 10,
        tol: float = 1e-6,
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
        """Initialise un modèle GBM Gamma de sévérité non ajusté.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            max_iter: Nombre maximal d'itérations (arbres).
            learning_rate: Taux d'apprentissage des arbres.
            max_depth: Profondeur maximale des arbres (-1 : non limitée).
            max_leaf_nodes: Nombre maximal de feuilles par arbre.
            min_samples_leaf: Nombre minimal d'observations par feuille.
            l2_regularization: Régularisation L2 des feuilles.
            early_stopping: Arrêt anticipé sur fraction de validation si True.
            validation_fraction: Proportion du jeu d'ajustement réservée à l'arrêt anticipé.
            n_iter_no_change: Nombre d'itérations sans amélioration avant arrêt.
            tol: Tolérance de convergence pour l'arrêt anticipé.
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
        self._max_iter = max_iter
        self._learning_rate = (
            float(learning_rate)
            if isinstance(learning_rate, int) and not isinstance(learning_rate, bool)
            else learning_rate
        )
        self._max_depth = max_depth
        self._max_leaf_nodes = max_leaf_nodes
        self._min_samples_leaf = min_samples_leaf
        self._l2_regularization = (
            float(l2_regularization)
            if isinstance(l2_regularization, int) and not isinstance(l2_regularization, bool)
            else l2_regularization
        )
        self._early_stopping = early_stopping
        self._validation_fraction = (
            float(validation_fraction)
            if isinstance(validation_fraction, int) and not isinstance(validation_fraction, bool)
            else validation_fraction
        )
        self._n_iter_no_change = n_iter_no_change
        self._tol = float(tol) if isinstance(tol, int) and not isinstance(tol, bool) else tol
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
        self._n_obs: int = 0
        self._total_claims: float = 0.0
        self._diagnostics: Optional[Mapping[str, Any]] = None

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GBMSeverityModel")
        assert self._rep_ok()

    @classmethod
    def from_glm(
        cls,
        glm: GammaGLMSeverityModel,
        *,
        max_iter: int = 200,
        learning_rate: float = 0.05,
        max_depth: int = -1,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 20,
        random_state: int = 42,
    ) -> GBMSeverityModel:
        """Construit un GBM Gamma dérivé de la spécification d'un `GammaGLMSeverityModel`.

        Args:
            glm: Modèle GLM de sévérité (ajusté ou non) servant de référence.
            max_iter: Nombre maximal d'itérations.
            learning_rate: Taux d'apprentissage.
            max_depth: Profondeur maximale des arbres.
            max_leaf_nodes: Nombre maximal de feuilles par arbre.
            min_samples_leaf: Nombre minimal d'observations par feuille.
            random_state: Graine aléatoire.

        Returns:
            Instance non ajustée de `GBMSeverityModel`.
        """
        hp = dict(glm.hyperparameters)
        return cls(
            glm.phase,
            glm.features,
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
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
            "max_iter": self._max_iter,
            "learning_rate": self._learning_rate,
            "max_depth": self._max_depth,
            "max_leaf_nodes": self._max_leaf_nodes,
            "min_samples_leaf": self._min_samples_leaf,
            "l2_regularization": self._l2_regularization,
            "early_stopping": self._early_stopping,
            "validation_fraction": self._validation_fraction,
            "n_iter_no_change": self._n_iter_no_change,
            "tol": self._tol,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "continuous_forms": dict(self._continuous_forms),
            "winsorize_quantile": self._winsorize_quantile,
            "recalibrate_balance": self._recalibrate_balance,
            "random_state": self._random_state,
        }

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GBM Gamma sur les polices sinistrées pondérées par `claim_number`."""
        y_raw_target = np.asarray(self._observed_target(prepared_dataset), dtype=np.float64)
        weights = np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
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
        )
        x_mat = design.build_parametric(prepared_dataset, effective_years=eff_years)

        # Transformation pour absorber l'offset : on ajuste sur y / exp(offset).
        # La déviance Gamma est invariante d'échelle, donc minimiser D(y_adj, mu_adj)
        # revient à minimiser D(y, mu_adj * exp(offset)).
        y_adj = np.maximum(y_fit, 1e-8) * np.exp(-offset)

        params: dict[str, Any] = {
            "objective": "gamma",
            "learning_rate": self._learning_rate,
            "max_depth": self._max_depth,
            "num_leaves": self._max_leaf_nodes,
            "min_child_samples": self._min_samples_leaf,
            "reg_lambda": self._l2_regularization,
            "random_state": self._random_state,
            "verbose": -1,
        }

        n_obs = x_mat.shape[0]
        if self._early_stopping and n_obs >= 10:
            rng = np.random.default_rng(self._random_state)
            order = rng.permutation(n_obs)
            n_val = max(int(n_obs * self._validation_fraction), 1)
            val_idx, tr_idx = order[:n_val], order[n_val:]
            train_data = lgb.Dataset(
                x_mat[tr_idx],
                label=y_adj[tr_idx],
                weight=weights[tr_idx],
                free_raw_data=False,
            )
            valid_data = lgb.Dataset(
                x_mat[val_idx],
                label=y_adj[val_idx],
                weight=weights[val_idx],
                reference=train_data,
                free_raw_data=False,
            )
            callbacks = [lgb.early_stopping(self._n_iter_no_change, verbose=False)]
            booster = lgb.train(
                params,
                train_data,
                num_boost_round=self._max_iter,
                valid_sets=[valid_data],
                callbacks=callbacks,
            )
        else:
            train_data = lgb.Dataset(
                x_mat,
                label=y_adj,
                weight=weights,
                free_raw_data=False,
            )
            booster = lgb.train(params, train_data, num_boost_round=self._max_iter)

        # Prédiction : LightGBM retourne mu_adj = exp(Xb), on remet l'offset
        mu_adj_in = np.maximum(booster.predict(x_mat), 1e-8)
        raw_preds = mu_adj_in * np.exp(np.clip(offset, -30.0, 30.0))
        raw_preds = np.maximum(raw_preds, 1e-8)

        # Calibration globale en euros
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

        cal_preds = np.maximum(balance_factor * raw_preds, 1e-8)
        cal_eval = cal_preds * veh_val if veh_val is not None else cal_preds
        w_sum = float(np.sum(weights))
        dev_total = float(w_sum * weighted_gamma_deviance(obs_euro, cal_eval, weights))
        scale_null = np.exp(np.clip(offset, -30.0, 30.0))
        if veh_val is not None:
            scale_null = scale_null * veh_val
        mu0_scale = float(np.sum(weights * obs_euro) / max(float(np.sum(weights * scale_null)), 1e-12))
        null_dev = float(
            w_sum * weighted_gamma_deviance(obs_euro, np.maximum(mu0_scale * scale_null, 1e-12), weights)
        )
        df_resid = max(float(n_obs) - float(x_mat.shape[1]), 1.0)
        phi = max(float(np.sum(weights * ((obs_euro - cal_eval) / cal_eval) ** 2) / df_resid), 1e-8)

        diagnostics = MappingProxyType(
            {
                "distribution": "gamma",
                "n_obs": int(n_obs),
                "total_claims": w_sum,
                "n_params": int(x_mat.shape[1]),
                "deviance": dev_total,
                "null_deviance": null_dev,
                "dispersion": phi,
                "balance_factor": balance_factor,
                "best_iteration": int(getattr(booster, "best_iteration", 0) or 0),
                "n_trees": int(booster.num_trees()),
            }
        )

        return self._fitted_copy(
            prepared_dataset,
            _design=design,
            _booster=booster,
            _balance_factor=balance_factor,
            _n_obs=int(n_obs),
            _total_claims=w_sum,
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
        mu_adj = np.maximum(self._booster.predict(x_mat), 1e-8)
        preds = mu_adj * np.exp(np.clip(offset, -30.0, 30.0)) * self._balance_factor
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
            Dictionnaire contenant la distribution, les effectifs, les déviances, la dispersion
            et les informations sur le booster.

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
        return (
            super()._rep_ok()
            and _is_int(self._max_iter, 1)
            and _is_real(self._learning_rate, 0.0, 1.0, low_open=True)
            and (self._max_depth == -1 or _is_int(self._max_depth, 1))
            and _is_int(self._max_leaf_nodes, 2)
            and _is_int(self._min_samples_leaf, 1)
            and _is_real(self._l2_regularization, 0.0)
            and isinstance(self._early_stopping, bool)
            and _is_real(self._validation_fraction, 0.0, 1.0, low_open=True)
            and _is_int(self._n_iter_no_change, 1)
            and _is_real(self._tol, 0.0, low_open=True)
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
