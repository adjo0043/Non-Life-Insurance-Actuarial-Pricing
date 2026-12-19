"""Modèle de gradient boosting (LightGBM) Gamma / Log-Normal pour la sévérité."""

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
    profile_gamma_dispersion,
    severity_log_likelihood,
    weighted_gamma_deviance,
)
from ._tree_features import TreeFeatureLearner

if TYPE_CHECKING:
    from .glm import GammaGLMSeverityModel

__all__ = ["GBMSeverityModel", "load_severity_gbm"]

_DISTRIBUTIONS: Final[frozenset[str]] = frozenset({"gamma", "lognormal"})
_GEO_GRANULARITIES: Final[frozenset[str]] = frozenset({"region", "province", "postcode"})
_CONTINUOUS_FORMS: Final[frozenset[str]] = frozenset({"lin", "log", "quad"})


def _is_int(x: object, minimum: int = 1) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


def _count_leaves(booster: lgb.Booster) -> int:
    """Compte le nombre total de feuilles du booster."""
    try:
        dump = booster.dump_model()
        return int(sum(int(t.get("num_leaves", 0)) for t in dump.get("tree_info", [])))
    except Exception:
        return 0


class GBMSeverityModel(SeverityModel):
    """GBM Gamma / Log-Normal à lien logarithmique pour la sévérité."""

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
        min_sum_hessian_in_leaf: float = 1e-3,
        max_delta_step: float = 1.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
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
        self._learning_rate = float(learning_rate) if isinstance(learning_rate, int) and not isinstance(learning_rate, bool) else learning_rate
        self._max_depth = max_depth
        self._num_leaves = num_leaves
        self._min_child_samples = min_child_samples
        self._min_sum_hessian_in_leaf = float(min_sum_hessian_in_leaf)
        self._max_delta_step = float(max_delta_step)
        self._subsample = float(subsample) if isinstance(subsample, int) and not isinstance(subsample, bool) else subsample
        self._colsample_bytree = float(colsample_bytree) if isinstance(colsample_bytree, int) and not isinstance(colsample_bytree, bool) else colsample_bytree
        self._reg_alpha = float(reg_alpha) if isinstance(reg_alpha, int) and not isinstance(reg_alpha, bool) else reg_alpha
        self._reg_lambda = float(reg_lambda) if isinstance(reg_lambda, int) and not isinstance(reg_lambda, bool) else reg_lambda
        self._early_stopping_rounds = early_stopping_rounds
        self._validation_fraction = float(validation_fraction) if isinstance(validation_fraction, int) and not isinstance(validation_fraction, bool) else validation_fraction
        self._distribution_family = distribution_family
        self._geo_granularity = geo_granularity
        self._min_level_claims = float(min_level_claims) if isinstance(min_level_claims, int) and not isinstance(min_level_claims, bool) else min_level_claims
        self._continuous_forms = MappingProxyType(dict(continuous_forms or {}))
        self._winsorize_quantile = winsorize_quantile
        self._recalibrate_balance = recalibrate_balance
        self._random_state = random_state

        self._learner: Optional[TreeFeatureLearner] = None
        self._booster: Optional[lgb.Booster] = None
        self._balance_factor: float = 1.0
        self._smearing_factor: float = 1.0
        self._diagnostics: Optional[Mapping[str, Any]] = None
        self._n_params: Optional[int] = None

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for GBMSeverityModel")
        assert self._rep_ok()

    @property
    def distribution_family(self) -> str:
        return self._distribution_family

    @property
    def geo_granularity(self) -> str:
        return self._geo_granularity

    @property
    def n_params(self) -> Optional[int]:
        return self._n_params

    @classmethod
    def from_glm(cls, glm: "GammaGLMSeverityModel", **kwargs: Any) -> "GBMSeverityModel":
        hp = dict(glm.hyperparameters)
        return cls(
            glm.phase,
            glm.features,
            distribution_family=str(hp.get("distribution_family", "gamma")),
            geo_granularity=str(hp.get("geo_granularity", "region")),
            min_level_claims=float(hp.get("min_level_claims", 10.0)),
            continuous_forms=dict(hp.get("continuous_forms", {})),
            winsorize_quantile=hp.get("winsorize_quantile"),
            recalibrate_balance=bool(hp.get("recalibrate_balance", True)),
            include_risk_year=glm.include_risk_year,
            reference_prediction_year=glm.reference_prediction_year,
            base_model=glm.base_model,
            model_value_ratio=glm.model_value_ratio,
            min_severity_floor=glm.min_severity_floor,
            **kwargs,
        )

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {
            "n_estimators": self._n_estimators,
            "learning_rate": self._learning_rate,
            "max_depth": self._max_depth,
            "num_leaves": self._num_leaves,
            "min_child_samples": self._min_child_samples,
            "min_sum_hessian_in_leaf": self._min_sum_hessian_in_leaf,
            "max_delta_step": self._max_delta_step,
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

    def _lgb_params(self) -> dict[str, Any]:
        objective = "gamma" if self._distribution_family == "gamma" else "regression"
        return {
            "objective": objective,
            "learning_rate": self._learning_rate,
            "max_depth": self._max_depth,
            "num_leaves": self._num_leaves,
            "min_child_samples": self._min_child_samples,
            "min_sum_hessian_in_leaf": self._min_sum_hessian_in_leaf,
            "max_delta_step": self._max_delta_step,
            "bagging_fraction": self._subsample,
            "bagging_freq": 1 if self._subsample < 1.0 else 0,
            "feature_fraction": self._colsample_bytree,
            "lambda_l1": self._reg_alpha,
            "lambda_l2": self._reg_lambda,
            "seed": self._random_state,
            "verbose": -1,
        }

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        y_raw = np.nan_to_num(np.asarray(self._observed_target(prepared_dataset), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.nan_to_num(np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if float(np.sum(weights)) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit GBMSeverityModel")
        offset = np.nan_to_num(np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        y_fit = np.maximum(y_raw, 1e-8)
        if self._winsorize_quantile is not None:
            y_fit = np.minimum(y_fit, float(np.quantile(y_fit, self._winsorize_quantile)))

        learner = TreeFeatureLearner(
            features=self.features,
            include_risk_year=self.include_risk_year,
            reference_year=self.reference_prediction_year,
            geo_granularity=self._geo_granularity,
            min_level_claims=self._min_level_claims,
            continuous_forms=dict(self._continuous_forms),
            backend="lightgbm",
            allow_nan=True,
        ).fit(prepared_dataset, weights)
        X_df = learner.transform(prepared_dataset)

        y_adj = y_fit * np.exp(-np.clip(offset, -30.0, 30.0))
        label = np.log(np.maximum(y_adj, 1e-12)) if self._distribution_family == "lognormal" else y_adj
        params = self._lgb_params()
        n_obs = X_df.shape[0]

        use_early = bool(self._early_stopping_rounds and self._early_stopping_rounds > 0 and n_obs >= 20)
        best_iteration = self._n_estimators
        if use_early:
            rng = np.random.default_rng(self._random_state)
            order = rng.permutation(n_obs)
            n_val = max(int(n_obs * self._validation_fraction), 1)
            val_idx, tr_idx = order[:n_val], order[n_val:]
            train_set = lgb.Dataset(X_df.iloc[tr_idx], label=label[tr_idx], weight=weights[tr_idx], categorical_feature=learner.cat_cols, free_raw_data=False)
            valid_set = lgb.Dataset(X_df.iloc[val_idx], label=label[val_idx], weight=weights[val_idx], categorical_feature=learner.cat_cols, reference=train_set, free_raw_data=False)
            booster = lgb.train(params, train_set, num_boost_round=self._n_estimators, valid_sets=[valid_set], callbacks=[lgb.early_stopping(self._early_stopping_rounds, verbose=False)])
            best_iteration = int(getattr(booster, "best_iteration", 0) or self._n_estimators)
            train_full = lgb.Dataset(X_df, label=label, weight=weights, categorical_feature=learner.cat_cols, free_raw_data=False)
            booster = lgb.train(params, train_full, num_boost_round=max(best_iteration, 1))
        else:
            train_full = lgb.Dataset(X_df, label=label, weight=weights, categorical_feature=learner.cat_cols, free_raw_data=False)
            booster = lgb.train(params, train_full, num_boost_round=self._n_estimators)

        eta_train = booster.predict(X_df)
        if self._distribution_family == "lognormal":
            raw_preds = np.exp(np.clip(eta_train + offset, -30.0, 30.0))
        else:
            raw_preds = np.maximum(eta_train, 1e-8) * np.exp(np.clip(offset, -30.0, 30.0))
        raw_preds = np.maximum(raw_preds, 1e-8)

        veh_val = np.asarray(prepared_dataset.column_array("veh_value"), dtype=np.float64) if self.model_value_ratio else None
        obs_euro = y_raw * veh_val if veh_val is not None else y_raw
        pred_euro = raw_preds * veh_val if veh_val is not None else raw_preds

        balance_factor = float(np.sum(weights * obs_euro) / max(float(np.sum(weights * pred_euro)), 1e-12)) if self._recalibrate_balance else 1.0
        smearing = 1.0
        if self._distribution_family == "lognormal" and not self._recalibrate_balance:
            resid = np.log(np.maximum(y_adj, 1e-12)) - eta_train
            smearing = float(np.mean(np.exp(resid)))

        cal_preds = np.maximum(balance_factor * smearing * raw_preds, 1e-8)
        eval_preds = cal_preds * veh_val if veh_val is not None else cal_preds
        w_sum = float(np.sum(weights))
        dev_total = float(w_sum * weighted_gamma_deviance(obs_euro, eval_preds, weights))

        scale_null = np.exp(np.clip(offset, -30.0, 30.0)) * (veh_val if veh_val is not None else 1.0)
        mu0_scale = float(np.sum(weights * obs_euro) / max(float(np.sum(weights * scale_null)), 1e-12))
        null_dev = float(w_sum * weighted_gamma_deviance(obs_euro, np.maximum(mu0_scale * scale_null, 1e-12), weights))
        df_resid = max(float(n_obs) - float(X_df.shape[1]), 1.0)

        if self._distribution_family == "lognormal":
            log_loc = eta_train + np.clip(offset, -30.0, 30.0)
            if veh_val is not None:
                log_loc = log_loc + np.log(np.maximum(veh_val, 1e-12))
            resid_log = np.log(np.maximum(obs_euro, 1e-12)) - log_loc
            phi = max(float(np.sum(weights * resid_log * resid_log) / df_resid), 1e-8)
            ll = severity_log_likelihood(obs_euro, eval_preds, weights, phi, distribution="lognormal", log_location=log_loc)
        else:
            phi = max(float(np.sum(weights * ((obs_euro - eval_preds) / eval_preds) ** 2) / df_resid), 1e-8)
            phi_mle = profile_gamma_dispersion(obs_euro, eval_preds, weights)
            ll = severity_log_likelihood(obs_euro, eval_preds, weights, phi_mle, distribution="gamma")

        n_trees = int(booster.num_trees())
        total_leaves = _count_leaves(booster)
        n_params = total_leaves

        diagnostics = MappingProxyType({
            "distribution": self._distribution_family,
            "n_obs": int(n_obs),
            "total_claims": w_sum,
            "n_params": int(n_params),
            "n_trees": n_trees,
            "total_leaves": total_leaves,
            "deviance": dev_total,
            "null_deviance": null_dev,
            "dispersion": phi,
            "log_likelihood": float(ll),
            "balance_factor": balance_factor,
            "smearing_factor": smearing,
            "best_iteration": int(best_iteration),
            "converged": True,
        })

        return self._fitted_copy(
            prepared_dataset,
            _learner=learner,
            _booster=booster,
            _balance_factor=balance_factor,
            _smearing_factor=smearing,
            _diagnostics=diagnostics,
            _n_params=int(n_params),
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        if self._learner is None or self._booster is None:
            raise UnfittedModelError("GBMSeverityModel must be fitted before predict()")
        X_df = self._learner.transform(dataset)
        offset = np.nan_to_num(np.asarray(self._total_log_offset(dataset), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        eta = self._booster.predict(X_df)
        if self._distribution_family == "lognormal":
            preds = np.exp(np.clip(eta + offset, -30.0, 30.0))
        else:
            preds = np.maximum(eta, 1e-8) * np.exp(np.clip(offset, -30.0, 30.0))
        preds = np.maximum(preds, 1e-8) * self._balance_factor * self._smearing_factor
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def feature_importance(self, importance_type: str = "gain") -> pd.DataFrame:
        if not self._is_fitted or self._booster is None or self._learner is None:
            raise UnfittedModelError("GBMSeverityModel must be fitted before feature_importance()")
        imp = self._booster.feature_importance(importance_type=importance_type)
        cols = list(self._learner.cat_cols) + list(self._learner.num_cols)
        return pd.DataFrame({"feature": cols, "importance": imp}).sort_values("importance", ascending=False).reset_index(drop=True)

    def diagnostics_summary(self) -> dict[str, Any]:
        if not self._is_fitted or self._diagnostics is None:
            raise UnfittedModelError("GBMSeverityModel must be fitted before diagnostics_summary()")
        return dict(self._diagnostics)

    def to_json(self, path: str | Path, **extra: Any) -> None:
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
        wins_ok = self._winsorize_quantile is None or _is_real(self._winsorize_quantile, 0.5, 1.0, low_open=True)
        forms_ok = isinstance(self._continuous_forms, MappingProxyType) and all(isinstance(k, str) and v in _CONTINUOUS_FORMS for k, v in self._continuous_forms.items())
        es_ok = self._early_stopping_rounds is None or _is_int(self._early_stopping_rounds, 1)
        return (
            super()._rep_ok()
            and _is_int(self._n_estimators, 1)
            and _is_real(self._learning_rate, 0.0, 1.0, low_open=True)
            and (self._max_depth == -1 or _is_int(self._max_depth, 1))
            and _is_int(self._num_leaves, 2)
            and _is_int(self._min_child_samples, 1)
            and _is_real(self._min_sum_hessian_in_leaf, 0.0)
            and _is_real(self._max_delta_step, 0.0)
            and _is_real(self._subsample, 0.0, 1.0, low_open=True)
            and _is_real(self._colsample_bytree, 0.0, 1.0, low_open=True)
            and _is_real(self._reg_alpha, 0.0)
            and _is_real(self._reg_lambda, 0.0)
            and es_ok
            and _is_real(self._validation_fraction, 0.0, 1.0, low_open=True)
            and self._validation_fraction < 1.0
            and self._distribution_family in _DISTRIBUTIONS
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
            and forms_ok
            and wins_ok
            and isinstance(self._recalibrate_balance, bool)
            and _is_int(self._random_state, 0)
        )


def load_severity_gbm(path: str | Path) -> GBMSeverityModel:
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
