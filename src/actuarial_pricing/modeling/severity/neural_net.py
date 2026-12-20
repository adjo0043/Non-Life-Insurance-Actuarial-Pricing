"""Réseau de neurones (MLP) Gamma / Log-Normal pour la sévérité (import torch paresseux)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Optional, Self

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import ActuarialModel, SeverityModel

from ._design import profile_gamma_dispersion, severity_log_likelihood, weighted_gamma_deviance
from ._tree_features import TreeFeatureLearner

if TYPE_CHECKING:
    from .glm import GammaGLMSeverityModel

__all__ = ["NeuralNetSeverityModel", "load_severity_nn"]

_DISTRIBUTIONS: Final[frozenset[str]] = frozenset({"gamma", "lognormal"})
_GEO_GRANULARITIES: Final[frozenset[str]] = frozenset({"region", "province", "postcode"})
_CONTINUOUS_FORMS: Final[frozenset[str]] = frozenset({"lin", "log", "quad"})


def _is_int(x: object, minimum: int = 1) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False) -> bool:
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


def _build_mlp(input_dim: int, hidden_sizes: Sequence[int], dropout: float) -> Any:
    """Construit un MLP PyTorch (import local pour éviter torch au niveau module)."""
    import torch.nn as nn
    class MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = []
            prev = input_dim
            for h in hidden_sizes:
                layers.append(nn.Linear(prev, h))
                layers.append(nn.SiLU())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                prev = h
            layers.append(nn.Linear(prev, 1))
            self.net = nn.Sequential(*layers)
        def forward(self, x: Any) -> Any:
            return self.net(x).squeeze(-1)
    return MLP()


def _standardization_params(X_df: pd.DataFrame, num_cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne / écart-type des colonnes numériques (indicatrices laissées telles quelles).

    Indispensable pour un MLP : les variables brutes (valeur du véhicule en euros, termes
    quadratiques…) feraient exploser la sortie η dès les premières itérations.
    """
    n_cols = X_df.shape[1]
    mean = np.zeros(n_cols, dtype=np.float64)
    scale = np.ones(n_cols, dtype=np.float64)
    num = set(num_cols)
    for j, col in enumerate(X_df.columns):
        if col in num:
            x = X_df[col].to_numpy(dtype=np.float64)
            mean[j] = float(np.mean(x))
            sd = float(np.std(x))
            scale[j] = sd if math.isfinite(sd) and sd > 1e-12 else 1.0
    return mean, scale


def _weighted_gamma_nll(eta: Any, y: Any, w: Any) -> Any:
    import torch
    eta_c = torch.clamp(eta, -30.0, 30.0)
    mu = torch.exp(eta_c)
    ratio = torch.clamp(y / mu, max=1e6)
    return (w * (eta_c + ratio)).sum() / (w.sum() + 1e-12)


def _weighted_lognormal_loss(eta: Any, y: Any, w: Any) -> Any:
    import torch
    log_y = torch.log(y.clamp(min=1e-12))
    return (w * (log_y - eta) ** 2).sum() / (w.sum() + 1e-12)


class NeuralNetSeverityModel(SeverityModel):
    """MLP Gamma / Log-Normal à lien logarithmique pour la sévérité."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        hidden_sizes: Sequence[int] = (8,),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        epochs: int = 200,
        batch_size: int = 256,
        patience: int = 20,
        l2_penalty: float = 0.0,
        n_starts: int = 3,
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
        self._hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self._dropout = float(dropout) if isinstance(dropout, int) and not isinstance(dropout, bool) else dropout
        self._learning_rate = float(learning_rate) if isinstance(learning_rate, int) and not isinstance(learning_rate, bool) else learning_rate
        self._epochs = epochs
        self._batch_size = batch_size
        self._patience = patience
        self._l2_penalty = float(l2_penalty) if isinstance(l2_penalty, int) and not isinstance(l2_penalty, bool) else l2_penalty
        self._n_starts = n_starts
        self._distribution_family = distribution_family
        self._geo_granularity = geo_granularity
        self._min_level_claims = float(min_level_claims) if isinstance(min_level_claims, int) and not isinstance(min_level_claims, bool) else min_level_claims
        self._continuous_forms = MappingProxyType(dict(continuous_forms or {}))
        self._winsorize_quantile = winsorize_quantile
        self._recalibrate_balance = recalibrate_balance
        self._random_state = random_state

        self._learner: Optional[TreeFeatureLearner] = None
        self._state_dicts: tuple[dict[str, Any], ...] = ()
        self._input_dim: int = 0
        self._x_mean: Optional[np.ndarray] = None
        self._x_scale: Optional[np.ndarray] = None
        self._balance_factor: float = 1.0
        self._smearing_factor: float = 1.0
        self._diagnostics: Optional[Mapping[str, Any]] = None
        self._n_params: Optional[int] = None

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for NeuralNetSeverityModel")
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
    def from_glm(cls, glm: "GammaGLMSeverityModel", **kwargs: Any) -> "NeuralNetSeverityModel":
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
            "hidden_sizes": self._hidden_sizes,
            "dropout": self._dropout,
            "learning_rate": self._learning_rate,
            "epochs": self._epochs,
            "batch_size": self._batch_size,
            "patience": self._patience,
            "l2_penalty": self._l2_penalty,
            "n_starts": self._n_starts,
            "distribution_family": self._distribution_family,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "continuous_forms": dict(self._continuous_forms),
            "winsorize_quantile": self._winsorize_quantile,
            "recalibrate_balance": self._recalibrate_balance,
            "random_state": self._random_state,
        }

    def _train_one(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, bias_init: float, seed: int, input_dim: int) -> tuple[Any, int]:
        import torch
        torch.manual_seed(seed)
        model = _build_mlp(input_dim, self._hidden_sizes, self._dropout)
        last = model.net[-1]
        if hasattr(last, "bias") and last.bias is not None:
            last.bias.data.fill_(bias_init)
        bias_params = [p for name, p in model.named_parameters() if "bias" in name]
        weight_params = [p for name, p in model.named_parameters() if "bias" not in name]
        optimizer = torch.optim.AdamW(
            [
                {"params": weight_params, "weight_decay": self._l2_penalty},
                {"params": bias_params, "weight_decay": 0.0},
            ],
            lr=self._learning_rate,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)
        loss_fn = _weighted_gamma_nll if self._distribution_family == "gamma" else _weighted_lognormal_loss
        x_t = torch.from_numpy(X.astype(np.float32))
        y_t = torch.from_numpy(y.astype(np.float32))
        w_t = torch.from_numpy(w.astype(np.float32))
        n = x_t.shape[0]
        best_state = None
        best_loss = math.inf
        patience_counter = 0
        best_epoch = 0
        for epoch in range(1, self._epochs + 1):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, self._batch_size):
                idx = perm[i : i + self._batch_size]
                eta = model(x_t[idx])
                loss = loss_fn(eta, y_t[idx], w_t[idx])
                if not torch.isfinite(loss):
                    break
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            model.eval()
            with torch.no_grad():
                eta_all = model(x_t)
                val_loss = float(loss_fn(eta_all, y_t, w_t).item())
            if math.isfinite(val_loss):
                scheduler.step(val_loss)
                if val_loss < best_loss - 1e-8:
                    best_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_epoch = epoch
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if self._patience > 0 and patience_counter >= self._patience:
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        for p in model.parameters():
            p.requires_grad_(False)
        return model, best_epoch

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        y_raw = np.nan_to_num(np.asarray(self._observed_target(prepared_dataset), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.nan_to_num(np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if float(np.sum(weights)) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit NeuralNetSeverityModel")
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
            backend="sklearn",
            allow_nan=False,
        ).fit(prepared_dataset, weights)
        X_df = learner.transform(prepared_dataset)
        x_mean, x_scale = _standardization_params(X_df, learner.num_cols)
        X = (X_df.values.astype(np.float64) - x_mean) / x_scale
        input_dim = X.shape[1]

        y_adj = y_fit * np.exp(-np.clip(offset, -30.0, 30.0))
        if self._distribution_family == "gamma":
            bias_init = float(math.log(max(float(np.average(y_adj, weights=weights)), 1e-12)))
            target = y_adj
        else:
            bias_init = float(np.average(np.log(np.maximum(y_adj, 1e-12)), weights=weights))
            target = np.log(np.maximum(y_adj, 1e-12))

        models: list[Any] = []
        best_epochs: list[int] = []
        for start in range(max(self._n_starts, 1)):
            model, best_epoch = self._train_one(X, target, weights, bias_init, self._random_state + start, input_dim)
            models.append(model)
            best_epochs.append(best_epoch)
        state_dicts = tuple({k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in models)

        import torch
        x_t = torch.from_numpy(X.astype(np.float32))
        etas = []
        with torch.no_grad():
            for m in models:
                etas.append(m(x_t).cpu().numpy().astype(np.float64))
        eta_train = np.mean(np.vstack(etas), axis=0)
        if self._distribution_family == "lognormal":
            raw_preds = np.exp(np.clip(eta_train + offset, -30.0, 30.0))
        else:
            raw_preds = np.exp(np.clip(eta_train + offset, -30.0, 30.0))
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
        df_resid = max(float(X.shape[0]) - float(X.shape[1]), 1.0)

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

        n_weights = int(sum(p.numel() for p in models[0].parameters())) if models else 0
        n_params = n_weights * max(self._n_starts, 1)
        k_ll = n_params
        aic = -2.0 * float(ll) + 2.0 * k_ll
        bic = -2.0 * float(ll) + math.log(max(X.shape[0], 1)) * k_ll

        diagnostics = MappingProxyType({
            "distribution": self._distribution_family,
            "n_obs": int(X.shape[0]),
            "total_claims": w_sum,
            "n_params": int(n_params),
            "n_weights": n_weights,
            "n_starts": int(max(self._n_starts, 1)),
            "deviance": dev_total,
            "null_deviance": null_dev,
            "dispersion": phi,
            "log_likelihood": float(ll),
            "aic": aic,
            "bic": bic,
            "balance_factor": balance_factor,
            "smearing_factor": smearing,
            "best_epochs": tuple(best_epochs),
            "converged": True,
        })

        return self._fitted_copy(
            prepared_dataset,
            _learner=learner,
            _state_dicts=state_dicts,
            _input_dim=input_dim,
            _x_mean=x_mean,
            _x_scale=x_scale,
            _balance_factor=balance_factor,
            _smearing_factor=smearing,
            _diagnostics=diagnostics,
            _n_params=int(n_params),
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        if self._learner is None or not self._state_dicts:
            raise UnfittedModelError("NeuralNetSeverityModel must be fitted before predict()")
        import torch
        X_df = self._learner.transform(dataset)
        X = X_df.values.astype(np.float64)
        if self._x_mean is not None and self._x_scale is not None:
            X = (X - self._x_mean) / self._x_scale
        x_t = torch.from_numpy(X.astype(np.float32))
        etas = []
        with torch.no_grad():
            for sd in self._state_dicts:
                model = _build_mlp(self._input_dim, self._hidden_sizes, self._dropout)
                model.load_state_dict(sd)
                model.eval()
                etas.append(model(x_t).cpu().numpy().astype(np.float64))
        eta = np.mean(np.vstack(etas), axis=0)
        offset = np.nan_to_num(np.asarray(self._total_log_offset(dataset), dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        preds = np.exp(np.clip(eta + offset, -30.0, 30.0))
        preds = np.maximum(preds, 1e-8) * self._balance_factor * self._smearing_factor
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def diagnostics_summary(self) -> dict[str, Any]:
        if not self._is_fitted or self._diagnostics is None:
            raise UnfittedModelError("NeuralNetSeverityModel must be fitted before diagnostics_summary()")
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
        return (
            super()._rep_ok()
            and isinstance(self._hidden_sizes, tuple)
            and len(self._hidden_sizes) >= 1
            and all(_is_int(h, 1) for h in self._hidden_sizes)
            and _is_real(self._dropout, 0.0, 1.0, low_open=True)
            and self._dropout < 1.0
            and _is_real(self._learning_rate, 0.0, low_open=True)
            and _is_int(self._epochs, 1)
            and _is_int(self._batch_size, 1)
            and _is_int(self._patience, 0)
            and _is_real(self._l2_penalty, 0.0)
            and _is_int(self._n_starts, 1)
            and self._distribution_family in _DISTRIBUTIONS
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
            and forms_ok
            and wins_ok
            and isinstance(self._recalibrate_balance, bool)
            and _is_int(self._random_state, 0)
        )


def load_severity_nn(path: str | Path) -> NeuralNetSeverityModel:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hp = dict(data.get("hyperparameters", {}))
    return NeuralNetSeverityModel(
        ModelingPhase[data["phase"]],
        data["features"],
        include_risk_year=bool(data.get("include_risk_year", True)),
        reference_prediction_year=int(data.get("reference_prediction_year", 2024)),
        model_value_ratio=bool(data.get("model_value_ratio", False)),
        min_severity_floor=float(data.get("min_severity_floor", 0.0)),
        **hp,
    )
