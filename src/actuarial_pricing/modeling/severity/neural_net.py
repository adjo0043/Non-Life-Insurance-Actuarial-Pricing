"""Réseau de neurones (MLP) Gamma / Log-Normal à lien logarithmique pour la sévérité."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, Optional, Self

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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

__all__ = ["NeuralNetSeverityModel", "load_severity_nn"]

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


class _MLP(nn.Module):
    """Perceptron multicouche à une sortie scalaire (échelle log)."""

    def __init__(self, input_dim: int, hidden_sizes: Sequence[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retourne `eta` (prédicteur linéaire sur l'échelle log)."""
        return self.net(x).squeeze(-1)


def _weighted_gamma_nll(eta: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Perte Gamma pondérée (NLL à une constante près) : Σ wᵢ (ηᵢ + yᵢ·exp(−ηᵢ))."""
    eta_c = torch.clamp(eta, -30.0, 30.0)
    mu = torch.exp(eta_c)
    return (w * (eta_c + y / mu)).sum() / (w.sum() + 1e-12)


def _weighted_lognormal_loss(eta: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Perte Log-Normale pondérée : Σ wᵢ (log(yᵢ) − ηᵢ)²."""
    log_y = torch.log(y.clamp(min=1e-12))
    return (w * (log_y - eta) ** 2).sum() / (w.sum() + 1e-12)


class NeuralNetSeverityModel(SeverityModel):
    """Réseau de neurones (MLP) Gamma / Log-Normal à lien logarithmique pour la sévérité."""

    distribution: ClassVar[str] = "gamma"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        hidden_sizes: Sequence[int] = (64, 32),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        epochs: int = 200,
        batch_size: int = 256,
        patience: int = 20,
        l2_penalty: float = 0.0,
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
        """Initialise un modèle MLP de sévérité non ajusté.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues.
            hidden_sizes: Tailles des couches cachées.
            dropout: Taux de dropout entre couches (0 pour désactiver).
            learning_rate: Taux d'apprentissage de l'optimiseur Adam.
            epochs: Nombre maximal d'époques.
            batch_size: Taille des mini-lots.
            patience: Patience d'arrêt anticipé (0 pour désactiver).
            l2_penalty: Régularisation L2 (weight decay) de l'optimiseur.
            distribution_family: Famille de distribution (`'gamma'` ou `'lognormal'`).
            geo_granularity: Granularité géographique.
            min_level_claims: Nombre minimal de sinistres par modalité.
            continuous_forms: Transformation par variable continue (`'lin'`, `'log'` ou `'quad'`).
            winsorize_quantile: Quantile supérieur d'écrêtage de la cible, ou None.
            recalibrate_balance: Recalibre les prédictions en euros si True.
            include_risk_year: Inclut `admi_risk_year` comme contrôle temporel.
            reference_prediction_year: Année de référence en prédiction.
            base_model: Modèle d'une phase précédente utilisé en offset.
            model_value_ratio: Modélise le ratio `severite / veh_value` si True.
            min_severity_floor: Plancher minimal des prédictions de sévérité.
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
        self._hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self._dropout = (
            float(dropout) if isinstance(dropout, int) and not isinstance(dropout, bool) else dropout
        )
        self._learning_rate = (
            float(learning_rate)
            if isinstance(learning_rate, int) and not isinstance(learning_rate, bool)
            else learning_rate
        )
        self._epochs = epochs
        self._batch_size = batch_size
        self._patience = patience
        self._l2_penalty = (
            float(l2_penalty) if isinstance(l2_penalty, int) and not isinstance(l2_penalty, bool) else l2_penalty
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
        self._net: Optional[_MLP] = None
        self._balance_factor: float = 1.0
        self._diagnostics: Optional[Mapping[str, Any]] = None

        if not self._rep_ok():
            raise ValueError("Invalid hyperparameters for NeuralNetSeverityModel")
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
        hidden_sizes: Sequence[int] = (64, 32),
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        epochs: int = 200,
        batch_size: int = 256,
        patience: int = 20,
        random_state: int = 42,
    ) -> NeuralNetSeverityModel:
        """Construit un MLP dérivé de la spécification d'un `GammaGLMSeverityModel`.

        Args:
            glm: Modèle GLM de sévérité (ajusté ou non) servant de référence.
            hidden_sizes: Tailles des couches cachées.
            dropout: Taux de dropout.
            learning_rate: Taux d'apprentissage.
            epochs: Nombre maximal d'époques.
            batch_size: Taille des mini-lots.
            patience: Patience d'arrêt anticipé.
            random_state: Graine aléatoire.

        Returns:
            Instance non ajustée de `NeuralNetSeverityModel`.
        """
        hp = dict(glm.hyperparameters)
        return cls(
            glm.phase,
            glm.features,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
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
        """Renvoie le dictionnaire des hyperparamètres spécifiques au MLP."""
        return {
            "hidden_sizes": self._hidden_sizes,
            "dropout": self._dropout,
            "learning_rate": self._learning_rate,
            "epochs": self._epochs,
            "batch_size": self._batch_size,
            "patience": self._patience,
            "l2_penalty": self._l2_penalty,
            "distribution_family": self._distribution_family,
            "geo_granularity": self._geo_granularity,
            "min_level_claims": self._min_level_claims,
            "continuous_forms": dict(self._continuous_forms),
            "winsorize_quantile": self._winsorize_quantile,
            "recalibrate_balance": self._recalibrate_balance,
            "random_state": self._random_state,
        }

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le MLP sur les polices sinistrées pondérées par `claim_number`."""
        y_raw_target = np.asarray(self._observed_target(prepared_dataset), dtype=np.float64)
        y_raw_target = np.nan_to_num(y_raw_target, nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.asarray(self._severity_weights(prepared_dataset), dtype=np.float64)
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        if float(np.sum(weights)) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit NeuralNetSeverityModel")
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        eff_years = self._effective_risk_years(prepared_dataset, fitting=True)

        # Écrêtage optionnel (même ordre que GAM : plancher puis plafond)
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

        # Tenseurs PyTorch (float32)
        torch.manual_seed(self._random_state)
        x_t = torch.from_numpy(x_mat.astype(np.float32))
        y_t = torch.from_numpy(y_adj.astype(np.float32))
        w_t = torch.from_numpy(weights.astype(np.float32))

        n_obs = x_mat.shape[0]
        use_early = self._patience > 0 and n_obs >= 50
        if use_early:
            rng = np.random.default_rng(self._random_state)
            order = rng.permutation(n_obs)
            n_val = max(int(n_obs * 0.1), 1)
            val_idx = order[:n_val]
            tr_idx = order[n_val:]
            x_tr, y_tr, w_tr = x_t[tr_idx], y_t[tr_idx], w_t[tr_idx]
            x_va, y_va, w_va = x_t[val_idx], y_t[val_idx], w_t[val_idx]
        else:
            x_tr, y_tr, w_tr = x_t, y_t, w_t
            x_va = y_va = w_va = None

        mlp = _MLP(x_mat.shape[1], self._hidden_sizes, self._dropout)
        optimizer = torch.optim.Adam(mlp.parameters(), lr=self._learning_rate, weight_decay=self._l2_penalty)
        loss_fn = _weighted_gamma_nll if self._distribution_family == "gamma" else _weighted_lognormal_loss

        best_val = math.inf
        best_state: Optional[dict[str, torch.Tensor]] = None
        patience_counter = 0
        epoch = 0

        for epoch in range(1, self._epochs + 1):
            mlp.train()
            n_tr = x_tr.shape[0]
            perm = torch.randperm(n_tr)
            for i in range(0, n_tr, self._batch_size):
                idx = perm[i : i + self._batch_size]
                xb, yb, wb = x_tr[idx], y_tr[idx], w_tr[idx]
                eta = mlp(xb)
                loss = loss_fn(eta, yb, wb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if use_early:
                mlp.eval()
                with torch.no_grad():
                    eta_va = mlp(x_va)
                    val_loss = float(loss_fn(eta_va, y_va, w_va).item())
                if val_loss < best_val - 1e-8:
                    best_val = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self._patience:
                        break

        if best_state is not None:
            mlp.load_state_dict(best_state)
        mlp.eval()
        for p in mlp.parameters():
            p.requires_grad_(False)

        # Prédiction brute sur le train : mu = exp(eta + offset)
        with torch.no_grad():
            eta_train = mlp(x_t).cpu().numpy().astype(np.float64)
        raw_preds = np.exp(np.clip(eta_train + offset, -30.0, 30.0))
        raw_preds = np.maximum(raw_preds, 1e-8)

        # Calibration globale en euros (identique GAM/GBM)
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

        # Diagnostics (mêmes clés que GAM/GBM)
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
            eta_train_full = eta_train + offset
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
                "epochs_trained": int(epoch),
                "best_val_loss": float(best_val) if use_early else float("nan"),
                "converged": True,
            }
        )

        return self._fitted_copy(
            prepared_dataset,
            _design=design,
            _net=mlp,
            _balance_factor=balance_factor,
            _diagnostics=diagnostics,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le coût moyen par sinistre pour chaque police."""
        if self._design is None or self._net is None:
            raise UnfittedModelError("NeuralNetSeverityModel must be fitted before predict()")
        eff_years = self._effective_risk_years(dataset, fitting=False)
        x_mat = self._design.build_parametric(dataset, effective_years=eff_years)
        offset = np.nan_to_num(
            np.asarray(self._total_log_offset(dataset), dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        x_t = torch.from_numpy(x_mat.astype(np.float32))
        with torch.no_grad():
            eta = self._net(x_t).cpu().numpy().astype(np.float64)
        preds = np.exp(np.clip(eta + offset, -30.0, 30.0)) * self._balance_factor
        if self.model_value_ratio:
            preds = preds * np.asarray(dataset.column_array("veh_value"), dtype=np.float64)
        return np.maximum(preds, 1e-6)

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie un résumé statistique du modèle MLP ajusté.

        Returns:
            Dictionnaire contenant la distribution, les effectifs, les déviances,
            la dispersion, la log-vraisemblance et les informations d'entraînement.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        if not self._is_fitted or self._diagnostics is None:
            raise UnfittedModelError("NeuralNetSeverityModel must be fitted before diagnostics_summary()")
        return dict(self._diagnostics)

    def to_json(self, path: str | Path, **extra: Any) -> None:
        """Sauvegarde la configuration du modèle MLP de sévérité au format JSON.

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
        """Vérifie l'invariant de représentation et la validité des hyperparamètres du MLP."""
        wins_ok = self._winsorize_quantile is None or _is_real(self._winsorize_quantile, 0.5, 1.0, low_open=True)
        forms_ok = isinstance(self._continuous_forms, MappingProxyType) and all(
            isinstance(k, str) and v in _CONTINUOUS_FORMS for k, v in self._continuous_forms.items()
        )
        return (
            super()._rep_ok()
            and isinstance(self._hidden_sizes, tuple)
            and len(self._hidden_sizes) >= 1
            and all(_is_int(h, 1) for h in self._hidden_sizes)
            and _is_real(self._dropout, 0.0, 1.0)
            and _is_real(self._learning_rate, 0.0, low_open=True)
            and _is_int(self._epochs, 1)
            and _is_int(self._batch_size, 1)
            and _is_int(self._patience, 0)
            and _is_real(self._l2_penalty, 0.0)
            and self._distribution_family in _DISTRIBUTIONS
            and self._geo_granularity in _GEO_GRANULARITIES
            and _is_real(self._min_level_claims, 0.0)
            and forms_ok
            and wins_ok
            and isinstance(self._recalibrate_balance, bool)
            and _is_int(self._random_state, 0)
        )


def load_severity_nn(path: str | Path) -> NeuralNetSeverityModel:
    """Reconstruit un `NeuralNetSeverityModel` non ajusté depuis un fichier JSON.

    Args:
        path: Chemin du fichier JSON généré par `to_json`.

    Returns:
        Instance non ajustée de `NeuralNetSeverityModel`.
    """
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
