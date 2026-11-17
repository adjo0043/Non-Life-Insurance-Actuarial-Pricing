"""Réseau de neurones greffé sur un modèle de base (CANN) pour la fréquence des sinistres."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Final, Optional, Self

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import FrequencyModel
from actuarial_pricing.modeling.frequency._tree_features import YEAR_COLUMN, mean_poisson_deviance
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel

__all__ = ["CANNFrequencyModel"]

# Réglages fixés par le modèle combiné : ils ne peuvent pas venir des options du réseau.
_RESERVED_OPTIONS: Final[frozenset[str]] = frozenset(
    {"phase", "features", "base_model", "output_init", "include_risk_year", "reference_prediction_year"}
)


class CANNFrequencyModel(FrequencyModel):
    """Modèle de base complété par un réseau de neurones qui part de zéro."""

    objective: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _backend: Optional[Mapping[str, Any]]

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        base: FrequencyModel,
        network_options: Optional[Mapping[str, Any]] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
    ) -> None:
        if not isinstance(base, FrequencyModel):
            raise TypeError(f"base must be a FrequencyModel, got {type(base).__name__}")
        if base.is_fitted:
            raise ValueError("base must not be fitted: it is refitted on the training sample of each fit")
        options = dict(network_options or {})
        reserved = _RESERVED_OPTIONS & set(options)
        if reserved:
            raise ValueError(f"network_options cannot set {sorted(reserved)}")
        # Construit un réseau d'essai pour vérifier les options dès maintenant.
        PoissonNeuralNetworkFrequencyModel(phase, features, **options)
        super().__init__(phase, features, include_risk_year=include_risk_year, reference_prediction_year=reference_prediction_year)
        self._base_spec = base
        self._network_options = MappingProxyType(options)
        self._backend = None
        if not self._rep_ok():
            raise ValueError(f"invalid hyperparameters for {type(self).__name__}")

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie le type du modèle de base et les options du réseau."""
        return {"base": type(self._base_spec).__name__, **self._network_options}

    def _require_fitted(self) -> Mapping[str, Any]:
        """Renvoie les résultats appris ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("CANNFrequencyModel must be fitted first")
        return self._backend

    @property
    def fitted_base(self) -> FrequencyModel:
        """Modèle de base ajusté sur les polices d'entraînement."""
        return self._require_fitted()["base"]

    @property
    def network(self) -> PoissonNeuralNetworkFrequencyModel:
        """Réseau ajusté, avec le modèle de base en offset."""
        return self._require_fitted()["network"]

    def _network_spec(self, base: FrequencyModel) -> PoissonNeuralNetworkFrequencyModel:
        """Construit le réseau non ajusté greffé en offset sur ``base``."""
        return PoissonNeuralNetworkFrequencyModel(
            self._phase,
            self._features,
            base_model=base,
            output_init="zero",
            include_risk_year=self._include_risk_year,
            reference_prediction_year=self._reference_prediction_year,
            **self._network_options,
        )

    def _validate_fitted_base(self, base: FrequencyModel, subset: PolicyDataset) -> FrequencyModel:
        """Vérifie qu'un modèle de base pré-ajusté correspond à la spécification du CANN et à ``subset``."""
        if not isinstance(base, FrequencyModel):
            raise TypeError(f"fitted_base must be a FrequencyModel, got {type(base).__name__}")
        if not base.is_fitted or not base._rep_ok():
            raise ValueError("fitted_base must be a valid fitted FrequencyModel")
        if (
            type(base) is not type(self._base_spec)
            or base.phase != self._base_spec.phase
            or base.hyperparameters != self._base_spec.hyperparameters
        ):
            raise ValueError("fitted_base does not match the CANN base specification")
        years = frozenset(int(y) for y in np.unique(subset.column_array(YEAR_COLUMN)).tolist())
        if base.training_years != years:
            raise ValueError("fitted_base training years do not match the current training subset")
        base_be = getattr(base, "_backend", None)
        if isinstance(base_be, Mapping) and "n_obs" in base_be and base_be["n_obs"] != subset.size():
            raise ValueError("fitted_base observation count does not match the current training subset")
        return base

    def _fit_with_resolved_base(self, prepared_dataset: PolicyDataset, base: FrequencyModel) -> Self:
        """Ajuste uniquement la composante réseau en réutilisant le modèle de base ``base``."""
        network = self._network_spec(base).fit(prepared_dataset)
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        backend = {
            "base": base,
            "network": network,
            "base_train_mean_deviance": mean_poisson_deviance(y, base.predict(prepared_dataset)),
            "train_mean_deviance": mean_poisson_deviance(y, network.predict(prepared_dataset)),
        }
        return self._fitted_copy(prepared_dataset, _backend=MappingProxyType(backend))

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le modèle de base, puis le réseau avec le modèle de base en offset."""
        base = (
            self._validate_fitted_base(self._base_spec, prepared_dataset)
            if self._base_spec.is_fitted
            else self._base_spec.fit(prepared_dataset)
        )
        return self._fit_with_resolved_base(prepared_dataset, base)

    def fit_with_fitted_base(self, dataset: PolicyDataset, fitted_base: FrequencyModel) -> Self:
        """Entraîne le CANN sur ``dataset`` sans réajuster le modèle de base déjà appris sur ce même jeu.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            fitted_base: Instance du modèle de base déjà ajustée sur le même sous-ensemble.

        Returns:
            Nouvelle instance entraînée du CANN.
        """
        working_self, subset = self._prepare_fit_subset(dataset)
        n_before = dataset.size()
        base = working_self._validate_fitted_base(fitted_base, subset)
        fitted_model = working_self._fit_with_resolved_base(subset, base)
        return self._check_fitted_instance(fitted_model, dataset, n_before)

    def fit_epoch_checkpoints(
        self,
        dataset: PolicyDataset,
        epochs_list: Sequence[int],
        *,
        fitted_base: Optional[FrequencyModel] = None,
    ) -> dict[int, Self]:
        """Entraîne la composante réseau une seule fois jusqu'à ``max(epochs_list)`` et renvoie un CANN par époque.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            epochs_list: Nombres d'époques fixes demandés (>= 0) ; ``validation_fraction`` doit être ``None``.
            fitted_base: Modèle de base optionnel déjà ajusté sur le même jeu d'entraînement.

        Returns:
            Dictionnaire ``{ep: modele_cann_ajuste}`` équivalent à des appels séparés à ``fit()``.
        """
        working_self, subset = self._prepare_fit_subset(dataset)
        n_before = dataset.size()
        base = (
            working_self._validate_fitted_base(fitted_base, subset)
            if fitted_base is not None
            else (
                working_self._validate_fitted_base(working_self._base_spec, subset)
                if working_self._base_spec.is_fitted
                else working_self._base_spec.fit(subset)
            )
        )
        nets_by_ep = working_self._network_spec(base).fit_epoch_checkpoints(subset, epochs_list)
        y = np.asarray(working_self._claim_counts(subset), dtype=np.float64)
        base_dev = mean_poisson_deviance(y, base.predict(subset))
        out: dict[int, Self] = {}
        for ep, net in nets_by_ep.items():
            backend = {
                "base": base,
                "network": net,
                "base_train_mean_deviance": base_dev,
                "train_mean_deviance": mean_poisson_deviance(y, net.predict(subset)),
            }
            opts = MappingProxyType({**working_self._network_options, "max_epochs": max(1, ep)})
            fitted = working_self._fitted_copy(subset, _network_options=opts, _backend=MappingProxyType(backend))
            out[ep] = self._check_fitted_instance(fitted, dataset, n_before)
        return out

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        return self._require_fitted()["network"].predict(dataset)

    def correction(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le facteur multiplicatif que le réseau applique au modèle de base, police par police."""
        be = self._require_fitted()
        return be["network"].predict(dataset) / be["base"].predict(dataset)

    def _inputs(self, dataset: PolicyDataset) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Renvoie la matrice d'entrée du réseau et, pour chaque variable, ses colonnes dans cette matrice."""
        net = self.network
        nbe = net._backend
        x = net._design(net._raw_values(dataset, nbe["columns"], fitting=False), nbe)
        blocks = {}
        for col in nbe["columns"]:
            idx = [k for k, name in enumerate(nbe["input_names"]) if name == col or name.startswith(f"{col}[")]
            if idx:
                blocks[col] = np.array(idx)
        return x, blocks

    def _log_correction(self, x: np.ndarray) -> np.ndarray:
        """Logarithme de la correction pour une matrice d'entrée du réseau."""
        net = self.network
        return np.log(net._backend["balance_factor"] * net._network_mean(x))

    def correction_importance(self, dataset: PolicyDataset, *, n_repeats: int = 3, random_state: int = 0) -> pd.DataFrame:
        """Mesure l'apport de chaque variable au travers du réseau par permutation."""
        if n_repeats < 1:
            raise ValueError(f"n_repeats must be >= 1, got {n_repeats}")
        be = self._require_fitted()
        y = np.asarray(self._claim_counts(dataset), dtype=np.float64)
        base_mu = be["base"].predict(dataset)
        x, blocks = self._inputs(dataset)
        dev0 = mean_poisson_deviance(y, base_mu * np.exp(self._log_correction(x)))
        rng = np.random.default_rng(random_state)
        rows = []
        for col, idx in blocks.items():
            increases = []
            for _ in range(n_repeats):
                xp = x.copy()
                xp[:, idx] = x[rng.permutation(x.shape[0])][:, idx]
                increases.append(mean_poisson_deviance(y, base_mu * np.exp(self._log_correction(xp))) - dev0)
            rows.append({"feature": col, "deviance_increase": float(np.mean(increases))})
        table = pd.DataFrame(rows).sort_values("deviance_increase", ascending=False, ignore_index=True)
        positive = table["deviance_increase"].clip(lower=0.0)
        table["share"] = positive / positive.sum() if positive.sum() > 0 else 0.0
        table.attrs["base_deviance"] = mean_poisson_deviance(y, base_mu)
        table.attrs["model_deviance"] = dev0
        return table

    def correction_partial_dependence(self, dataset: PolicyDataset, feature: str, grid: Optional[Sequence[Any]] = None, **kwargs: Any) -> pd.DataFrame:
        """Calcule la dépendance partielle du facteur de correction à une variable."""
        table = self.network.partial_dependence(dataset, feature, grid, **kwargs)
        return table.rename(columns={"annual_frequency": "correction"})

    def correction_interactions(self, dataset: PolicyDataset, features: Sequence[str], *, max_rows: int = 500, random_state: int = 0) -> pd.DataFrame:
        """Calcule la statistique H d'interaction de chaque paire de variables dans la correction du réseau."""
        if dataset.size() > max_rows:
            dataset = dataset.subset_by_indices(np.sort(np.random.default_rng(random_state).choice(dataset.size(), size=max_rows, replace=False)))
        x, blocks = self._inputs(dataset)
        missing = [f for f in features if f not in blocks]
        if missing:
            raise KeyError(f"features not seen by the network: {missing}")

        def partial(cols: Sequence[str]) -> np.ndarray:
            """Dépendance partielle centrée, évaluée aux combinaisons distinctes des variables."""
            idx = np.concatenate([blocks[c] for c in cols])
            uniq, inv = np.unique(x[:, idx], axis=0, return_inverse=True)
            u_vals = np.empty(uniq.shape[0])
            xi = x.copy()
            for k, row in enumerate(uniq):
                xi[:, idx] = row
                u_vals[k] = self._log_correction(xi).mean()
            out = u_vals[inv]
            return out - out.mean()

        single = {f: partial([f]) for f in features}
        rows = []
        for a, b in itertools.combinations(features, 2):
            joint = partial([a, b])
            denom = float(np.sum(joint**2))
            h2 = float(np.sum((joint - single[a] - single[b]) ** 2) / denom) if denom > 0 else 0.0
            rows.append({"feature_1": a, "feature_2": b, "h_statistic": float(np.sqrt(max(h2, 0.0)))})
        return pd.DataFrame(rows).sort_values("h_statistic", ascending=False, ignore_index=True)

    def _rep_ok(self) -> bool:
        """Vérifie le modèle de base, les options du réseau puis la classe parente."""
        base = getattr(self, "_base_spec", None)
        if not (isinstance(base, FrequencyModel) and not base.is_fitted):
            return False
        if not isinstance(getattr(self, "_network_options", None), Mapping):
            return False
        if not super()._rep_ok():
            return False
        backend = getattr(self, "_backend", None)
        if not self._is_fitted:
            return backend is None
        return isinstance(backend, Mapping) and backend["base"].is_fitted and backend["network"].is_fitted
