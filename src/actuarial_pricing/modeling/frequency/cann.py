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
from actuarial_pricing.modeling.frequency._tree_features import mean_poisson_deviance
from actuarial_pricing.modeling.frequency.neural_network import PoissonNeuralNetworkFrequencyModel

__all__ = ["CANNFrequencyModel"]

# Réglages fixés par le modèle combiné : ils ne peuvent pas venir des options du réseau.
_RESERVED_OPTIONS: Final[frozenset[str]] = frozenset(
    {"phase", "features", "base_model", "output_init", "include_risk_year", "reference_prediction_year"}
)


class CANNFrequencyModel(FrequencyModel):
    """Modèle de base complété par un réseau de neurones qui part de zéro.

    Args:
        phase: Phase de modélisation.
        features: Variables vues par le réseau (toutes celles jusqu'à la phase par défaut).
        base: Modèle de fréquence non ajusté qui sert de point de départ.
        network_options: Hyperparamètres du réseau (couches, pas, époques, pénalité, etc.).
        include_risk_year: Si True, le réseau voit aussi l'exercice.
        reference_prediction_year: Exercice appliqué aux polices d'un exercice absent de l'apprentissage.

    Raises:
        TypeError: Si base n'est pas un modèle de fréquence.
        ValueError: Si base est déjà ajusté ou si une option du réseau est invalide ou réservée.
    """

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

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le modèle de base, puis le réseau avec le modèle de base en offset."""
        base = self._base_spec.fit(prepared_dataset)
        network = PoissonNeuralNetworkFrequencyModel(
            self._phase,
            self._features,
            base_model=base,
            output_init="zero",
            include_risk_year=self._include_risk_year,
            reference_prediction_year=self._reference_prediction_year,
            **self._network_options,
        ).fit(prepared_dataset)
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        backend = {
            "base": base,
            "network": network,
            "base_train_mean_deviance": mean_poisson_deviance(y, base.predict(prepared_dataset)),
            "train_mean_deviance": mean_poisson_deviance(y, network.predict(prepared_dataset)),
        }
        return self._fitted_copy(prepared_dataset, _backend=MappingProxyType(backend))

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        return self._require_fitted()["network"].predict(dataset)

    def correction(self, dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le facteur multiplicatif que le réseau applique au modèle de base, police par police.

        Args:
            dataset: Polices à évaluer.

        Returns:
            Tableau des rapports prédiction combinée / prédiction du modèle de base.
        """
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
        """Mesure ce que chaque variable apporte au travers du réseau, par permutation.

        Les valeurs d'une variable sont mélangées entre les polices dans l'entrée du réseau seulement :
        le modèle de base garde les vraies valeurs. La hausse de déviance mesure donc ce que
        le réseau a appris sur cette variable, au-delà du modèle de base.

        Args:
            dataset: Polices évaluées, de préférence non vues à l'ajustement.
            n_repeats: Nombre de permutations moyennées par variable (>= 1).
            random_state: Graine des permutations.

        Returns:
            Tableau feature, deviance_increase, share (part du total des hausses positives),
            trié par hausse décroissante. Les attributs base_deviance et model_deviance
            donnent la déviance moyenne du modèle de base et du modèle combiné.

        Raises:
            ValueError: Si n_repeats < 1.
        """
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
        """Dépendance partielle du facteur de correction à une variable.

        Args:
            dataset: Polices sur lesquelles on moyenne les autres variables.
            feature: Variable étudiée.
            grid: Valeurs (ou modalités) à évaluer ; toutes les valeurs observées par défaut.
            **kwargs: Options de la dépendance partielle du réseau (max_rows, random_state).

        Returns:
            Tableau value, correction : facteur moyen appliqué au modèle de base
            quand la variable vaut value pour toutes les polices.
        """
        table = self.network.partial_dependence(dataset, feature, grid, **kwargs)
        return table.rename(columns={"annual_frequency": "correction"})

    def correction_interactions(self, dataset: PolicyDataset, features: Sequence[str], *, max_rows: int = 500, random_state: int = 0) -> pd.DataFrame:
        """Statistique H d'interaction de chaque paire de variables dans la correction du réseau.

        Pour une paire (j, k), H² est la part de la variance de la dépendance partielle jointe
        qui n'est pas la somme des deux dépendances partielles simples (toutes centrées).
        H vaut 0 sans interaction et croît avec la part d'interaction.

        Args:
            dataset: Polices utilisées (un tirage de max_rows polices au plus).
            features: Variables dont on étudie toutes les paires.
            max_rows: Nombre de polices tirées.
            random_state: Graine du tirage.

        Returns:
            Tableau feature_1, feature_2, h_statistic, trié par H décroissant.

        Raises:
            KeyError: Si une variable n'est pas vue par le réseau.
        """
        if dataset.size() > max_rows:
            dataset = dataset.subset_by_indices(np.sort(np.random.default_rng(random_state).choice(dataset.size(), size=max_rows, replace=False)))
        x, blocks = self._inputs(dataset)
        missing = [f for f in features if f not in blocks]
        if missing:
            raise KeyError(f"features not seen by the network: {missing}")

        def partial(cols: Sequence[str]) -> np.ndarray:
            """Dépendance partielle centrée, évaluée aux valeurs de chaque police tirée."""
            idx = np.concatenate([blocks[c] for c in cols])
            out = np.empty(x.shape[0])
            for i in range(x.shape[0]):
                xi = x.copy()
                xi[:, idx] = x[i, idx]
                out[i] = self._log_correction(xi).mean()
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
