"""Modèle de fréquence GLM boosté combinant un GLM de Poisson en offset et un gradient boosting de Poisson."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Optional, Self

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import UnfittedModelError
from actuarial_pricing.modeling.base import FrequencyModel, cumulative_phase_features
from actuarial_pricing.modeling.frequency.gbm import GBMFrequencyModel
from actuarial_pricing.modeling.frequency.glm import PoissonGLMFrequencyModel

__all__ = ["BoostedGLMFrequencyModel"]

def _is_count(x: object) -> bool:
    """Indique si `x` est un entier positif ou nul (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0

class BoostedGLMFrequencyModel(FrequencyModel):
    """GLM de Poisson réestimé à chaque ajustement en offset d'un gradient boosting de Poisson."""

    def __init__(
        self,
        glm: PoissonGLMFrequencyModel,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 100,
        include_risk_year: bool = True,
        **gbm_params: Any,
    ) -> None:
        """Initialise un GLM boosté non ajusté.

        Args:
            glm: GLM de Poisson non ajusté, réestimé à chaque appel à `fit()`.
            features: Variables explicatives proposées aux arbres (celles de la phase du GLM par défaut).
            n_estimators: Nombre d'arbres du boosting (`>= 0` ; `0` revient au GLM seul).
            include_risk_year: Si `True`, propose aussi l'exercice de risque aux arbres.
            **gbm_params: Hyperparamètres supplémentaires transmis à `GBMFrequencyModel`
                (`validation_fraction` vaut `None` par défaut).

        Raises:
            TypeError: Si `glm` n'est pas un `PoissonGLMFrequencyModel`.
            ValueError: Si `glm` est déjà ajusté ou si un hyperparamètre est invalide.
        """
        if not isinstance(glm, PoissonGLMFrequencyModel):
            raise TypeError(f"glm must be a PoissonGLMFrequencyModel, got {type(glm).__name__}")
        if glm.is_fitted:
            raise ValueError("glm must be unfitted: BoostedGLMFrequencyModel refits it in every fit()")
        if "base_model" in gbm_params or "n_estimators" in gbm_params or "reference_prediction_year" in gbm_params:
            raise ValueError("base_model, n_estimators and reference_prediction_year are set by BoostedGLMFrequencyModel")
        params = {"validation_fraction": None, **gbm_params}
        # Validation des hyperparamètres des arbres dès la construction.
        GBMFrequencyModel(glm.phase, features or cumulative_phase_features(glm.phase), n_estimators=1,
                          include_risk_year=include_risk_year, reference_prediction_year=glm.reference_prediction_year, **params)
        super().__init__(glm.phase, features or cumulative_phase_features(glm.phase), include_risk_year=include_risk_year,
                         reference_prediction_year=glm.reference_prediction_year)
        self._glm = glm
        self._n_estimators = n_estimators
        self._gbm_params = MappingProxyType(params)
        self._fitted_glm: Optional[PoissonGLMFrequencyModel] = None
        self._booster: Optional[GBMFrequencyModel] = None

    @property
    def glm(self) -> PoissonGLMFrequencyModel:
        """GLM ajusté sur l'échantillon d'apprentissage, ou spécification initiale avant `fit()`."""
        return self._fitted_glm if self._fitted_glm is not None else self._glm

    @property
    def booster(self) -> Optional[GBMFrequencyModel]:
        """Gradient boosting ajusté avec le GLM en offset, ou `None` sans arbre ou avant `fit()`."""
        return self._booster

    @property
    def n_estimators(self) -> int:
        """Nombre d'arbres du gradient boosting."""
        return self._n_estimators

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie les hyperparamètres combinés du GLM et du boosting."""
        return {
            **{f"glm_{k}": v for k, v in self._glm.hyperparameters.items()},
            "n_estimators": self._n_estimators,
            **dict(self._gbm_params),
        }

    def _booster_model(self, glm_fitted: PoissonGLMFrequencyModel, n_trees: int) -> GBMFrequencyModel:
        """Construit un gradient boosting non ajusté utilisant `glm_fitted` en offset."""
        return GBMFrequencyModel(self._phase, self._features, n_estimators=n_trees, include_risk_year=self._include_risk_year,
                                 reference_prediction_year=self._reference_prediction_year, base_model=glm_fitted,
                                 **dict(self._gbm_params))

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Réestime le GLM puis entraîne le boosting avec ce GLM en offset."""
        glm_fitted = self._glm.fit(prepared_dataset)
        booster = self._booster_model(glm_fitted, self._n_estimators).fit(prepared_dataset) if self._n_estimators > 0 else None
        return self._fitted_copy(prepared_dataset, _fitted_glm=glm_fitted, _booster=booster)

    def fit_tree_checkpoints(self, dataset: PolicyDataset, tree_counts: Sequence[int]) -> dict[int, Self]:
        """Réestime le GLM une fois, entraîne la trajectoire jusqu'à `max(tree_counts)` et la fige à chaque point.

        Args:
            dataset: Jeu de données d'entraînement non vide avec sinistralité observée.
            tree_counts: Nombres d'arbres demandés (`>= 0` ; `0` donne le GLM seul).

        Returns:
            Dictionnaire `{nombre d'arbres: modèle ajusté}`, chacun identique à `fit()` pour cet effectif.

        Raises:
            ValueError: Si `tree_counts` est vide ou contient des valeurs invalides.
        """
        if not isinstance(tree_counts, Sequence) or isinstance(tree_counts, (str, bytes)) or not tree_counts:
            raise ValueError("tree_counts must be a non-empty sequence of integers >= 0")
        if not all(_is_count(t) for t in tree_counts):
            raise ValueError("all entries in tree_counts must be integers >= 0")
        requested = tuple(sorted(set(int(t) for t in tree_counts)))
        working_self, subset = self._prepare_fit_subset(dataset)
        n_before = dataset.size()
        glm_fitted = working_self._glm.fit(subset)
        positive = [t for t in requested if t > 0]
        boosters = working_self._booster_model(glm_fitted, max(positive)).fit_tree_checkpoints(subset, positive) if positive else {}
        out = {}
        for t in requested:
            model = working_self._fitted_copy(subset, _fitted_glm=glm_fitted, _booster=boosters.get(t), _n_estimators=t)
            out[t] = self._check_fitted_instance(model, dataset, n_before)
        return out

    @staticmethod
    def predict_checkpoints(models: Mapping[int, BoostedGLMFrequencyModel], dataset: PolicyDataset) -> dict[int, np.ndarray]:
        """Prédit les sinistres attendus de chaque point d'une même trajectoire en un seul passage.

        Args:
            models: Dictionnaire de modèles renvoyé par `fit_tree_checkpoints`.
            dataset: Polices à prédire.

        Returns:
            Dictionnaire `{nombre d'arbres: sinistres attendus}`.
        """
        boosted = {t: m._booster for t, m in models.items() if m._booster is not None}
        out = GBMFrequencyModel.predict_checkpoints(boosted, dataset) if boosted else {}
        for t, m in models.items():
            if m._booster is None:
                out[t] = m._require_glm().predict(dataset)
        return {t: out[t] for t in sorted(out)}

    def _require_glm(self) -> PoissonGLMFrequencyModel:
        """Renvoie le GLM ajusté ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._fitted_glm is None:
            raise UnfittedModelError("BoostedGLMFrequencyModel must be fitted first")
        return self._fitted_glm

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        glm_fitted = self._require_glm()
        return self._booster.predict(dataset) if self._booster is not None else glm_fitted.predict(dataset)

    def _rep_ok(self) -> bool:
        """Vérifie le GLM, le nombre d'arbres et, une fois ajusté, la cohérence du GLM et des arbres."""
        glm = getattr(self, "_glm", None)
        n = getattr(self, "_n_estimators", 0)
        if not (isinstance(glm, PoissonGLMFrequencyModel) and not glm.is_fitted and _is_count(n)):
            return False
        if not isinstance(getattr(self, "_gbm_params", None), Mapping):
            return False
        if not super()._rep_ok():
            return False
        fitted_glm, booster = getattr(self, "_fitted_glm", None), getattr(self, "_booster", None)
        if not self._is_fitted:
            return fitted_glm is None and booster is None
        if not (isinstance(fitted_glm, PoissonGLMFrequencyModel) and fitted_glm.is_fitted):
            return False
        if n == 0:
            return booster is None
        return isinstance(booster, GBMFrequencyModel) and booster.is_fitted and booster.base_model is fitted_glm
