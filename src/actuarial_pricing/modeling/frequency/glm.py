"""Modèle GLM de Poisson et Quasi-Poisson pour la fréquence des sinistres."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Optional, Self

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import EmptyDatasetError, ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import (
    LOG_EXPOSURE_TERM,
    PHASE_FEATURES,
    ActuarialModel,
    FrequencyModel,
    cumulative_phase_features,
)
from actuarial_pricing.modeling.frequency._glm_design import (
    _DEFAULT_INTERACTION_PAIRS,
    _DEFAULT_MEDIAN_YCF,
    _DEFAULT_MEDIAN_YOUNG_AGE,
    _GLM_CATEGORICAL_COLUMNS,
    _MIN_TOTAL_EXPOSURE_FOR_RARE_GROUPING,
    _RARE_LEVEL_TOKEN,
    _REF_MAIN_DRIVER_AGE,
    _REF_VEH_AGE,
    _REF_VEH_POWER,
    _format_categorical_values,
    _is_int,
    _is_non_degenerate_binary,
    _is_real,
    _is_valid_category_groups,
    _is_valid_interaction_terms,
    _is_valid_kept_category_levels,
    _is_valid_numeric_bins,
    _level_totals,
    _normalize_category_groups,
    _normalize_kept_category_levels,
    _normalize_numeric_bins,
    build_glm_design_matrix_fit,
    build_glm_design_matrix_predict,
)
from actuarial_pricing.modeling.frequency._glm_fitting import (
    _cameron_trivedi_regressions,
    _fit_penalized_poisson_irls,
    _scaled_rank,
    build_diagnostics_summary,
    build_relativity_dataframe,
    compare_nested_glm_backends,
    compute_aicc,
    compute_residuals_summary,
    fit_poisson_glm_backend,
)

__all__ = ["PoissonGLMFrequencyModel"]


class PoissonGLMFrequencyModel(FrequencyModel):
    """Modèle GLM de Poisson et Quasi-Poisson à lien logarithmique pour la fréquence.

    Modélise le nombre attendu de sinistres par police avec ``log(exposition)`` en offset
    (ou comme régresseur libre), choisit la modalité la plus exposée comme référence pour
    chaque variable catégorielle, et fournit les tests de déviance emboîtés, la table des
    relativités, les résidus et les tests de surdispersion de Cameron-Trivedi.
    """

    distribution: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _SUPPORTS_FREE_EXPOSURE: ClassVar[bool] = True

    _alpha: float
    _l1_ratio: float
    _max_iter: int
    _tol: float
    _include_interactions: bool
    _interaction_terms: Optional[tuple[tuple[str, str], ...]]
    _include_quadratic_age: bool
    _min_category_exposure: float
    _kept_category_levels: Optional[Mapping[str, tuple[str, ...]]]
    _category_groups: Optional[Mapping[str, Mapping[str, str]]]
    _numeric_bins: Optional[Mapping[str, tuple[tuple[float, float, str], ...]]]
    _backend: Optional[Mapping[str, Any]]
    dispersion: Optional[float]

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        alpha: float = 0.0,
        l1_ratio: float = 0.0,
        max_iter: int = 100,
        tol: float = 1e-8,
        include_risk_year: Optional[bool] = None,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        include_interactions: bool = False,
        interaction_terms: Optional[Sequence[tuple[str, str]]] = None,
        include_quadratic_age: bool = False,
        min_category_exposure: float = 100.0,
        kept_category_levels: Optional[Mapping[str, Sequence[str]]] = None,
        category_groups: Optional[Mapping[str, Mapping[str, str]]] = None,
        numeric_bins: Optional[Mapping[str, Any]] = None,
        exposure_treatment: str = "offset",
    ) -> None:
        """Initialise un modèle GLM de Poisson pour la fréquence des sinistres.

        Args:
            phase: Phase de modélisation du tarif.
            features: Variables explicatives retenues (toutes jusqu'à ``phase`` par défaut).
            alpha: Coefficient de régularisation (>= 0.0).
            l1_ratio: Part de pénalisation L1 dans [0.0, 1.0].
            max_iter: Nombre maximal d'itérations (>= 1).
            tol: Tolérance de convergence (> 0.0).
            include_risk_year: Si True, inclut ``admi_risk_year`` comme contrôle temporel.
            reference_prediction_year: Exercice appliqué en prédiction aux exercices absents de l'apprentissage.
            base_model: Modèle d'une phase précédente utilisé en offset.
            include_interactions: Si True, ajoute les interactions par défaut.
            interaction_terms: Paires ``(var1, var2)`` d'interactions à inclure.
            include_quadratic_age: Si True, ajoute le terme d'âge centré au carré.
            min_category_exposure: Exposition minimale (en années-police) par modalité catégorielle.
            kept_category_levels: Modalités conservées distinctes par colonne catégorielle.
            category_groups: Regroupement nommé des modalités par variable catégorielle.
            numeric_bins: Discrétisation en tranches nommées des variables numériques.
            exposure_treatment: Traitement de l'exposition (``"offset"`` ou ``"free"``).

        Raises:
            ValueError: Si un hyperparamètre est hors bornes.
            NotImplementedError: Si l1_ratio est strictement positif.
        """
        resolved_features: Optional[Sequence[str]]
        if features is None and base_model is None and isinstance(phase, ModelingPhase):
            resolved_features = cumulative_phase_features(phase)
        elif features is None and base_model is not None and isinstance(phase, ModelingPhase):
            resolved_features = PHASE_FEATURES[phase]
        else:
            resolved_features = features

        resolved_inc_year = (
            (phase != ModelingPhase.PHASE_1_DRIVER_VEHICLE)
            if include_risk_year is None and isinstance(phase, ModelingPhase)
            else bool(include_risk_year)
            if include_risk_year is not None
            else False
        )

        super().__init__(
            phase,
            resolved_features,
            include_risk_year=resolved_inc_year
            if isinstance(include_risk_year, bool) or include_risk_year is None
            else include_risk_year,  # type: ignore[arg-type]
            reference_prediction_year=reference_prediction_year,
            base_model=base_model,
            exposure_treatment=exposure_treatment,  # type: ignore[arg-type]
        )
        self._alpha = alpha
        self._l1_ratio = l1_ratio
        self._max_iter = max_iter
        self._tol = tol
        self._include_interactions = include_interactions
        if interaction_terms is None:
            self._interaction_terms = None
        elif isinstance(interaction_terms, (str, bytes)) or not isinstance(interaction_terms, Sequence):
            self._interaction_terms = interaction_terms  # type: ignore[assignment]
        else:
            self._interaction_terms = tuple(
                (str(pair[0]), str(pair[1])) if isinstance(pair, Sequence) and len(pair) == 2 else pair  # type: ignore[misc]
                for pair in interaction_terms
            )
        self._include_quadratic_age = include_quadratic_age
        self._min_category_exposure = min_category_exposure
        self._kept_category_levels = _normalize_kept_category_levels(kept_category_levels)
        self._category_groups = _normalize_category_groups(category_groups)
        self._numeric_bins = _normalize_numeric_bins(numeric_bins)
        self._backend = None
        self.dispersion = None
        if not self._rep_ok():
            raise ValueError(f"Invalid hyperparameters for {type(self).__name__}")
        if self._l1_ratio > 0.0:
            raise NotImplementedError("l1_ratio > 0 is not implemented: only the L2 penalty is used")
        assert self._rep_ok()

    @property
    def _active_features(self) -> tuple[str, ...]:
        """Renvoie le tuple des variables explicatives actives du modèle."""
        return self._features

    @property
    def include_interactions(self) -> bool:
        """Indique si les interactions multiplicatives sont activées."""
        return self._include_interactions

    @property
    def interaction_terms(self) -> Optional[tuple[tuple[str, str], ...]]:
        """Renvoie les paires d'interactions demandées (ou None)."""
        return self._interaction_terms

    @property
    def include_quadratic_age(self) -> bool:
        """Indique si le terme quadratique centré sur l'âge du conducteur est inclus."""
        return self._include_quadratic_age

    @property
    def min_category_exposure(self) -> float:
        """Exposition minimale requise pour conserver une modalité catégorielle."""
        return self._min_category_exposure

    @property
    def kept_category_levels(self) -> Optional[Mapping[str, tuple[str, ...]]]:
        """Modalités conservées distinctes par variable catégorielle (les autres rejoignent la référence)."""
        return self._kept_category_levels

    @property
    def category_groups(self) -> Optional[Mapping[str, Mapping[str, str]]]:
        """Regroupement nommé des modalités par variable catégorielle (ou None)."""
        return self._category_groups

    @property
    def numeric_bins(self) -> Optional[Mapping[str, tuple[tuple[float, float, str], ...]]]:
        """Tranches de discrétisation par variable numérique (ou None)."""
        return self._numeric_bins

    @property
    def coefficients(self) -> Optional[Mapping[str, float]]:
        """Renvoie le mapping en lecture seule des coefficients estimés (ou None si non ajusté)."""
        if not self._is_fitted or self._backend is None:
            return None
        return self._backend.get("coefficients")

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie les hyperparamètres du modèle GLM de fréquence."""
        return {
            "alpha": self._alpha,
            "l1_ratio": self._l1_ratio,
            "max_iter": self._max_iter,
            "tol": self._tol,
            "include_interactions": self._include_interactions,
            "interaction_terms": self._interaction_terms,
            "include_quadratic_age": self._include_quadratic_age,
            "min_category_exposure": self._min_category_exposure,
            "kept_category_levels": self._kept_category_levels,
            "category_groups": self._category_groups,
            "numeric_bins": self._numeric_bins,
            "exposure_treatment": self.exposure_treatment,
        }

    @staticmethod
    def _observed_claim_numbers(dataset: PolicyDataset) -> np.ndarray:
        """Renvoie le vecteur du nombre de sinistres observés ``claim_number``."""
        return FrequencyModel._claim_counts(dataset)

    def _requested_interaction_pairs(self) -> tuple[tuple[str, str], ...]:
        """Détermine la liste ordonnée des paires d'interactions à construire."""
        if self._interaction_terms is not None:
            return self._interaction_terms
        if self._include_interactions:
            return _DEFAULT_INTERACTION_PAIRS
        return ()

    def _build_design_matrix_fit(
        self,
        prepared_dataset: PolicyDataset,
    ) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
        """Construit la matrice de design X et fige le schéma d'encodage sur l'entraînement."""
        return build_glm_design_matrix_fit(
            prepared_dataset,
            active_features_init=self._active_features,
            include_risk_year=self._include_risk_year,
            min_category_exposure=self._min_category_exposure,
            kept_category_levels=self._kept_category_levels,
            include_quadratic_age=self._include_quadratic_age,
            requested_interaction_pairs=self._requested_interaction_pairs(),
            exposures=self._exposure(prepared_dataset),
            category_groups=self._category_groups,
            numeric_bins=self._numeric_bins,
        )

    def _build_design_matrix_predict(self, dataset: PolicyDataset) -> np.ndarray:
        """Reconstruit la matrice de design X_pred selon le schéma gelé à l'entraînement."""
        assert self._backend is not None
        return build_glm_design_matrix_predict(
            dataset,
            backend=self._backend,
            include_quadratic_age=self._include_quadratic_age,
            effective_years=self._effective_risk_years(dataset, fitting=False),
        )

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GLM de Poisson sur toutes les polices d'entraînement."""
        y = np.asarray(self._observed_claim_numbers(prepared_dataset), dtype=np.float64)
        if float(np.sum(y)) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonGLMFrequencyModel")

        offset = np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64)
        X, term_names, schema = self._build_design_matrix_fit(prepared_dataset)
        if self.exposure_treatment == "free":
            X = np.column_stack([X, self._log_exposure_covariate(prepared_dataset)])
            term_names = (*term_names, LOG_EXPOSURE_TERM)

        backend_proxy, dispersion = fit_poisson_glm_backend(
            X,
            y,
            offset,
            term_names,
            schema,
            alpha=self._alpha,
            max_iter=self._max_iter,
            tol=self._tol,
        )
        return self._fitted_copy(
            prepared_dataset,
            _backend=backend_proxy,
            dispersion=dispersion,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGLMFrequencyModel must be fitted via fit() before predict()")
        X_pred = self._build_design_matrix_predict(dataset)
        if self.exposure_treatment == "free":
            X_pred = np.column_stack([X_pred, self._log_exposure_covariate(dataset)])
        beta: np.ndarray = self._backend["beta"]
        offset = self._total_log_offset(dataset)
        eta = X_pred @ beta + offset
        balance_factor = float(self._backend["balance_factor"])
        preds = balance_factor * np.exp(np.clip(eta, -30.0, 30.0))
        return np.asarray(preds, dtype=np.float64)

    def relativity_table(self, use_quasipoisson: bool = True) -> pd.DataFrame:
        """Construit la table des coefficients, relativités exp(beta) et intervalles de confiance à 95 %.

        Args:
            use_quasipoisson: Si True, utilise les erreurs-types Quasi-Poisson pour l'IC à 95 %.

        Returns:
            DataFrame des coefficients, relativités, intervalles de confiance et p-valeurs.

        Raises:
            UnfittedModelError: Si le modèle n'est pas encore entraîné.
        """
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGLMFrequencyModel must be fitted before calling relativity_table()")
        return build_relativity_dataframe(self._backend, use_quasipoisson=use_quasipoisson)

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie un dictionnaire récapitulatif des diagnostics statistiques du GLM.

        Raises:
            UnfittedModelError: Si le modèle n'est pas encore entraîné.
        """
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGLMFrequencyModel must be fitted before calling diagnostics_summary()")
        return build_diagnostics_summary(self._backend)

    def residuals_summary(self, dataset: PolicyDataset) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Calcule les résidus de Pearson ``r_i^P`` et de déviance ``r_i^D`` sur ``dataset``.

        Args:
            dataset: Jeu de données non vide contenant les sinistres observés ``claim_number``.

        Returns:
            Tuple ``(tableau_statistiques, dictionnaire_details)``.

        Raises:
            UnfittedModelError: Si le modèle n'est pas encore entraîné.
            TypeError: Si ``dataset`` n'est pas un PolicyDataset.
            EmptyDatasetError: Si ``dataset`` est vide.
        """
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("PoissonGLMFrequencyModel must be fitted before calling residuals_summary()")
        if not isinstance(dataset, PolicyDataset):
            raise TypeError(f"dataset must be a PolicyDataset, got {type(dataset).__name__}")
        if dataset.size() == 0:
            raise EmptyDatasetError("cannot compute residuals on an empty PolicyDataset")
        y = np.asarray(self._observed_claim_numbers(dataset), dtype=np.float64)
        mu = np.maximum(np.asarray(self.predict(dataset), dtype=np.float64), 1e-12)
        return compute_residuals_summary(y, mu, float(self._backend["df_resid"]))

    def compare_nested(self, larger_model: PoissonGLMFrequencyModel) -> dict[str, float]:
        """Compare ce modèle restreint avec un modèle plus complet par test de déviance emboîté.

        Args:
            larger_model: Modèle GLM contenant davantage de paramètres.

        Returns:
            Dictionnaire des statistiques de test (Chi2 Poisson, Fisher Quasi-Poisson, AIC, BIC).

        Raises:
            UnfittedModelError: Si l'un des deux modèles n'est pas entraîné.
            TypeError: Si ``larger_model`` n'est pas un GLM non pénalisé par des splines.
            ValueError: Si les deux modèles ne sont pas ajustés sur les mêmes polices.
        """
        if not isinstance(larger_model, PoissonGLMFrequencyModel):
            raise TypeError(
                f"larger_model must be a PoissonGLMFrequencyModel, got {type(larger_model).__name__}"
            )
        if not self._is_fitted or self._backend is None or not larger_model._is_fitted or larger_model._backend is None:
            raise UnfittedModelError("Both models must be fitted before calling compare_nested()")
        if larger_model._backend.get("edf_total") is not None:
            raise TypeError("larger_model is a penalized GAM: compare models by cross-validation or AIC instead")
        return compare_nested_glm_backends(self._backend, larger_model._backend, larger_model.dispersion)

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence interne des hyperparamètres et des résultats appris."""
        if not (
            super()._rep_ok()
            and _is_real(self._alpha, 0.0)
            and _is_real(self._l1_ratio, 0.0, 1.0)
            and _is_int(self._max_iter, 1)
            and _is_real(self._tol, 0.0, low_open=True)
            and isinstance(getattr(self, "_include_interactions", False), bool)
            and _is_valid_interaction_terms(getattr(self, "_interaction_terms", None))
            and isinstance(getattr(self, "_include_quadratic_age", False), bool)
            and _is_real(getattr(self, "_min_category_exposure", 100.0), 0.0)
            and _is_valid_kept_category_levels(getattr(self, "_kept_category_levels", None))
            and _is_valid_category_groups(getattr(self, "_category_groups", None))
            and _is_valid_numeric_bins(getattr(self, "_numeric_bins", None))
        ):
            return False
        if not self._is_fitted:
            return self._backend is None and self.dispersion is None
        return (
            isinstance(self._backend, Mapping)
            and "beta" in self._backend
            and "balance_factor" in self._backend
            and _is_real(self.dispersion, 0.0, low_open=True)
        )
