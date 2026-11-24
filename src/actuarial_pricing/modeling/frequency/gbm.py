"""Gradient boosting de Poisson pour la fréquence des sinistres, avec l'exposition en offset."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal, Optional, Self

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import PHASE_FEATURES, ActuarialModel, FrequencyModel, cumulative_phase_features
from actuarial_pricing.modeling.frequency._tree_features import (
    TreeFeatureMixin,
    _PoissonDevianceScorer,
    ids_digest,
    mean_poisson_deviance,
)

__all__ = ["GBMFrequencyModel"]

# Paramètre de la loi a priori Gamma(gamma, gamma) de la correction d'une feuille (valeur 1).
_LEAF_PRIOR_GAMMA: Final[float] = 1.0
_BACKENDS: Final[tuple[str, ...]] = ("sklearn", "lightgbm")
_PRED_CHUNK_SIZE: Final[int] = 8192


def _is_int(x: object, minimum: int = 0) -> bool:
    """Renvoie True si x est un entier supérieur ou égal à minimum (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(x: object, low: float = -math.inf, high: float = math.inf, *, low_open: bool = False, high_open: bool = False) -> bool:
    """Renvoie True si x est un réel fini compris dans les bornes indiquées."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and (x < high if high_open else x <= high)


def _leaf_corrections(leaf: np.ndarray, y: np.ndarray, mu: np.ndarray, n_nodes: int) -> np.ndarray:
    """Calcule la correction du score de chaque feuille : log((gamma + sinistres) / (gamma + sinistres prédits))."""
    claims = np.bincount(leaf, weights=y, minlength=n_nodes)
    expected = np.bincount(leaf, weights=mu, minlength=n_nodes)
    return np.log((_LEAF_PRIOR_GAMMA + claims) / (_LEAF_PRIOR_GAMMA + expected))


def _stratified_holdout(y: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Renvoie un masque des polices tenues à l'écart, avec la même part de polices sinistrées."""
    held = np.zeros(y.size, dtype=bool)
    for group in (np.flatnonzero(y > 0.0), np.flatnonzero(y <= 0.0)):
        if group.size >= 2:
            k = min(max(1, int(round(fraction * group.size))), group.size - 1)
            held[rng.choice(group, size=k, replace=False)] = True
    return held


def _boosted_score(initial: float, trees: Sequence[DecisionTreeRegressor], steps: Sequence[np.ndarray], x: np.ndarray) -> np.ndarray:
    """Calcule le score (logarithme de la fréquence par unité de volume) avant équilibrage."""
    n = x.shape[0]
    score = np.full(n, initial, dtype=np.float64)
    if n <= _PRED_CHUNK_SIZE:
        for tree, step in zip(trees, steps):
            score += step[tree.apply(x, check_input=False)]
        return score
    for c0 in range(0, n, _PRED_CHUNK_SIZE):
        c1 = min(c0 + _PRED_CHUNK_SIZE, n)
        xc = x[c0:c1]
        sc = score[c0:c1]
        for tree, step in zip(trees, steps):
            sc += step[tree.apply(xc, check_input=False)]
    return score


class GBMFrequencyModel(TreeFeatureMixin, FrequencyModel):
    """Gradient boosting de Poisson à lien logarithmique pour la fréquence.

    Args:
        phase: Phase de modélisation.
        features: Variables explicatives (toutes celles jusqu'à la phase par défaut).
        n_estimators: Nombre maximal d'arbres (>= 1).
        learning_rate: Taux d'apprentissage dans (0, 1].
        interaction_depth: Nombre de coupures par arbre (>= 1) ; 1 donne un modèle additif.
        min_child_samples: Nombre minimal de polices par feuille (>= 1).
        subsample: Part des polices tirée sans remise pour chaque arbre, dans (0, 1].
        validation_fraction: Part des polices tenue à l'écart pour choisir le nombre d'arbres, dans (0, 1).
        n_iter_no_change: Arrêt après ce nombre d'arbres sans amélioration sur la part tenue à l'écart (None : jamais).
        random_state: Graine aléatoire (>= 0 ou None).
        include_risk_year: Si True, ajoute l'exercice comme variable.
        reference_prediction_year: Exercice appliqué aux polices d'un exercice absent de l'apprentissage.
        base_model: Modèle d'une phase précédente utilisé en offset.
        backend: Moteur d'entraînement (``"sklearn"`` par défaut ou ``"lightgbm"``).

    Raises:
        ValueError: Si un hyperparamètre est invalide.
    """

    objective: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _backend: Optional[Mapping[str, Any]]
    _engine: str

    def __init__(
        self,
        phase: ModelingPhase,
        features: Optional[Sequence[str]] = None,
        *,
        n_estimators: int = 3000,
        learning_rate: float = 0.01,
        interaction_depth: int = 2,
        min_child_samples: int = 500,
        subsample: float = 0.5,
        validation_fraction: float = 0.2,
        n_iter_no_change: Optional[int] = None,
        random_state: Optional[int] = None,
        include_risk_year: bool = True,
        reference_prediction_year: int = 2024,
        base_model: Optional[ActuarialModel] = None,
        backend: Literal["sklearn", "lightgbm"] = "sklearn",
    ) -> None:
        if features is None and isinstance(phase, ModelingPhase):
            features = cumulative_phase_features(phase) if base_model is None else PHASE_FEATURES[phase]
        super().__init__(phase, features, include_risk_year=include_risk_year, reference_prediction_year=reference_prediction_year, base_model=base_model)
        self._n_estimators = n_estimators
        self._learning_rate = learning_rate
        self._interaction_depth = interaction_depth
        self._min_child_samples = min_child_samples
        self._subsample = subsample
        self._validation_fraction = validation_fraction
        self._n_iter_no_change = n_iter_no_change
        self._random_state = random_state
        self._engine = backend
        self._backend = None
        if not self._rep_ok():
            raise ValueError(f"invalid hyperparameters for {type(self).__name__}")

    @property
    def interaction_depth(self) -> int:
        """Nombre de coupures par arbre."""
        return self._interaction_depth

    @property
    def backend(self) -> str:
        """Moteur d'entraînement sélectionné (``"sklearn"`` ou ``"lightgbm"``)."""
        return self._engine

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Renvoie les hyperparamètres du boosting."""
        return {
            "n_estimators": self._n_estimators,
            "learning_rate": self._learning_rate,
            "interaction_depth": self._interaction_depth,
            "min_child_samples": self._min_child_samples,
            "subsample": self._subsample,
            "validation_fraction": self._validation_fraction,
            "n_iter_no_change": self._n_iter_no_change,
            "random_state": self._random_state,
            "backend": self._engine,
        }

    def _require_fitted(self) -> Mapping[str, Any]:
        """Renvoie les résultats appris ou lève une erreur si le modèle n'est pas ajusté."""
        if not self._is_fitted or self._backend is None:
            raise UnfittedModelError("GBMFrequencyModel must be fitted first")
        return self._backend

    @staticmethod
    def _raw_score(be: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
        """Calcule le score brut avant équilibrage global selon le moteur ajusté."""
        booster = be.get("lgb_booster")
        if booster is not None:
            return be["initial_score"] + np.asarray(
                booster.predict(x, raw_score=True, num_iteration=be["best_iteration"]),
                dtype=np.float64,
            )
        return _boosted_score(be["initial_score"], be["trees"], be["steps"], x)

    def _unit_frequency(self, x: np.ndarray) -> np.ndarray:
        """Renvoie la fréquence annuelle prédite, équilibre global compris."""
        be = self._require_fitted()
        return be["balance_factor"] * np.exp(np.clip(self._raw_score(be, x), -30.0, 30.0))

    def _fit_lightgbm(
        self,
        prepared_dataset: PolicyDataset,
        schema: dict[str, Any],
        x: np.ndarray,
        y: np.ndarray,
        volumes: np.ndarray,
        held: np.ndarray,
        xf: np.ndarray,
        yf: np.ndarray,
        vf: np.ndarray,
        xv: np.ndarray,
        yv: np.ndarray,
        vv: np.ndarray,
        initial: float,
        rng: np.random.Generator,
    ) -> Self:
        """Ajuste le gradient boosting de Poisson via ``lightgbm``."""
        import lightgbm as lgb

        scorer_f = _PoissonDevianceScorer(yf)
        const_f = (scorer_f.y_log_y - scorer_f.sum_y) / max(scorer_f.n, 1)
        dtrain = lgb.Dataset(
            xf,
            label=yf,
            init_score=np.log(vf) + initial,
            feature_name=list(schema["columns"]),
            free_raw_data=False,
        )
        valid_sets = [dtrain]
        valid_names = ["fit"]
        has_valid = yv.size > 0
        if has_valid:
            scorer_v = _PoissonDevianceScorer(yv)
            const_v = (scorer_v.y_log_y - scorer_v.sum_y) / max(scorer_v.n, 1)
            dvalid = lgb.Dataset(
                xv,
                label=yv,
                init_score=np.log(vv) + initial,
                reference=dtrain,
                free_raw_data=False,
            )
            valid_sets.append(dvalid)
            valid_names.append("valid")
            best_dev_init = scorer_v.from_mu(vv * math.exp(max(min(initial, 30.0), -30.0)))
        else:
            const_v = const_f
            best_dev_init = scorer_f.from_mu(vf * math.exp(max(min(initial, 30.0), -30.0)))

        params: dict[str, Any] = {
            "objective": "poisson",
            "metric": "poisson",
            "learning_rate": float(self._learning_rate),
            "num_leaves": int(self._interaction_depth + 1),
            "max_depth": -1,
            "min_child_samples": int(self._min_child_samples),
            "subsample": float(self._subsample),
            "subsample_freq": 1 if self._subsample < 1.0 else 0,
            "seed": int(rng.integers(0, 2**31 - 1)),
            "num_threads": 1,
            "verbose": -1,
            "deterministic": True,
        }
        evals_result: dict[str, dict[str, list[float]]] = {}
        state: dict[str, Any] = {"best": 0, "best_dev": best_dev_init}
        patience = self._n_iter_no_change

        def _early_stop(env: Any) -> None:
            it = env.iteration + 1
            metric_key = "valid" if has_valid else "fit"
            const_key = const_v if has_valid else const_f
            for _, name, val, _ in env.evaluation_result_list:
                if name == "poisson" and _ == metric_key:
                    dev_cur = float(2.0 * (val + const_key))
                    if dev_cur < state["best_dev"]:
                        state["best"] = it
                        state["best_dev"] = dev_cur
                    elif patience is not None and it - state["best"] >= patience:
                        raise lgb.EarlyStopException(max(state["best"] - 1, 0), env.evaluation_result_list)

        callbacks: list[Any] = [lgb.record_evaluation(evals_result)]
        if patience is not None:
            callbacks.append(_early_stop)

        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=int(self._n_estimators),
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )
        fit_losses = evals_result["fit"]["poisson"]
        dev_fit = np.array([2.0 * (v + const_f) for v in fit_losses], dtype=np.float64)
        if has_valid:
            val_losses = evals_result["valid"]["poisson"]
            dev_valid = np.array([2.0 * (v + const_v) for v in val_losses], dtype=np.float64)
        else:
            dev_valid = dev_fit.copy()
        n_run = int(dev_valid.size)
        if patience is None:
            best = max(int(np.argmin(dev_valid)) + 1, 1) if dev_valid[int(np.argmin(dev_valid))] < best_dev_init else 1
        else:
            best = max(int(state["best"]), 1)

        best_score = initial + np.asarray(booster.predict(x, raw_score=True, num_iteration=best), dtype=np.float64)
        mu_raw = volumes * np.exp(np.clip(best_score, -30.0, 30.0))
        balance = float(y.sum() / mu_raw.sum())
        dev_fit.flags.writeable = False
        dev_valid.flags.writeable = False
        path = {"fit": dev_fit, "validation": dev_valid}
        backend = {
            **schema,
            "engine": "lightgbm",
            "initial_score": initial,
            "trees": (),
            "steps": (),
            "lgb_booster": booster,
            "best_iteration": best,
            "n_iterations_run": n_run,
            "validation_mean_deviance": float(dev_valid[best - 1]),
            "deviance_path": MappingProxyType(path),
            "balance_factor": balance,
            "train_mean_deviance": mean_poisson_deviance(y, balance * mu_raw),
            "n_obs": int(y.size),
            "ids_digest": ids_digest(prepared_dataset),
        }
        return self._fitted_copy(prepared_dataset, _backend=MappingProxyType(backend))

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le boosting et choisit le nombre d'arbres sur la part tenue à l'écart."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit GBMFrequencyModel")
        volumes = self._volume(prepared_dataset)
        rng = np.random.default_rng(self._random_state)
        held = _stratified_holdout(y, self._validation_fraction, rng)
        # L'encodage des modalités n'utilise pas les sinistres de la part qui choisit le nombre d'arbres.
        fit_rows = np.flatnonzero(~held)
        schema = self._learn_schema(prepared_dataset.subset_by_indices(fit_rows), y[fit_rows], volumes[fit_rows])
        x = self._encode(prepared_dataset, schema, fitting=True)
        xf, yf, vf = x[~held], y[~held], volumes[~held]
        xv, yv, vv = x[held], y[held], volumes[held]
        initial = math.log(yf.sum() / vf.sum())
        if self._engine == "lightgbm":
            return self._fit_lightgbm(
                prepared_dataset, schema, x, y, volumes, held, xf, yf, vf, xv, yv, vv, initial, rng,
            )

        score_f, score_v = np.full(yf.size, initial), np.full(yv.size, initial)
        n_bag = max(1, int(round(self._subsample * yf.size)))
        trees: list[DecisionTreeRegressor] = []
        steps: list[np.ndarray] = []
        dev_fit, dev_valid = [], []
        scorer_f = _PoissonDevianceScorer(yf)
        scorer_v = _PoissonDevianceScorer(yv) if yv.size > 0 else scorer_f
        buf_v = np.empty_like(vv, dtype=np.float64) if yv.size > 0 else np.empty(0, dtype=np.float64)
        mu_f = vf * np.exp(np.clip(score_f, -30.0, 30.0))
        best, best_dev = 0, (
            scorer_v.from_log_rate(score_v, vv, buf=buf_v)
            if yv.size > 0
            else scorer_f.from_mu(mu_f)
        )
        best_score_f = score_f.copy()
        best_score_v = score_v.copy()
        for m in range(self._n_estimators):
            bag = rng.choice(yf.size, size=n_bag, replace=False)
            tree = DecisionTreeRegressor(max_leaf_nodes=self._interaction_depth + 1, min_samples_leaf=self._min_child_samples, random_state=int(rng.integers(0, 2**31 - 1)))
            tree.fit(xf[bag], yf[bag] - mu_f[bag])
            leaf_f = tree.apply(xf, check_input=False)
            step = self._learning_rate * _leaf_corrections(leaf_f[bag], yf[bag], mu_f[bag], tree.tree_.node_count)
            step.flags.writeable = False
            score_f += step[leaf_f]
            if yv.size > 0:
                score_v += step[tree.apply(xv, check_input=False)]
            mu_f = vf * np.exp(np.clip(score_f, -30.0, 30.0))
            trees.append(tree)
            steps.append(step)
            dev_fit.append(scorer_f.from_mu(mu_f))
            dev_valid.append(
                scorer_v.from_log_rate(score_v, vv, buf=buf_v)
                if yv.size > 0
                else dev_fit[-1]
            )
            if dev_valid[-1] < best_dev:
                best, best_dev = m + 1, dev_valid[-1]
                best_score_f = score_f.copy()
                best_score_v = score_v.copy()
            elif m == 0:
                best_score_f = score_f.copy()
                best_score_v = score_v.copy()
            elif self._n_iter_no_change is not None and m + 1 - best >= self._n_iter_no_change:
                break
        best = max(best, 1)
        best_score = np.empty(x.shape[0], dtype=np.float64)
        best_score[~held] = best_score_f
        best_score[held] = best_score_v
        mu_raw = volumes * np.exp(np.clip(best_score, -30.0, 30.0))
        balance = float(y.sum() / mu_raw.sum())
        path = {"fit": np.array(dev_fit), "validation": np.array(dev_valid)}
        for arr in path.values():
            arr.flags.writeable = False
        backend = {
            **schema,
            "engine": "sklearn",
            "initial_score": initial,
            "trees": tuple(trees[:best]),
            "steps": tuple(steps[:best]),
            "lgb_booster": None,
            "best_iteration": best,
            "n_iterations_run": len(trees),
            "validation_mean_deviance": float(dev_valid[best - 1]),
            "deviance_path": MappingProxyType(path),
            "balance_factor": balance,
            "train_mean_deviance": mean_poisson_deviance(y, balance * mu_raw),
            "n_obs": int(y.size),
            "ids_digest": ids_digest(prepared_dataset),
        }
        return self._fitted_copy(prepared_dataset, _backend=MappingProxyType(backend))

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit le nombre attendu de sinistres pour chaque police."""
        be = self._require_fitted()
        x = self._encode(dataset, be, fitting=False)
        eta = self._raw_score(be, x) + self._total_log_offset(dataset)
        return be["balance_factor"] * np.exp(np.clip(eta, -30.0, 30.0))

    def deviance_path(self) -> pd.DataFrame:
        """Renvoie la déviance moyenne après chaque arbre, sur la part ajustée et sur la part tenue à l'écart.

        Returns:
            Tableau n_trees, fit_mean_deviance, validation_mean_deviance.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        path = self._require_fitted()["deviance_path"]
        return pd.DataFrame({"n_trees": np.arange(1, path["fit"].size + 1), "fit_mean_deviance": path["fit"], "validation_mean_deviance": path["validation"]})

    def relative_influence(self) -> pd.DataFrame:
        """Mesure l'influence relative de chaque variable : baisse des moindres carrés due à ses coupures, sommée sur les arbres.

        Returns:
            Tableau feature, relative_influence (en %), trié par influence.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        be = self._require_fitted()
        if be.get("lgb_booster") is not None:
            total = np.asarray(
                be["lgb_booster"].feature_importance(importance_type="gain", iteration=be["best_iteration"]),
                dtype=np.float64,
            )
        else:
            total = np.sum([t.tree_.compute_feature_importances(normalize=False) for t in be["trees"]], axis=0)
        share = 100.0 * total / max(float(total.sum()), 1e-300)
        return pd.DataFrame({"feature": be["columns"], "relative_influence": share}).sort_values("relative_influence", ascending=False).reset_index(drop=True)

    def _rep_ok(self) -> bool:
        """Vérifie les hyperparamètres du boosting puis ceux de la classe parente."""
        if not (
            _is_int(getattr(self, "_n_estimators", 1), 1)
            and _is_real(getattr(self, "_learning_rate", 0.1), 0.0, 1.0, low_open=True)
            and _is_int(getattr(self, "_interaction_depth", 1), 1)
            and _is_int(getattr(self, "_min_child_samples", 1), 1)
            and _is_real(getattr(self, "_subsample", 0.5), 0.0, 1.0, low_open=True)
            and _is_real(getattr(self, "_validation_fraction", 0.2), 0.0, 1.0, low_open=True, high_open=True)
            and (getattr(self, "_n_iter_no_change", None) is None or _is_int(self._n_iter_no_change, 1))
            and (getattr(self, "_random_state", None) is None or _is_int(self._random_state, 0))
            and getattr(self, "_engine", "sklearn") in _BACKENDS
        ):
            return False
        if not super()._rep_ok():
            return False
        backend = getattr(self, "_backend", None)
        if not self._is_fitted:
            return backend is None
        if not (isinstance(backend, Mapping) and backend.get("balance_factor", 0.0) > 0.0):
            return False
        if backend.get("lgb_booster") is not None:
            return _is_int(backend.get("best_iteration", 0), 1)
        return len(backend.get("trees", ())) == backend.get("best_iteration", -1) >= 1
