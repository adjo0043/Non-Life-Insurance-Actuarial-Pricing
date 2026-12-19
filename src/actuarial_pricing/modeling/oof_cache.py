"""Cache disque sécurisé des scores de validation croisée et des prédictions hors pli."""

from __future__ import annotations

import hashlib
import json
import os
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Optional

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.modeling.base import ActuarialModel, FrequencyModel, SeverityModel
from actuarial_pricing.modeling.validation import (
    CrossValidationReport,
    build_cv_report,
    cross_validate_frequency_with_oof,
    cross_validate_model,
    out_of_fold_predictions,
)
from actuarial_pricing.preprocessing.transformers import FeatureTransformer

__all__ = [
    "build_cv_signature",
    "cached_cross_validate",
    "cached_cross_validate_with_oof",
    "cached_out_of_fold",
    "load_cached_oof_cv",
    "resolve_oof_cache_dir",
    "save_cached_oof_cv",
]

_INDICATOR_COLUMNS: tuple[str, ...] = (
    "flg_missing_ycf",
    "flg_driv_m_age",
    "flg_driv_y_age",
    "flg_veh_age",
)

_DIGEST_CACHE: weakref.WeakKeyDictionary[PolicyDataset, dict[tuple[Any, ...], str]] = weakref.WeakKeyDictionary()
_FOLDS_DIGEST_CACHE: weakref.WeakKeyDictionary[PolicyDataset, dict[tuple[Any, ...], str]] = weakref.WeakKeyDictionary()

def _canonicalize(value: Any) -> Any:
    """Normalise récursivement une structure arbitraire en objets JSON déterministes."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return [[str(k), _canonicalize(v)] for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))]
    if isinstance(value, (tuple, list)):
        return [_canonicalize(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_canonicalize(v) for v in value)
    if isinstance(value, np.ndarray):
        return _canonicalize(value.tolist())
    return repr(value)

def _dataset_digest(dataset: PolicyDataset, columns: Sequence[str] = ()) -> str:
    """Calcule une empreinte SHA-256 déterministe du jeu de données."""
    col_cache = getattr(dataset, "_col_cache", {})
    is_cache_map = isinstance(col_cache, Mapping)
    ind_key = tuple(
        (ind, id(col_cache[ind]))
        for ind in _INDICATOR_COLUMNS
        if is_cache_map and ind in col_cache
    )
    overridden_key = tuple(
        (col, id(col_cache[col]))
        for col in sorted(getattr(dataset, "_overridden_cols", ()))
        if is_cache_map and col in col_cache
    )
    cache_key = (getattr(dataset, "_mod_count", 0), tuple(columns), ind_key, overridden_key)
    bucket: Optional[dict[tuple[Any, ...], str]] = None
    try:
        bucket = _DIGEST_CACHE.setdefault(dataset, {})
    except TypeError:
        bucket = None
    if bucket is not None:
        cached = bucket.get(cache_key)
        if cached is not None:
            return cached

    h = hashlib.sha256()
    h.update(f"n={dataset.size()};".encode("utf-8"))
    h.update(np.ascontiguousarray(dataset.column_array("id"), dtype=np.int64).tobytes())
    for col in ("claim_number", "claim_amount", "admi_risk_exposure", "admi_risk_year"):
        h.update(np.ascontiguousarray(dataset.column_array(col)).tobytes())
    available = set(PolicyDataset.available_columns())
    for col in columns:
        if col in available:
            h.update(f"|col:{col}:".encode("utf-8"))
            arr = dataset.column_array(col)
            if arr.dtype.kind == "U":
                h.update(str(arr.dtype).encode("utf-8"))
                h.update(np.ascontiguousarray(arr).tobytes())
            elif arr.dtype.kind == "O":
                h.update("\n".join(str(v) for v in arr.tolist()).encode("utf-8"))
            else:
                h.update(np.ascontiguousarray(arr).tobytes())
    if is_cache_map:
        for ind in _INDICATOR_COLUMNS:
            if ind in col_cache:
                h.update(f"|cached:{ind}:".encode("utf-8"))
                h.update(np.ascontiguousarray(col_cache[ind]).tobytes())
    digest = h.hexdigest()
    if bucket is not None:
        bucket[cache_key] = digest
    return digest

def _transformer_spec(tr: FeatureTransformer) -> dict[str, Any]:
    """Décrit un transformateur par sa classe et ses paramètres de construction."""
    return {"class": f"{type(tr).__module__}.{type(tr).__qualname__}", "repr": repr(tr)}

_MODEL_CACHE_VERSIONS: Mapping[str, int] = {
    "PoissonGLMFrequencyModel": 2,
    "PoissonGAMFrequencyModel": 2,
    "PoissonRandomForestFrequencyModel": 2,
    "GBMFrequencyModel": 2,
    "BoostedGLMFrequencyModel": 2,
    "PoissonNeuralNetworkFrequencyModel": 2,
}


def _folds_digest(
    prepared_folds: Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]],
) -> str:
    """Calcule une empreinte SHA-256 déterministe d'une liste de plis préparés."""
    bucket: Optional[dict[tuple[Any, ...], str]] = None
    cache_key: Optional[tuple[Any, ...]] = None
    if prepared_folds:
        first_tr = prepared_folds[0][0]
        try:
            bucket = _FOLDS_DIGEST_CACHE.setdefault(first_tr, {})
            cache_key = tuple(
                (
                    id(tr),
                    getattr(tr, "_mod_count", 0),
                    id(va),
                    getattr(va, "_mod_count", 0),
                    id(vi),
                    len(vi),
                    int(vi[0]) if len(vi) else -1,
                    int(vi[-1]) if len(vi) else -1,
                )
                for tr, va, vi in prepared_folds
            )
        except TypeError:
            bucket = None
            cache_key = None
        if bucket is not None and cache_key is not None:
            cached = bucket.get(cache_key)
            if cached is not None:
                return cached

    h = hashlib.sha256()
    for train_fold, val_fold, val_idx in prepared_folds:
        va_arr = np.ascontiguousarray(np.asarray(val_idx, dtype=np.int64))
        h.update(va_arr.tobytes())
        h.update(np.ascontiguousarray(train_fold.column_array("id"), dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(val_fold.column_array("id"), dtype=np.int64).tobytes())
    digest = h.hexdigest()
    if bucket is not None and cache_key is not None:
        bucket[cache_key] = digest
    return digest


def _model_spec(
    model: ActuarialModel,
    *,
    ignore_hyperparams: frozenset[str] = frozenset(),
    dataset: Optional[PolicyDataset] = None,
) -> dict[str, Any]:
    """Décrit un modèle par sa classe, sa phase, ses variables, ses options et ses hyperparamètres."""
    hp = {k: v for k, v in model.hyperparameters.items() if k not in ignore_hyperparams}
    base_entry: Optional[dict[str, Any]] = None
    if model.base_model is not None:
        base_entry = {
            "spec": _model_spec(model.base_model, ignore_hyperparams=ignore_hyperparams, dataset=dataset),
            "training_years": sorted(int(y) for y in model.base_model.training_years),
            "repr": repr(model.base_model),
        }
        if dataset is not None and model.base_model.is_fitted:
            base_offset = np.ascontiguousarray(model._base_log_offset(dataset), dtype=np.float64)
            base_entry["offset_digest"] = hashlib.sha256(base_offset.tobytes()).hexdigest()
    spec: dict[str, Any] = {
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "model_version": int(_MODEL_CACHE_VERSIONS.get(type(model).__qualname__, 1)),
        "phase": model.phase.name,
        "features": list(model.features),
        "include_risk_year": bool(model.include_risk_year),
        "reference_prediction_year": int(model.reference_prediction_year),
        "base_model": base_entry,
        "hyperparameters": _canonicalize(hp),
    }
    if isinstance(model, FrequencyModel):
        spec["exposure_treatment"] = str(model.exposure_treatment)
    if isinstance(model, SeverityModel):
        spec["model_value_ratio"] = bool(model.model_value_ratio)
        spec["min_severity_floor"] = float(model.min_severity_floor)
    return spec

def resolve_oof_cache_dir(outdir: str | Path) -> Path:
    """Renvoie le dossier partagé `.cache_oof` sous le dossier racine des sorties.

    Args:
        outdir: Dossier de sortie ou sous-dossier servant à localiser la racine `outputs`.

    Returns:
        Chemin du répertoire `.cache_oof` associé.
    """
    resolved = Path(outdir).resolve()
    if resolved.name == "outputs" or (resolved / ".cache_oof").is_dir():
        return resolved / ".cache_oof"
    for anc in resolved.parents:
        if anc.name == "outputs" or (anc / ".cache_oof").is_dir():
            return anc / ".cache_oof"
    parent = resolved.parent if resolved.parent != resolved else resolved
    return parent / ".cache_oof"

def build_cv_signature(
    dataset: PolicyDataset,
    model: ActuarialModel,
    transformers: Sequence[FeatureTransformer],
    *,
    n_splits: int = 5,
    strategy: str = "stratified_kfold",
    random_state: Optional[int] = 42,
    ignore_hyperparams: frozenset[str] = frozenset(),
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
) -> str:
    """Construit la signature JSON canonique identifiant un passage de validation croisée.

    Args:
        dataset: Jeu de données d'entraînement.
        model: Modèle actuariel à évaluer.
        transformers: Séquence de transformateurs appliqués dans chaque pli.
        n_splits: Nombre de plis de validation croisée.
        strategy: Stratégie de découpage utilisée.
        random_state: Graine aléatoire du découpage, ou `None`.
        ignore_hyperparams: Noms d'hyperparamètres exclus de la signature.

    Returns:
        Chaîne JSON déterministe décrivant la configuration complète de la validation croisée.
    """
    payload = {
        "version": 1,
        "dataset_digest": _dataset_digest(dataset, columns=model.features),
        "n_splits": int(n_splits),
        "strategy": str(strategy),
        "random_state": None if random_state is None else int(random_state),
        "transformers": [_transformer_spec(tr) for tr in transformers],
        "model": _model_spec(model, ignore_hyperparams=ignore_hyperparams, dataset=dataset),
    }
    if prepared_folds is not None:
        payload["folds_digest"] = _folds_digest(prepared_folds)
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))

def _cache_paths(cache_dir: Path, model_key: str, signature: str) -> tuple[Path, Path]:
    """Renvoie les chemins (`.json`, `.npz`) d'une entrée de cache identifiée par sa signature."""
    sig_hash = hashlib.sha256(signature.encode("utf-8")).hexdigest()[:16]
    safe_key = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in model_key)
    stem = f"{safe_key}_{sig_hash}"
    return cache_dir / f"{stem}.json", cache_dir / f"{stem}.npz"

def save_cached_oof_cv(
    cache_dir: str | Path,
    model_key: str,
    signature: str,
    cv_report: CrossValidationReport,
    oof_predictions: Optional[np.ndarray] = None,
    fold_ids: Optional[np.ndarray] = None,
) -> Path:
    """Enregistre de façon atomique les scores par pli et, si présentes, les prédictions hors pli.

    Args:
        cache_dir: Répertoire de stockage du cache.
        model_key: Identifiant lisible du modèle utilisé comme préfixe de fichier.
        signature: Signature canonique de la validation croisée.
        cv_report: Rapport de validation croisée à enregistrer.
        oof_predictions: Prédictions hors pli optionnelles.
        fold_ids: Identifiants de pli associés aux prédictions hors pli.

    Returns:
        Chemin du fichier `.npz` sauvegardé.
    """
    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_path, data_path = _cache_paths(target_dir, model_key, signature)
    has_oof = oof_predictions is not None and fold_ids is not None
    arrays: dict[str, np.ndarray] = {
        "fold_scores": np.asarray(cv_report.fold_scores, dtype=np.float64),
    }
    if cv_report.fold_weights is not None:
        arrays["fold_weights"] = np.asarray(cv_report.fold_weights, dtype=np.float64)
    if has_oof:
        arrays["oof_predictions"] = np.asarray(oof_predictions, dtype=np.float64)
        arrays["fold_ids"] = np.asarray(fold_ids, dtype=np.int64)

    pid = os.getpid()
    tmp_npz = data_path.with_name(f"{data_path.stem}.tmp.{pid}.npz")
    tmp_json = meta_path.with_name(f"{meta_path.stem}.tmp.{pid}.json")
    np.savez(tmp_npz, **arrays)
    os.replace(tmp_npz, data_path)

    meta = {"signature": signature, "strategy": cv_report.strategy, "has_oof": bool(has_oof)}
    tmp_json.write_text(json.dumps(meta, ensure_ascii=True), encoding="utf-8")
    os.replace(tmp_json, meta_path)
    return data_path

def load_cached_oof_cv(
    cache_dir: str | Path,
    model_key: str,
    signature: str,
    *,
    expected_size: Optional[int] = None,
    require_oof: bool = False,
) -> Optional[tuple[CrossValidationReport, Optional[np.ndarray], Optional[np.ndarray]]]:
    """Charge le rapport de validation croisée et les prédictions hors pli si la signature correspond.

    Args:
        cache_dir: Répertoire de stockage du cache.
        model_key: Identifiant du modèle utilisé comme préfixe de fichier.
        signature: Signature canonique attendue.
        expected_size: Taille attendue des vecteurs hors pli, ou `None`.
        require_oof: Si `True`, ignore les entrées dépourvues de prédictions hors pli.

    Returns:
        Tuple `(cv_report, oof_predictions, fold_ids)` si l'entrée est valide, sinon `None`.
    """
    meta_path, data_path = _cache_paths(Path(cache_dir), model_key, signature)
    if not (meta_path.exists() and data_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("signature") != signature:
            return None
        has_oof = bool(meta.get("has_oof", False))
        if require_oof and not has_oof:
            return None
        with np.load(data_path, allow_pickle=False) as z:
            fold_scores = tuple(float(s) for s in z["fold_scores"].tolist())
            fold_weights = (
                tuple(float(w) for w in z["fold_weights"].tolist())
                if "fold_weights" in z.files
                else None
            )
            report = build_cv_report(
                fold_scores,
                strategy=str(meta.get("strategy", "stratified_kfold")),
                fold_weights=fold_weights,
            )
            oof: Optional[np.ndarray] = None
            fids: Optional[np.ndarray] = None
            if has_oof:
                oof = np.array(z["oof_predictions"], dtype=np.float64, copy=True)
                fids = np.array(z["fold_ids"], dtype=np.int64, copy=True)
                if expected_size is not None and (oof.shape != (expected_size,) or fids.shape != (expected_size,)):
                    return None
                if not (np.all(np.isfinite(oof)) and np.all(fids >= 0)):
                    return None
                oof.setflags(write=False)
                fids.setflags(write=False)
            return report, oof, fids
    except Exception:
        return None

def cached_cross_validate(
    model: FrequencyModel,
    dataset: PolicyDataset,
    *,
    cache_dir: Optional[str | Path],
    model_key: str,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    strategy: str = "stratified_kfold",
    random_state: Optional[int] = 42,
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
    ignore_hyperparams: frozenset[str] = frozenset(),
) -> CrossValidationReport:
    """Renvoie le `CrossValidationReport` depuis le cache si possible, sinon le calcule et le mémorise.

    Args:
        model: Modèle de fréquence à évaluer.
        dataset: Jeu de données d'entraînement.
        cache_dir: Répertoire du cache disque, ou `None` pour désactiver le cache.
        model_key: Identifiant du modèle dans le cache.
        n_splits: Nombre de plis de validation croisée.
        transformers: Transformateurs ajustés dans chaque pli.
        strategy: Stratégie de découpage (`"stratified_kfold"` ou `"forward_temporal"`).
        random_state: Graine aléatoire du découpage, ou `None`.
        prepared_folds: Plis déjà découpés et transformés.
        ignore_hyperparams: Noms d'hyperparamètres exclus de la clé de cache.

    Returns:
        Objet `CrossValidationReport` contenant les scores par pli.
    """
    if strategy != "stratified_kfold":
        if cache_dir is not None:
            sig = build_cv_signature(
                dataset, model, transformers,
                n_splits=n_splits, strategy=strategy, random_state=random_state, ignore_hyperparams=ignore_hyperparams,
            )
            hit = load_cached_oof_cv(cache_dir, model_key, sig, expected_size=dataset.size(), require_oof=False)
            if hit is not None:
                return hit[0]
            report = cross_validate_model(
                model, dataset, n_splits=n_splits, transformers=transformers,
                strategy=strategy, random_state=random_state, prepared_folds=prepared_folds,
            )
            save_cached_oof_cv(cache_dir, model_key, sig, report)
            return report
        return cross_validate_model(
            model, dataset, n_splits=n_splits, transformers=transformers,
            strategy=strategy, random_state=random_state, prepared_folds=prepared_folds,
        )
    if cache_dir is not None:
        sig = build_cv_signature(
            dataset, model, transformers,
            n_splits=n_splits, strategy=strategy, random_state=random_state, ignore_hyperparams=ignore_hyperparams,
            prepared_folds=prepared_folds,
        )
        hit = load_cached_oof_cv(cache_dir, model_key, sig, expected_size=dataset.size(), require_oof=False)
        if hit is not None:
            return hit[0]
        report, oof, fids = cross_validate_frequency_with_oof(
            model, dataset, n_splits=n_splits, transformers=transformers,
            random_state=random_state, prepared_folds=prepared_folds,
        )
        save_cached_oof_cv(cache_dir, model_key, sig, report, oof, fids)
        return report
    report, _, _ = cross_validate_frequency_with_oof(
        model, dataset, n_splits=n_splits, transformers=transformers,
        random_state=random_state, prepared_folds=prepared_folds,
    )
    return report

def cached_cross_validate_with_oof(
    model: FrequencyModel,
    dataset: PolicyDataset,
    *,
    cache_dir: Optional[str | Path],
    model_key: str,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    random_state: Optional[int] = 42,
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
    ignore_hyperparams: frozenset[str] = frozenset(),
) -> tuple[CrossValidationReport, np.ndarray, np.ndarray]:
    """Renvoie le rapport de validation croisée et les prédictions hors pli via le cache disque.

    Args:
        model: Modèle de fréquence à évaluer.
        dataset: Jeu de données d'entraînement.
        cache_dir: Répertoire du cache disque, ou `None` pour désactiver le cache.
        model_key: Identifiant du modèle dans le cache.
        n_splits: Nombre de plis de validation croisée stratifiée.
        transformers: Transformateurs ajustés dans chaque pli.
        random_state: Graine aléatoire du découpage, ou `None`.
        prepared_folds: Plis déjà découpés et transformés.
        ignore_hyperparams: Noms d'hyperparamètres exclus de la clé de cache.

    Returns:
        Tuple `(cv_report, oof_predictions, fold_ids)`.
    """
    if cache_dir is not None:
        sig = build_cv_signature(
            dataset, model, transformers,
            n_splits=n_splits, strategy="stratified_kfold", random_state=random_state, ignore_hyperparams=ignore_hyperparams,
            prepared_folds=prepared_folds,
        )
        hit = load_cached_oof_cv(cache_dir, model_key, sig, expected_size=dataset.size(), require_oof=True)
        if hit is not None and hit[1] is not None and hit[2] is not None:
            return hit[0], hit[1], hit[2]
        report, oof, fids = cross_validate_frequency_with_oof(
            model, dataset, n_splits=n_splits, transformers=transformers,
            random_state=random_state, prepared_folds=prepared_folds,
        )
        save_cached_oof_cv(cache_dir, model_key, sig, report, oof, fids)
        return report, oof, fids
    return cross_validate_frequency_with_oof(
        model, dataset, n_splits=n_splits, transformers=transformers,
        random_state=random_state, prepared_folds=prepared_folds,
    )

def cached_out_of_fold(
    model: FrequencyModel,
    dataset: PolicyDataset,
    *,
    cache_dir: Optional[str | Path],
    model_key: str,
    n_splits: int = 5,
    transformers: Sequence[FeatureTransformer] = (),
    random_state: Optional[int] = 42,
    prepared_folds: Optional[Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]]] = None,
    ignore_hyperparams: frozenset[str] = frozenset(),
) -> tuple[np.ndarray, np.ndarray]:
    """Renvoie les prédictions hors pli et les indices de pli depuis le cache ou après calcul.

    Args:
        model: Modèle de fréquence à évaluer.
        dataset: Jeu de données d'entraînement.
        cache_dir: Répertoire du cache disque, ou `None` pour désactiver le cache.
        model_key: Identifiant du modèle dans le cache.
        n_splits: Nombre de plis de validation croisée stratifiée.
        transformers: Transformateurs ajustés dans chaque pli.
        random_state: Graine aléatoire du découpage, ou `None`.
        prepared_folds: Plis déjà découpés et transformés.
        ignore_hyperparams: Noms d'hyperparamètres exclus de la clé de cache.

    Returns:
        Tuple `(oof_predictions, fold_ids)`.
    """
    if cache_dir is not None:
        sig = build_cv_signature(
            dataset, model, transformers,
            n_splits=n_splits, strategy="stratified_kfold", random_state=random_state, ignore_hyperparams=ignore_hyperparams,
            prepared_folds=prepared_folds,
        )
        hit = load_cached_oof_cv(cache_dir, model_key, sig, expected_size=dataset.size(), require_oof=True)
        if hit is not None and hit[1] is not None and hit[2] is not None:
            return hit[1], hit[2]
        report, oof, fids = cross_validate_frequency_with_oof(
            model, dataset, n_splits=n_splits, transformers=transformers,
            random_state=random_state, prepared_folds=prepared_folds,
        )
        save_cached_oof_cv(cache_dir, model_key, sig, report, oof, fids)
        return oof, fids
    return out_of_fold_predictions(
        model, dataset, n_splits=n_splits, transformers=transformers,
        random_state=random_state, prepared_folds=prepared_folds,
    )
