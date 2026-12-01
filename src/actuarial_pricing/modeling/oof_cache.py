"""Cache disque sûr des scores de validation croisée et des prédictions hors pli (P3)."""

from __future__ import annotations

import hashlib
import json
import os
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
    """Empreinte SHA-256 déterministe du jeu de données (polices, cibles, variables et indicateurs en cache)."""
    h = hashlib.sha256()
    h.update(f"n={dataset.size()};".encode("utf-8"))
    h.update(np.ascontiguousarray(dataset.column_array("id"), dtype=np.int64).tobytes())
    for col in ("claim_number", "admi_risk_exposure", "admi_risk_year"):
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
    col_cache = getattr(dataset, "_col_cache", {})
    if isinstance(col_cache, Mapping):
        for ind in _INDICATOR_COLUMNS:
            if ind in col_cache:
                h.update(f"|cached:{ind}:".encode("utf-8"))
                h.update(np.ascontiguousarray(col_cache[ind]).tobytes())
    return h.hexdigest()


def _transformer_spec(tr: FeatureTransformer) -> dict[str, Any]:
    """Décrit un transformateur par sa classe et ses paramètres de construction."""
    return {"class": f"{type(tr).__module__}.{type(tr).__qualname__}", "repr": repr(tr)}


def _model_spec(
    model: ActuarialModel,
    *,
    ignore_hyperparams: frozenset[str] = frozenset(),
    dataset: Optional[PolicyDataset] = None,
) -> dict[str, Any]:
    """Décrit un modèle par sa classe, sa phase, ses variables, ses options de base et ses hyperparamètres."""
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
    """Renvoie le dossier partagé ``.cache_oof`` sous le dossier racine des sorties."""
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
) -> str:
    """Calcule la signature canonique SHA-256 identifiant un passage de validation croisée."""
    payload = {
        "version": 1,
        "dataset_digest": _dataset_digest(dataset, columns=model.features),
        "n_splits": int(n_splits),
        "strategy": str(strategy),
        "random_state": None if random_state is None else int(random_state),
        "transformers": [_transformer_spec(tr) for tr in transformers],
        "model": _model_spec(model, ignore_hyperparams=ignore_hyperparams, dataset=dataset),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _cache_paths(cache_dir: Path, model_key: str, signature: str) -> tuple[Path, Path]:
    """Renvoie les chemins (.json, .npz) d'une entrée de cache identifiée par sa signature."""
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
    """Enregistre de façon atomique les scores par pli et, si présentes, les prédictions hors pli."""
    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_path, data_path = _cache_paths(target_dir, model_key, signature)
    has_oof = oof_predictions is not None and fold_ids is not None
    arrays: dict[str, np.ndarray] = {
        "fold_scores": np.asarray(cv_report.fold_scores, dtype=np.float64),
    }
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
    """Charge le rapport de CV et les prédictions hors pli si la signature correspond exactement."""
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
            report = build_cv_report(fold_scores, strategy=str(meta.get("strategy", "stratified_kfold")))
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
    """Renvoie le ``CrossValidationReport`` depuis le cache si possible, sinon calcule CV et OOF."""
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
    """Renvoie ``(CrossValidationReport, oof_predictions, fold_ids)`` via le cache s'il contient l'OOF."""
    if cache_dir is not None:
        sig = build_cv_signature(
            dataset, model, transformers,
            n_splits=n_splits, strategy="stratified_kfold", random_state=random_state, ignore_hyperparams=ignore_hyperparams,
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
    """Renvoie ``(oof_predictions, fold_ids)`` depuis le cache si disponible, sinon calcule et mémorise."""
    if cache_dir is not None:
        sig = build_cv_signature(
            dataset, model, transformers,
            n_splits=n_splits, strategy="stratified_kfold", random_state=random_state, ignore_hyperparams=ignore_hyperparams,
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
