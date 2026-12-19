"""Construction de matrices de features natives pour arbres et réseaux (sans constante)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.modeling.base import NUMERIC_FEATURES

_RARE = "_RARE_OR_UNSEEN_"
_MISSING = "_MISSING_"


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Médiane pondérée d'un vecteur de valeurs."""
    mask = np.isfinite(values)
    if not np.any(mask):
        return 0.0
    v = values[mask]
    w = np.maximum(weights[mask], 0.0)
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = np.cumsum(w)
    total = float(cum[-1])
    if total <= 0.0:
        return float(np.median(v))
    idx = int(np.searchsorted(cum, 0.5 * total))
    return float(v[min(idx, v.size - 1)])


def _geo_series(dataset: PolicyDataset, granularity: str) -> pd.Series:
    """Retourne la série géographique selon la granularité demandée."""
    col = {"region": "geo_region_fr", "province": "geo_province_fr", "postcode": "geo_postcode_2digits"}.get(
        granularity, "geo_postcode_2digits"
    )
    try:
        raw = dataset.column_array(col)
    except Exception:
        raw = dataset.column_array("geo_postcode_2digits")
    return pd.Series(raw).astype(str)


@dataclass
class TreeFeatureLearner:
    """Apprend et applique un encodage natif pour arbres (NaN conservés ou imputés)."""

    features: Sequence[str]
    include_risk_year: bool
    reference_year: int
    geo_granularity: str
    min_level_claims: float
    continuous_forms: Mapping[str, str]
    backend: str = "lightgbm"
    allow_nan: bool = True

    def __post_init__(self) -> None:
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.categories: dict[str, list[str]] = {}
        self.medians: dict[str, float] = {}
        self._fitted = False

    def _prepare_raw(self, dataset: PolicyDataset) -> pd.DataFrame:
        data: dict[str, pd.Series] = {}
        for col in self.features:
            if col == "admi_risk_year":
                data[col] = pd.Series(dataset.column_array(col)).astype(str)
            elif col == "geo_postcode_2digits":
                data[col] = _geo_series(dataset, self.geo_granularity)
            elif col in NUMERIC_FEATURES or col.startswith("flg_"):
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                data[col] = pd.Series(arr)
            else:
                raw = dataset.column_array(col)
                data[col] = pd.Series(raw).astype(str)
        df = pd.DataFrame(data)
        for col in list(df.columns):
            form = self.continuous_forms.get(col, "lin")
            if col in NUMERIC_FEATURES and form == "log":
                x = df[col].to_numpy(dtype=np.float64)
                df[col] = np.log(np.clip(x, 1e-12, None))
            elif col in NUMERIC_FEATURES and form == "quad":
                x = df[col].to_numpy(dtype=np.float64)
                df[col + "_quad"] = x * x
        return df

    def fit(self, dataset: PolicyDataset, weights: np.ndarray) -> "TreeFeatureLearner":
        df = self._prepare_raw(dataset)
        w = np.asarray(weights, dtype=np.float64)
        self.cat_cols = []
        self.num_cols = []
        self.categories = {}
        self.medians = {}
        for col in df.columns:
            if col in NUMERIC_FEATURES or col.startswith("flg_") or col.endswith("_quad"):
                self.num_cols.append(col)
                vals = df[col].to_numpy(dtype=np.float64)
                self.medians[col] = _weighted_median(vals, w)
            else:
                self.cat_cols.append(col)
                s = df[col].fillna(_MISSING).astype(str)
                tmp = pd.DataFrame({"v": s.to_numpy(), "w": w})
                agg = tmp.groupby("v")["w"].sum()
                kept = sorted([k for k, v in agg.items() if v >= self.min_level_claims])
                if not kept:
                    kept = sorted(agg.index.tolist())
                mapping = {k: (k if k in kept else _RARE) for k in agg.index}
                mapped = s.map(mapping).fillna(_RARE)
                self.categories[col] = sorted(set(mapped.tolist()) | {_RARE})
        self._fitted = True
        return self

    def transform(self, dataset: PolicyDataset) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("TreeFeatureLearner must be fitted first")
        df = self._prepare_raw(dataset)
        for col in self.cat_cols:
            s = df[col].fillna(_MISSING).astype(str)
            cats = set(self.categories.get(col, []))
            s = s.where(s.isin(cats), _RARE)
            df[col] = s
        for col in self.num_cols:
            if not self.allow_nan:
                df[col] = df[col].fillna(self.medians.get(col, 0.0))
        cols = [c for c in self.cat_cols] + [c for c in self.num_cols if c in df.columns]
        out = df[cols].copy()
        if self.backend == "lightgbm":
            for c in self.cat_cols:
                out[c] = pd.Categorical(out[c], categories=self.categories.get(c, None))
            return out
        if self.cat_cols:
            out = pd.get_dummies(out, columns=self.cat_cols, dtype=float)
        for c in self.num_cols:
            if c in out.columns:
                out[c] = out[c].fillna(self.medians.get(c, 0.0))
        return out.astype(float)
