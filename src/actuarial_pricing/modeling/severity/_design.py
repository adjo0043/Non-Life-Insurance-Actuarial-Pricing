"""Matrice de design, encodage sans fuite et estimation IRLS Gamma / Log-Normale pour la sévérité."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Optional

import numpy as np
import scipy.linalg
import scipy.optimize
import scipy.special
import scipy.stats

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.modeling.base import CATEGORICAL_FEATURES, NUMERIC_FEATURES

__all__ = [
    "GEO_COLUMN",
    "INDICATOR_FEATURES",
    "YEAR_COLUMN",
    "GammaFitResult",
    "SeverityDesign",
    "belgian_province",
    "belgian_region",
    "fit_gamma_or_lognormal",
    "profile_gamma_dispersion",
    "severity_log_likelihood",
    "weighted_gamma_deviance",
    "weighted_gamma_deviance_totals",
]

YEAR_COLUMN: Final[str] = "admi_risk_year"
GEO_COLUMN: Final[str] = "geo_postcode_2digits"
MISSING_TOKEN: Final[str] = "manquant"

INDICATOR_FEATURES: Final[frozenset[str]] = frozenset(
    {
        "flg_driv_m_age",
        "flg_driv_y_age",
        "flg_veh_age",
        "flg_missing_ycf",
    }
)

_PROVINCES: Final[tuple[tuple[int, int, str], ...]] = (
    (10, 12, "Bruxelles"),
    (13, 14, "Brabant wallon"),
    (15, 19, "Brabant flamand"),
    (20, 29, "Anvers"),
    (30, 34, "Brabant flamand"),
    (35, 39, "Limbourg"),
    (40, 49, "Liège"),
    (50, 59, "Namur"),
    (60, 65, "Hainaut"),
    (66, 69, "Luxembourg"),
    (70, 79, "Hainaut"),
    (80, 89, "Flandre occidentale"),
    (90, 99, "Flandre orientale"),
)
_WALLONIA: Final[frozenset[str]] = frozenset({"Brabant wallon", "Liège", "Namur", "Hainaut", "Luxembourg"})

def belgian_province(postcode_2digits: np.ndarray) -> np.ndarray:
    """Déduit la province belge à partir des deux premiers chiffres du code postal.

    Args:
        postcode_2digits: Tableau des codes postaux tronqués à deux chiffres.

    Returns:
        Tableau des noms de provinces belges correspondants (`"inconnue"` hors plage).
    """
    pc = np.asarray(postcode_2digits, dtype=np.int64)
    out = np.full(pc.shape, "inconnue", dtype=object)
    for lo, hi, name in _PROVINCES:
        out[(pc >= lo) & (pc <= hi)] = name
    return out

def belgian_region(postcode_2digits: np.ndarray) -> np.ndarray:
    """Déduit la région belge à partir des deux premiers chiffres du code postal.

    Args:
        postcode_2digits: Tableau des codes postaux tronqués à deux chiffres.

    Returns:
        Tableau des régions (`"Bruxelles"`, `"Flandre"` ou `"Wallonie"`).
    """
    prov = belgian_province(postcode_2digits)
    return np.where(
        prov == "Bruxelles",
        "Bruxelles",
        np.where(np.isin(prov, list(_WALLONIA)), "Wallonie", "Flandre"),
    ).astype(object)

def _active_mask(col: str, dataset: PolicyDataset) -> np.ndarray:
    """Renvoie le masque des observations où une variable conditionnelle est définie."""
    if col == "driv_y_age":
        return np.asarray(dataset.column_array("driv_y_add_flg"), dtype=np.float64) == 1.0
    if col == "veh_years_claim_free":
        return np.asarray(dataset.column_array("flg_missing_ycf"), dtype=np.float64) == 0.0
    return np.ones(dataset.size(), dtype=bool)

def _factor_raw_labels(
    col: str,
    dataset: PolicyDataset,
    *,
    effective_years: np.ndarray,
    geo_granularity: str,
) -> np.ndarray:
    """Extrait les modalités textuelles d'une colonne catégorielle, géographique ou temporelle."""
    if col == YEAR_COLUMN:
        return np.asarray(effective_years, dtype=np.int64).astype(str).astype(object)
    if col == GEO_COLUMN:
        pc = np.asarray(dataset.column_array(GEO_COLUMN), dtype=np.int64)
        if geo_granularity == "region":
            return belgian_region(pc)
        if geo_granularity == "province":
            return belgian_province(pc)
        return pc.astype(str).astype(object)
    raw = dataset.column_array(col)
    if raw.dtype.kind in "US" or raw.dtype == object:
        return np.asarray(raw, dtype=object)
    arr = np.asarray(raw, dtype=np.float64)
    out = np.full(arr.shape, MISSING_TOKEN, dtype=object)
    ok = np.isfinite(arr)
    out[ok] = np.round(arr[ok]).astype(np.int64).astype(str)
    return out

def weighted_gamma_deviance(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    """Calcule la déviance Gamma moyenne pondérée entre observations et prédictions.

    Args:
        y_true: Valeurs observées strictement positives.
        y_pred: Valeurs prédites strictement positives.
        weights: Poids associés à chaque observation.

    Returns:
        Déviance Gamma moyenne pondérée `(2 / sum(w)) * sum(w * ((y - mu) / mu - log(y / mu)))`.
    """
    y = np.maximum(np.asarray(y_true, dtype=np.float64), 1e-12)
    mu = np.maximum(np.asarray(y_pred, dtype=np.float64), 1e-12)
    w = np.asarray(weights, dtype=np.float64)
    terms = np.maximum(0.0, 2.0 * ((y - mu) / mu - np.log(y / mu)))
    return float(np.sum(w * terms) / max(float(np.sum(w)), 1e-12))

def weighted_gamma_deviance_totals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
    fold_ids: np.ndarray,
) -> np.ndarray:
    """Calcule la déviance Gamma pondérée totale par pli de validation croisée.

    Args:
        y_true: Valeurs observées strictement positives.
        y_pred: Valeurs prédites strictement positives.
        weights: Poids associés à chaque observation.
        fold_ids: Identifiants de pli associés à chaque observation.

    Returns:
        Tableau des déviances totales par pli, ordonné par identifiant croissant.
    """
    y = np.maximum(np.asarray(y_true, dtype=np.float64), 1e-12)
    mu = np.maximum(np.asarray(y_pred, dtype=np.float64), 1e-12)
    w = np.asarray(weights, dtype=np.float64)
    fids = np.asarray(fold_ids, dtype=np.int64)
    _, inv = np.unique(fids, return_inverse=True)
    terms = w * np.maximum(0.0, 2.0 * ((y - mu) / mu - np.log(y / mu)))
    return np.bincount(inv, weights=terms).astype(np.float64)

def severity_log_likelihood(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
    dispersion: float,
    *,
    distribution: str = "gamma",
    log_location: Optional[np.ndarray] = None,
) -> float:
    """Calcule la log-vraisemblance exacte Gamma ou Log-Normale sur l'échelle des coûts observés.

    Args:
        y_true: Sévérités observées strictement positives.
        y_pred: Sévérités moyennes prédites strictement positives.
        weights: Poids (nombre de sinistres) associés à chaque observation.
        dispersion: Paramètre de dispersion Gamma (`phi`) ou variance logarithmique Log-Normale (`sigma^2`).
        distribution: Loi évaluée (`"gamma"` ou `"lognormal"`).
        log_location: Espérance conditionnelle sur échelle logarithmique (optionnel pour `"lognormal"`).

    Returns:
        Log-vraisemblance totale sur l'échantillon.
    """
    y = np.maximum(np.asarray(y_true, dtype=np.float64), 1e-12)
    mu = np.maximum(np.asarray(y_pred, dtype=np.float64), 1e-12)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    disp = max(float(dispersion), 1e-8)
    log_y = np.log(y)
    if distribution == "lognormal":
        var_i = disp / w
        loc = np.asarray(log_location, dtype=np.float64) if log_location is not None else (np.log(mu) - 0.5 * var_i)
        ll = -0.5 * np.log(2.0 * math.pi * var_i) - 0.5 * ((log_y - loc) ** 2) / var_i - log_y
        return float(np.sum(ll))
    nu = w / disp
    ll = nu * np.log(np.maximum(nu * y / mu, 1e-300)) - nu * (y / mu) - scipy.special.gammaln(nu) - log_y
    return float(np.sum(ll))

def profile_gamma_dispersion(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    """Estime la dispersion Gamma par maximum de vraisemblance profilé (pour AIC/AICc/BIC comparables)."""
    y = np.maximum(np.asarray(y_true, dtype=np.float64), 1e-12)
    mu = np.maximum(np.asarray(y_pred, dtype=np.float64), 1e-12)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    res = scipy.optimize.minimize_scalar(
        lambda log_phi: -severity_log_likelihood(y, mu, w, math.exp(log_phi), distribution="gamma"),
        bounds=(-12.0, 8.0),
        method="bounded",
    )
    if res.success and math.isfinite(float(res.x)):
        return max(math.exp(float(res.x)), 1e-8)
    dev_mean = weighted_gamma_deviance(y, mu, w)
    return max(dev_mean, 1e-8)

@dataclass(frozen=True)
class SeverityDesign:
    """Schéma d'encodage appris sans fuite pour les modèles paramétriques et semi-paramétriques de sévérité."""

    parametric_specs: tuple[Mapping[str, Any], ...]
    smooth_specs: tuple[Mapping[str, Any], ...]
    column_names: tuple[str, ...]
    geo_granularity: str

    @classmethod
    def learn(
        cls,
        dataset: PolicyDataset,
        features: Sequence[str],
        *,
        effective_years: np.ndarray,
        include_risk_year: bool,
        reference_year: int,
        weights: np.ndarray,
        smooth_features: Sequence[str] = (),
        continuous_forms: Mapping[str, str] = MappingProxyType({}),
        geo_granularity: str = "region",
        min_level_claims: float = 10.0,
        pooled_years: Sequence[int] = (),
    ) -> "SeverityDesign":
        """Apprend les centres, échelles, bornes et modalités retenues sur l'échantillon sinistré.

        Args:
            dataset: Jeu de données d'apprentissage.
            features: Variables explicatives candidates.
            effective_years: Années de risque effectives utilisées pour l'ajustement.
            include_risk_year: Indique s'il faut inclure la colonne d'année de risque.
            reference_year: Année de référence pour le codage de l'année de risque.
            weights: Poids d'apprentissage par observation (nombre de sinistres).
            smooth_features: Variables numériques à modéliser par termes lisses.
            continuous_forms: Forme fonctionnelle (`"lin"`, `"log"` ou `"quad"`) par variable numérique.
            geo_granularity: Niveau d'agrégation géographique (`"region"`, `"province"` ou code brut).
            min_level_claims: Nombre minimal de sinistres requis pour conserver une modalité.
            pooled_years: Exercices regroupés avec l'exercice de référence, sans coefficient propre.

        Returns:
            Instance figée de `SeverityDesign` prête à transformer de nouvelles données.
        """
        smooth_set = set(smooth_features)
        ordered_cols: list[str] = [f for f in features if f != YEAR_COLUMN]
        if include_risk_year and np.unique(effective_years).size > 1:
            ordered_cols.append(YEAR_COLUMN)

        param_specs: list[Mapping[str, Any]] = []
        sm_specs: list[Mapping[str, Any]] = []
        col_names: list[str] = ["(constante)"]

        for col in ordered_cols:
            if col in smooth_set and col in NUMERIC_FEATURES:
                raw_x = np.asarray(dataset.column_array(col), dtype=np.float64)
                active = _active_mask(col, dataset) & np.isfinite(raw_x)
                xa = raw_x[active]
                if xa.size < 4 or float(np.ptp(xa)) <= 1e-12:
                    continue
                med = float(np.median(xa))
                if xa.size >= 20:
                    lo, hi = float(np.quantile(xa, 0.01)), float(np.quantile(xa, 0.99))
                    if hi <= lo:
                        lo, hi = float(np.min(xa)), float(np.max(xa))
                else:
                    lo, hi = float(np.min(xa)), float(np.max(xa))
                if np.unique(xa).size >= 6:
                    sm_specs.append(
                        MappingProxyType(
                            {"variable": col, "median": med, "lo": lo, "hi": hi}
                        )
                    )
                else:
                    scale = float(np.std(xa)) or 1.0
                    param_specs.append(
                        MappingProxyType(
                            {
                                "variable": col,
                                "kind": "continuous",
                                "form": "lin",
                                "median": med,
                                "center": float(np.mean(xa)),
                                "scale": scale,
                                "lo": lo,
                                "hi": hi,
                                "shift": 0.0,
                                "log_center": 0.0,
                                "log_scale": 1.0,
                            }
                        )
                    )
                    col_names.append(f"{col}:lin")
                continue

            if col == YEAR_COLUMN or col == GEO_COLUMN or col in CATEGORICAL_FEATURES:
                labels = _factor_raw_labels(
                    col, dataset, effective_years=effective_years, geo_granularity=geo_granularity
                )
                names, inv = np.unique(labels.astype(str), return_inverse=True)
                claim_w = np.bincount(inv, weights=weights, minlength=names.size)
                present = [str(n) for n in names.tolist()]
                if col == YEAR_COLUMN:
                    ref = str(reference_year) if str(reference_year) in present else max(present, key=int)
                    pooled = {str(int(v)) for v in pooled_years}
                    kept = tuple(n for n in present if n != ref and n not in pooled)
                else:
                    ref = str(names[int(np.argmax(claim_w))])
                    kept = tuple(
                        str(n)
                        for n, cw in zip(names.tolist(), claim_w.tolist())
                        if str(n) != ref and float(cw) >= float(min_level_claims)
                    )
                if not kept:
                    continue
                param_specs.append(
                    MappingProxyType(
                        {
                            "variable": col,
                            "kind": "factor",
                            "reference": ref,
                            "levels": kept,
                        }
                    )
                )
                col_names.extend(f"{col}[{lev}]" for lev in kept)
                continue

            if col in INDICATOR_FEATURES:
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                arr = np.where(np.isfinite(arr) & (arr > 0.5), 1.0, 0.0)
                n_pos = float(np.sum(weights[arr > 0.5]))
                n_neg = float(np.sum(weights[arr <= 0.5]))
                if n_pos < 1.0 or n_neg < 1.0:
                    continue
                param_specs.append(MappingProxyType({"variable": col, "kind": "indicator"}))
                col_names.append(col)
                continue

            # Variable numérique paramétrique (lin, log ou quad)
            raw_x = np.asarray(dataset.column_array(col), dtype=np.float64)
            active = _active_mask(col, dataset) & np.isfinite(raw_x)
            xa = raw_x[active]
            if xa.size < 2 or float(np.ptp(xa)) <= 1e-12:
                continue
            lo, hi = float(np.quantile(xa, 0.005)), float(np.quantile(xa, 0.995))
            if hi <= lo:
                lo, hi = float(np.min(xa)), float(np.max(xa))
            xa_c = np.clip(xa, lo, hi)
            med = float(np.median(xa_c))
            center = float(np.mean(xa_c))
            scale = float(np.std(xa_c)) or 1.0
            shift = 0.0 if float(np.min(xa_c)) > 0.0 else 1.0 - float(np.min(xa_c))
            xa_log = np.log(np.maximum(xa_c + shift, 1e-12))
            log_center = float(np.mean(xa_log))
            log_scale = float(np.std(xa_log)) or 1.0
            form = str(continuous_forms.get(col, "lin"))
            param_specs.append(
                MappingProxyType(
                    {
                        "variable": col,
                        "kind": "continuous",
                        "form": form,
                        "median": med,
                        "center": center,
                        "scale": scale,
                        "lo": lo,
                        "hi": hi,
                        "shift": shift,
                        "log_center": log_center,
                        "log_scale": log_scale,
                    }
                )
            )
            if form == "quad":
                col_names.extend((f"{col}:quad.1", f"{col}:quad.2"))
            else:
                col_names.append(f"{col}:{form}")

        return cls(
            parametric_specs=tuple(param_specs),
            smooth_specs=tuple(sm_specs),
            column_names=tuple(col_names),
            geo_granularity=geo_granularity,
        )

    def build_parametric(self, dataset: PolicyDataset, *, effective_years: np.ndarray) -> np.ndarray:
        """Construit la matrice paramétrique `X` avec une colonne constante en position 0.

        Args:
            dataset: Jeu de données à transformer.
            effective_years: Années de risque effectives pour chaque observation.

        Returns:
            Matrice NumPy 2D des variables paramétriques encodées.
        """
        n = dataset.size()
        blocks: list[np.ndarray] = [np.ones((n, 1), dtype=np.float64)]
        for spec in self.parametric_specs:
            col = str(spec["variable"])
            kind = str(spec["kind"])
            if kind == "factor":
                labels = _factor_raw_labels(
                    col, dataset, effective_years=effective_years, geo_granularity=self.geo_granularity
                )
                levels: tuple[str, ...] = spec["levels"]
                pos_map = {lev: idx for idx, lev in enumerate(levels)}
                mat = np.zeros((n, len(levels)), dtype=np.float64)
                codes = np.array([pos_map.get(str(lab), -1) for lab in labels], dtype=np.int64)
                hit = np.flatnonzero(codes >= 0)
                if hit.size > 0:
                    mat[hit, codes[hit]] = 1.0
                blocks.append(mat)
            elif kind == "indicator":
                arr = np.asarray(dataset.column_array(col), dtype=np.float64)
                blocks.append(np.where(np.isfinite(arr) & (arr > 0.5), 1.0, 0.0)[:, None])
            else:
                raw_x = np.asarray(dataset.column_array(col), dtype=np.float64)
                active = _active_mask(col, dataset) & np.isfinite(raw_x)
                xc = np.clip(np.where(active, raw_x, float(spec["median"])), float(spec["lo"]), float(spec["hi"]))
                form = str(spec["form"])
                if form == "log":
                    z = (np.log(np.maximum(xc + float(spec["shift"]), 1e-12)) - float(spec["log_center"])) / float(spec["log_scale"])
                    blocks.append((z * active)[:, None])
                elif form == "quad":
                    z = (xc - float(spec["center"])) / float(spec["scale"])
                    blocks.append(np.column_stack([z * active, (z * z - 1.0) * active]))
                else:
                    z = (xc - float(spec["center"])) / float(spec["scale"])
                    blocks.append((z * active)[:, None])
        return np.column_stack(blocks)

    def build_smooth(self, dataset: PolicyDataset, *, unit_scale: bool = True) -> Optional[np.ndarray]:
        """Construit la matrice `X_smooth` bornée dans le support d'apprentissage.

        Args:
            dataset: Jeu de données à transformer.
            unit_scale: Si `True`, normalise chaque variable lisse sur `[0, 1]`.

        Returns:
            Matrice NumPy 2D des variables lisses, ou `None` si aucun terme lisse n'est défini.
        """
        if not self.smooth_specs:
            return None
        cols: list[np.ndarray] = []
        for spec in self.smooth_specs:
            col = str(spec["variable"])
            raw_x = np.asarray(dataset.column_array(col), dtype=np.float64)
            active = _active_mask(col, dataset) & np.isfinite(raw_x)
            filled = np.where(active, raw_x, float(spec["median"]))
            lo, hi = float(spec["lo"]), float(spec["hi"])
            clipped = np.clip(filled, lo, hi)
            if unit_scale:
                clipped = np.clip((clipped - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
            cols.append(clipped)
        return np.column_stack(cols)

@dataclass(frozen=True)
class GammaFitResult:
    """Paramètres estimés et diagnostics d'un modèle linéaire généralisé Gamma ou Log-Normal."""

    beta: np.ndarray
    covariance: np.ndarray
    dispersion: float
    deviance: float
    null_deviance: float
    balance_multiplier: float
    converged: bool
    iterations: int
    effective_df: float = 0.0
    log_likelihood: float = math.nan
    robust_covariance: np.ndarray | None = None

def _soft_threshold(v: np.ndarray, thresh: np.ndarray) -> np.ndarray:
    """Applique l'opérateur de seuillage doux élément par élément."""
    return np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)

def fit_gamma_or_lognormal(
    x: np.ndarray,
    y_fit: np.ndarray,
    y_balance: np.ndarray,
    weights: np.ndarray,
    offset: np.ndarray,
    *,
    distribution: str = "gamma",
    alpha: float = 0.0,
    l1_ratio: float = 0.0,
    max_iter: int = 200,
    tol: float = 1e-8,
    recalibrate_balance: bool = True,
) -> GammaFitResult:
    """Ajuste un GLM Gamma (IRLS pénalisé) ou Log-Normal pondéré à lien log avec équilibre global exact.

    Args:
        x: Matrice de design avec constante en première colonne.
        y_fit: Sévérités cibles utilisées pour l'ajustement des coefficients.
        y_balance: Sévérités de référence utilisées pour la déviance et le recalibrage d'équilibre.
        weights: Poids par observation.
        offset: Décalage logarithmique fixe par observation.
        distribution: Loi ajustée (`"gamma"` ou `"lognormal"`).
        alpha: Intensité globale de la pénalisation élastique.
        l1_ratio: Proportion de pénalisation L1 dans la régularisation élastique.
        max_iter: Nombre maximal d'itérations d'optimisation.
        tol: Seuil de tolérance de convergence.
        recalibrate_balance: Si `True`, applique un multiplicateur final assurant l'équilibre global.

    Returns:
        Objet `GammaFitResult` contenant les coefficients, la covariance et les diagnostics d'ajustement.
    """
    n, p = x.shape
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    w_sum = float(np.sum(w))
    y_f = np.maximum(np.asarray(y_fit, dtype=np.float64), 1e-8)
    y_b = np.maximum(np.asarray(y_balance, dtype=np.float64), 1e-8)
    off = np.nan_to_num(np.asarray(offset, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    # Modèle nul (constante seule + offset) pour la déviance nulle sur y_balance
    mu0_scale = float(np.sum(w * y_b) / max(float(np.sum(w * np.exp(np.clip(off, -30.0, 30.0)))), 1e-12))
    mu_null = np.maximum(mu0_scale * np.exp(np.clip(off, -30.0, 30.0)), 1e-12)
    null_dev = float(w_sum * weighted_gamma_deviance(y_b, mu_null, w))

    l2_pen = max(float(alpha) * (1.0 - float(l1_ratio)), 0.0) * w_sum
    l1_pen = max(float(alpha) * float(l1_ratio), 0.0) * w_sum
    pen_diag = np.full(p, l2_pen, dtype=np.float64)
    pen_diag[0] = 0.0

    xw = x * w[:, None]
    xtwx_unpen = x.T @ xw
    xtwx = xtwx_unpen + np.diag(pen_diag)

    cho = None
    try:
        cho = scipy.linalg.cho_factor(xtwx, check_finite=False)
    except scipy.linalg.LinAlgError:
        if p > 1:
            stab = np.full(p, 1e-8, dtype=np.float64)
            stab[0] = 0.0
            try:
                cho = scipy.linalg.cho_factor(xtwx + np.diag(stab), check_finite=False)
            except scipy.linalg.LinAlgError:
                cho = None

    inv_xtwx = (
        scipy.linalg.cho_solve(cho, np.eye(p), check_finite=False)
        if cho is not None
        else np.linalg.pinv(xtwx)
    )
    edf = float(np.clip(np.trace(inv_xtwx @ xtwx_unpen), 1.0, float(p)))
    df_resid = max(float(n) - edf, 1.0)

    if distribution == "lognormal":
        if bool(np.any(w > 1.0 + 1e-9)):
            warnings.warn(
                "Le modèle Log-Normal suppose des observations unitaires (claim_number == 1).",
                UserWarning,
                stacklevel=2,
            )
        z_log = np.log(y_f) - off
        beta = (
            scipy.linalg.cho_solve(cho, xw.T @ z_log, check_finite=False)
            if cho is not None
            else np.linalg.lstsq(xtwx, xw.T @ z_log, rcond=None)[0]
        )
        converged = True
        it = 1
        if l1_pen > 0.0 and p > 1:
            diag_x = np.maximum(np.diag(xtwx), 1e-12)
            converged = False
            it = 0
            for it in range(1, max_iter + 1):
                beta_prev = beta.copy()
                r = z_log - x @ beta
                beta[0] += float(np.sum(w * r) / w_sum)
                for j in range(1, p):
                    rj = z_log - (x @ beta - x[:, j] * beta[j])
                    rho = float(xw[:, j] @ rj)
                    beta[j] = float(_soft_threshold(np.array([rho]), np.array([l1_pen]))[0]) / diag_x[j]
                if float(np.max(np.abs(beta - beta_prev))) <= tol:
                    converged = True
                    break
        resid_log = z_log - x @ beta
        sigma2 = max(float(np.sum(w * resid_log * resid_log) / df_resid), 1e-8)
        eta_lin = np.clip(x @ beta + off, -30.0, 30.0)
        exp_eta = np.exp(eta_lin)
        if recalibrate_balance:
            final_mult = float(np.sum(w * y_b) / max(float(np.sum(w * exp_eta)), 1e-12))
        else:
            final_mult = float(np.sum(w * np.exp(np.clip(resid_log, -20.0, 20.0))) / w_sum)
        mu_final = np.maximum(final_mult * exp_eta, 1e-12)
        dev = float(w_sum * weighted_gamma_deviance(y_b, mu_final, w))
        ll = severity_log_likelihood(y_b, mu_final, w, sigma2, distribution="lognormal", log_location=x @ beta + off)
        cov = sigma2 * inv_xtwx
        return GammaFitResult(
            beta=beta,
            covariance=cov,
            dispersion=sigma2,
            deviance=dev,
            null_deviance=null_dev,
            balance_multiplier=final_mult,
            converged=converged,
            iterations=it,
            effective_df=edf,
            log_likelihood=ll,
        )

    # Pour une loi Gamma à lien log, le poids IRLS est constant et égal à w_i
    beta = np.zeros(p, dtype=np.float64)
    init_scale = float(np.sum(w * y_f) / max(float(np.sum(w * np.exp(np.clip(off, -30.0, 30.0)))), 1e-12))
    beta[0] = math.log(max(init_scale, 1e-12))
    eta = np.clip(x @ beta + off, -30.0, 30.0)
    mu = np.exp(eta)

    def _objective(b: np.ndarray, m: np.ndarray) -> float:
        """Évalue l'objectif pénalisé (demi-déviance Gamma plus régularisation)."""
        dev_val = float(w_sum * weighted_gamma_deviance(y_f, m, w))
        reg_val = 0.5 * float(np.sum(pen_diag * b * b)) + l1_pen * float(np.sum(np.abs(b[1:])))
        return 0.5 * dev_val + reg_val

    obj = _objective(beta, mu)
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        z = (eta - off) + (y_f - mu) / mu
        rhs = xw.T @ z
        if l1_pen > 0.0 and p > 1:
            # Descente de coordonnées proximale sur le sous-problème quadratique pondéré
            cand_full = beta.copy()
            diag_x = np.maximum(np.diag(xtwx), 1e-12)
            for _ in range(100):
                cand_prev = cand_full.copy()
                r = z - x @ cand_full
                cand_full[0] += float(np.sum(w * r) / w_sum)
                for j in range(1, p):
                    rj = z - (x @ cand_full - x[:, j] * cand_full[j])
                    rho = float(xw[:, j] @ rj)
                    cand_full[j] = float(_soft_threshold(np.array([rho]), np.array([l1_pen]))[0]) / diag_x[j]
                if float(np.max(np.abs(cand_full - cand_prev))) <= tol:
                    break
        else:
            cand_full = (
                scipy.linalg.cho_solve(cho, rhs, check_finite=False)
                if cho is not None
                else np.linalg.lstsq(xtwx, rhs, rcond=None)[0]
            )

        step = 1.0
        cand = cand_full
        eta_c = eta
        mu_c = mu
        obj_c = obj
        while True:
            cand = beta + step * (cand_full - beta)
            eta_c = np.clip(x @ cand + off, -30.0, 30.0)
            mu_c = np.exp(eta_c)
            obj_c = _objective(cand, mu_c)
            if obj_c <= obj + 1e-10 * (abs(obj) + 1.0) or step < 1e-6:
                break
            step *= 0.5

        rel_change = abs(obj - obj_c) / (abs(obj_c) + 0.1)
        beta, eta, mu, obj = cand, eta_c, mu_c, obj_c
        if rel_change <= tol:
            converged = True
            break

    bal_mult = float(np.sum(w * y_b) / max(float(np.sum(w * mu)), 1e-12)) if recalibrate_balance else 1.0
    mu_final = np.maximum(bal_mult * mu, 1e-12)
    pearson_chi2 = float(np.sum(w * ((y_b - mu_final) / mu_final) ** 2))
    phi = max(pearson_chi2 / df_resid, 1e-8)
    cov = phi * inv_xtwx
    dev_final = float(w_sum * weighted_gamma_deviance(y_b, mu_final, w))
    phi_mle = profile_gamma_dispersion(y_b, mu_final, w)
    # Covariance sandwich : reste valable si la variance n'est pas proportionnelle au carré de la moyenne
    score = x * (w * (y_b - mu) / mu)[:, None]
    robust = inv_xtwx @ (score.T @ score) @ inv_xtwx
    ll_final = severity_log_likelihood(y_b, mu_final, w, phi_mle, distribution="gamma")
    return GammaFitResult(
        beta=beta,
        covariance=cov,
        dispersion=phi,
        deviance=dev_final,
        null_deviance=null_dev,
        balance_multiplier=bal_mult,
        converged=converged,
        iterations=it,
        effective_df=edf,
        log_likelihood=ll_final,
        robust_covariance=robust,
    )
