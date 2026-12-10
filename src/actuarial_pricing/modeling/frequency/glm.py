"""GLM de Poisson pour la fréquence des sinistres et sélection par phases."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Optional, Self

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.special
import scipy.stats

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase, UnfittedModelError
from actuarial_pricing.modeling.base import (
    CATEGORICAL_FEATURES,
    LOG_EXPOSURE_TERM,
    NUMERIC_FEATURES,
    PHASE_FEATURES,
    ExposureTreatment,
    FrequencyModel,
)
from actuarial_pricing.modeling.validation import paired_fold_comparison

__all__ = [
    "CONTINUOUS_FORMS",
    "GLMDesign",
    "GLMSpec",
    "GLMTerm",
    "PhasedGLMSelection",
    "PoissonGLMFrequencyModel",
    "SelectionConfig",
    "SelectionResult",
    "active_mask",
    "annual_stability",
    "closest_pair_stat",
    "learn_fusion",
    "learn_spec_fusions",
    "load_glm",
    "merge_groups",
    "numeric_values",
    "phase_variables",
]

# Registre des variables
_YEAR: Final[str] = "admi_risk_year"
_GEO: Final[str] = "geo_postcode_2digits"
_MISSING: Final[str] = "manquant"
# Indicatrices de bornes et de valeurs manquantes, rattachées à la variable qu'elles signalent.
_FLAG_OF: Final[Mapping[str, str]] = MappingProxyType(
    {
        "flg_driv_m_age": "driv_m_age",
        "flg_driv_y_age": "driv_y_age",
        "flg_veh_age": "veh_age",
        "flg_missing_ycf": "veh_years_claim_free",
    }
)
# Variable conditionnelle à un terme parent (sous-ensemble actif ou indicatrice de borne).
_PARENT: Final[Mapping[str, str]] = MappingProxyType(
    {
        "driv_y_age": "driv_y_add_flg",
        "veh_years_claim_free": "flg_missing_ycf",
        "flg_driv_m_age": "driv_m_age",
        "flg_veh_age": "veh_age",
        "flg_driv_y_age": "driv_y_age",
    }
)
CONTINUOUS_FORMS: Final[tuple[str, ...]] = ("lin", "log", "quad", "ns3", "ns4", "ns5")
# Quantiles des nœuds des splines cubiques naturelles à 3, 4 et 5 nœuds.
_KNOT_PROBS: Final[Mapping[str, tuple[float, ...]]] = MappingProxyType(
    {
        "ns3": (0.10, 0.50, 0.90),
        "ns4": (0.05, 0.35, 0.65, 0.95),
        "ns5": (0.05, 0.275, 0.50, 0.725, 0.95),
    }
)
_GEO_FORMS: Final[tuple[str, ...]] = ("region", "province", "postcode")
# Au-delà de ce nombre de valeurs distinctes, une variable numérique n'est pas essayée en facteur.
_MAX_NUMERIC_FACTOR_LEVELS: Final[int] = 10
# Provinces belges par plage des deux premiers chiffres du code postal (découpage administratif).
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
_Z95: Final[float] = 1.959963984540054
# Nombre maximal de décisions par étape de la sélection (garde-fou).
_MAX_ROUNDS: Final[int] = 100
# Représentations à un degré de liberté d'une variable continue dans une interaction :
# pente standardisée, logarithme standardisé (`log`) ou charnière `max(0, h - x)`.
INTERACTION_REPS: Final[tuple[str, ...]] = ("slope", "log", "hinge")
_HINGES: Final[Mapping[str, float]] = MappingProxyType({"driv_m_age": 30.0})

def phase_variables() -> dict[ModelingPhase, tuple[str, ...]]:
    """Renvoie les variables candidates de chaque phase, indicatrices comprises.

    Returns:
        Dictionnaire associant chaque phase à son tuple de variables.
    """
    out: dict[ModelingPhase, tuple[str, ...]] = {}
    for phase in sorted(ModelingPhase, key=lambda p: p.value):
        base = PHASE_FEATURES[phase]
        flags = tuple(f for f, target in _FLAG_OF.items() if target in base)
        out[phase] = tuple(base) + flags
    return out

def _kind(variable: str) -> str:
    """Détermine la nature d'une variable (`year`, `geo`, `categorical`, `binary` ou `continuous`)."""
    if variable == _YEAR:
        return "year"
    if variable == _GEO:
        return "geo"
    if variable in _FLAG_OF:
        return "binary"
    if variable in CATEGORICAL_FEATURES:
        return "categorical"
    if variable in NUMERIC_FEATURES:
        return "continuous"
    raise ValueError(f"unknown GLM variable {variable!r}")

def _allowed_forms(variable: str) -> tuple[str, ...]:
    """Renvoie les formes fonctionnelles admises pour une variable."""
    kind = _kind(variable)
    if kind == "geo":
        return _GEO_FORMS
    if kind == "continuous":
        return CONTINUOUS_FORMS + ("factor",)
    return ("factor",)

def _is_factor(term: GLMTerm) -> bool:
    """Indique si le terme est codé par des indicatrices de modalités."""
    return term.form == "factor" or term.form in _GEO_FORMS

# Spécification
@dataclass(frozen=True)
class GLMTerm:
    """Effet principal d'une variable dans un GLM de fréquence.

    Args:
        variable: Colonne du jeu de données.
        form: Forme fonctionnelle (`lin`, `log`, `quad`, `ns3`, `ns4`, `ns5`, `factor`,
            ou `region`, `province`, `postcode` pour la géographie).
        groups: Fusions de modalités sous forme de couples `(modalité, groupe)`.
        fuse_level: Seuil de significativité pour apprendre les fusions par tests de Wald
            sur chaque échantillon d'apprentissage ; `groups` conserve alors les groupes
            appris sur l'ensemble d'entraînement à titre descriptif.
        fuse_steps: Nombre maximal de fusions pas à pas apprises sur chaque échantillon
            d'apprentissage (mutuellement exclusif avec `fuse_level`).

    Raises:
        ValueError: Si la forme, les groupes, `fuse_level` ou `fuse_steps` sont invalides.
    """

    variable: str
    form: str
    groups: tuple[tuple[str, str], ...] = ()
    fuse_level: Optional[float] = None
    fuse_steps: Optional[int] = None

    def __post_init__(self) -> None:
        """Valide la forme, les groupes et les paramètres de fusion du terme."""
        if self.form not in _allowed_forms(self.variable):
            raise ValueError(f"form {self.form!r} is not allowed for {self.variable!r}")
        if self.groups and not _is_factor(self):
            raise ValueError(f"groups are only allowed on factor terms, got {self!r}")
        if self.fuse_level is not None and self.fuse_steps is not None:
            raise ValueError("fuse_level and fuse_steps are mutually exclusive")
        if self.fuse_level is not None:
            if not _is_factor(self):
                raise ValueError(f"fuse_level is only allowed on factor terms, got {self!r}")
            if not 0.0 < float(self.fuse_level) < 1.0:
                raise ValueError(f"fuse_level must lie in (0, 1), got {self.fuse_level!r}")
            object.__setattr__(self, "fuse_level", float(self.fuse_level))
        if self.fuse_steps is not None:
            if not _is_factor(self):
                raise ValueError(f"fuse_steps is only allowed on factor terms, got {self!r}")
            if isinstance(self.fuse_steps, bool) or not isinstance(self.fuse_steps, int) or self.fuse_steps < 1:
                raise ValueError(f"fuse_steps must be an int >= 1, got {self.fuse_steps!r}")
        object.__setattr__(self, "groups", tuple(sorted((str(a), str(b)) for a, b in self.groups)))

    @property
    def label(self) -> str:
        """Libellé court au format `variable:forme`."""
        return f"{self.variable}:{self.form}"

    def group_map(self) -> dict[str, str]:
        """Construit la correspondance entre modalités brutes et groupes fusionnés.

        Returns:
            Dictionnaire associant chaque modalité à son groupe.
        """
        return dict(self.groups)

def _rep_allowed(term: GLMTerm, rep: str) -> bool:
    """Indique si `rep` est une représentation admise de `term` dans une interaction."""
    if rep == "slope":
        return True
    if term.form not in CONTINUOUS_FORMS:
        return False
    return rep == "log" or (rep == "hinge" and term.variable in _HINGES)

@dataclass(frozen=True)
class GLMSpec:
    """Spécification d'un GLM de fréquence avec effets principaux et interactions d'ordre deux.

    Args:
        terms: Tuple de termes contenant au plus un terme par variable.
        interactions: Couples de variables présentes parmi les termes.
        interaction_reps: Quadruplets `(a, b, rep_a, rep_b)` issus de `INTERACTION_REPS`
            précisant les représentations non standard des variables continues en interaction.

    Raises:
        ValueError: Si la spécification est vide, duplique une variable ou viole une contrainte.
    """

    terms: tuple[GLMTerm, ...]
    interactions: tuple[tuple[str, str], ...] = ()
    interaction_reps: tuple[tuple[str, str, str, str], ...] = ()

    def __post_init__(self) -> None:
        """Valide et normalise les termes, dépendances parent-enfant et interactions."""
        terms = tuple(sorted(self.terms, key=lambda t: t.variable))
        variables = [t.variable for t in terms]
        if not terms:
            raise ValueError("a GLM specification needs at least one term")
        if len(set(variables)) != len(variables):
            raise ValueError(f"one term per variable, got {variables}")
        missing = [v for v in variables if v in _PARENT and _PARENT[v] not in variables]
        if missing:
            raise ValueError(f"terms {missing} need their parent term ({[_PARENT[v] for v in missing]})")
        pairs = tuple(sorted(tuple(sorted((str(a), str(b)))) for a, b in self.interactions))
        if len(set(pairs)) != len(pairs) or any(a == b or a not in variables or b not in variables for a, b in pairs):
            raise ValueError(f"invalid interactions {pairs} for terms {variables}")
        by_var = {t.variable: t for t in terms}
        reps: dict[tuple[str, str], tuple[str, str]] = {}
        for entry in self.interaction_reps:
            a, b, ra, rb = (str(v) for v in entry)
            if a > b:
                a, b, ra, rb = b, a, rb, ra
            if (a, b) not in pairs or (a, b) in reps:
                raise ValueError(f"representation {entry!r} does not match a single interaction of {pairs}")
            if ra not in INTERACTION_REPS or rb not in INTERACTION_REPS or not (_rep_allowed(by_var[a], ra) and _rep_allowed(by_var[b], rb)):
                raise ValueError(f"invalid interaction representation {entry!r}")
            if (ra, rb) != ("slope", "slope"):
                reps[(a, b)] = (ra, rb)
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "interactions", pairs)
        object.__setattr__(self, "interaction_reps", tuple((a, b, *reps[(a, b)]) for a, b in pairs if (a, b) in reps))

    def reps(self, a: str, b: str) -> tuple[str, str]:
        """Renvoie les représentations de `a` et `b` dans leur interaction.

        Args:
            a: Nom de la première variable.
            b: Nom de la seconde variable.

        Returns:
            Couple `(rep_a, rep_b)`, par défaut `("slope", "slope")`.
        """
        for x, y, rx, ry in self.interaction_reps:
            if (x, y) == (a, b):
                return rx, ry
            if (x, y) == (b, a):
                return ry, rx
        return "slope", "slope"

    @property
    def variables(self) -> tuple[str, ...]:
        """Variables des effets principaux de la spécification."""
        return tuple(t.variable for t in self.terms)

    def term(self, variable: str) -> GLMTerm:
        """Renvoie le terme associé à une variable.

        Args:
            variable: Nom de la variable recherchée.

        Returns:
            Terme correspondant dans la spécification.

        Raises:
            StopIteration: Si la variable est absente de la spécification.
        """
        return next(t for t in self.terms if t.variable == variable)

    def _kept_reps(self, terms: Sequence[GLMTerm], pairs: Sequence[tuple[str, str]]) -> tuple[tuple[str, str, str, str], ...]:
        """Filtre les représentations d'interaction encore valides pour les nouveaux termes."""
        by_var = {t.variable: t for t in terms}
        kept = []
        for a, b, ra, rb in self.interaction_reps:
            if (a, b) in pairs and _rep_allowed(by_var[a], ra) and _rep_allowed(by_var[b], rb):
                kept.append((a, b, ra, rb))
        return tuple(kept)

    def with_term(self, term: GLMTerm) -> GLMSpec:
        """Ajoute ou remplace le terme d'une variable dans la spécification.

        Args:
            term: Nouveau terme à insérer.

        Returns:
            Nouvelle spécification mise à jour, les représentations devenues invalides
            revenant à la pente standardisée.
        """
        terms = tuple(t for t in self.terms if t.variable != term.variable) + (term,)
        return GLMSpec(terms, self.interactions, self._kept_reps(terms, self.interactions))

    def without(self, variable: str) -> GLMSpec:
        """Retire une variable, ses termes dépendants et leurs interactions.

        Args:
            variable: Nom de la variable à supprimer.

        Returns:
            Nouvelle spécification sans la variable ni ses dépendances.
        """
        removed = {variable}
        changed = True
        while changed:
            changed = False
            for v, parent in _PARENT.items():
                if parent in removed and v not in removed and v in self.variables:
                    removed.add(v)
                    changed = True
        terms = tuple(t for t in self.terms if t.variable not in removed)
        inter = tuple(p for p in self.interactions if not set(p) & removed)
        return GLMSpec(terms, inter, self._kept_reps(terms, inter))

    def with_interaction(self, a: str, b: str, reps: tuple[str, str] = ("slope", "slope")) -> GLMSpec:
        """Ajoute une interaction d'ordre deux entre deux variables présentes.

        Args:
            a: Nom de la première variable.
            b: Nom de la seconde variable.
            reps: Représentations respectives de `a` et `b` dans l'interaction.

        Returns:
            Nouvelle spécification enrichie de l'interaction.
        """
        return GLMSpec(self.terms, self.interactions + ((a, b),), self.interaction_reps + ((a, b, *reps),))

    def to_dict(self) -> dict[str, Any]:
        """Sérialise la spécification en dictionnaire JSON-compatible.

        Returns:
            Dictionnaire contenant `terms`, `interactions` et, si non vide, `interaction_reps`.
        """
        terms: list[dict[str, Any]] = []
        for t in self.terms:
            item: dict[str, Any] = {"variable": t.variable, "form": t.form, "groups": [list(g) for g in t.groups]}
            if t.fuse_level is not None:
                item["fuse_level"] = t.fuse_level
            if t.fuse_steps is not None:
                item["fuse_steps"] = t.fuse_steps
            terms.append(item)
        out: dict[str, Any] = {"terms": terms, "interactions": [list(p) for p in self.interactions]}
        if self.interaction_reps:
            out["interaction_reps"] = [list(r) for r in self.interaction_reps]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GLMSpec:
        """Reconstruit une spécification à partir d'un dictionnaire issu de `to_dict`.

        Args:
            data: Dictionnaire sérialisé de la spécification.

        Returns:
            Instance `GLMSpec` reconstruite.
        """
        terms = tuple(
            GLMTerm(
                str(t["variable"]),
                str(t["form"]),
                tuple((str(a), str(b)) for a, b in t.get("groups", ())),
                None if t.get("fuse_level") is None else float(t["fuse_level"]),
                None if t.get("fuse_steps") is None else int(t["fuse_steps"]),
            )
            for t in data["terms"]
        )
        reps = tuple(tuple(str(v) for v in r) for r in data.get("interaction_reps", ()))
        return cls(terms, tuple((str(a), str(b)) for a, b in data.get("interactions", ())), reps)  # type: ignore[arg-type]

    def describe(self) -> str:
        """Formate la spécification sur une seule ligne lisible.

        Returns:
            Chaîne décrivant les effets principaux, fusions et interactions.
        """
        parts = []
        for t in self.terms:
            groups = f" ({len({g for _, g in t.groups})} groupes fusionnés)" if t.groups else ""
            if t.fuse_level is not None or t.fuse_steps is not None:
                groups = f" (fusion apprise par pli, {len({g for _, g in t.groups})} groupes fusionnés sur train)"
            parts.append(f"{t.label}{groups}")
        for a, b in self.interactions:
            ra, rb = self.reps(a, b)
            la = a if ra == "slope" else f"{ra}({a})"
            lb = b if rb == "slope" else f"{rb}({b})"
            parts.append(f"{la} x {lb}")
        return " + ".join(parts)

# Construction de la matrice de design
class _FormUnavailable(ValueError):
    """Exception levée lorsqu'une forme ne peut pas être construite sur l'échantillon."""

def _province(prefix: np.ndarray) -> np.ndarray:
    """Associe chaque préfixe postal à deux chiffres à sa province belge."""
    p = np.asarray(prefix, dtype=np.int64)
    out = np.full(p.shape, "inconnue", dtype=object)
    for lo, hi, name in _PROVINCES:
        out[(p >= lo) & (p <= hi)] = name
    return out

def _region(prefix: np.ndarray) -> np.ndarray:
    """Associe chaque préfixe postal à deux chiffres à sa région belge."""
    prov = _province(prefix)
    return np.where(prov == "Bruxelles", "Bruxelles", np.where(np.isin(prov, list(_WALLONIA)), "Wallonie", "Flandre")).astype(object)

def active_mask(variable: str, ds: PolicyDataset) -> np.ndarray:
    """Renvoie le masque booléen des polices où la variable est définie.

    Args:
        variable: Nom de la variable.
        ds: Jeu de données des polices.

    Returns:
        Tableau booléen indiquant les polices appartenant au sous-ensemble actif.
    """
    if variable == "driv_y_age":
        return np.asarray(ds.column_array("driv_y_add_flg"), dtype=np.float64) == 1.0
    if variable == "veh_years_claim_free":
        return np.asarray(ds.column_array("flg_missing_ycf"), dtype=np.float64) == 0.0
    return np.ones(ds.size(), dtype=bool)

def _labels(term: GLMTerm, ds: PolicyDataset, years: np.ndarray) -> np.ndarray:
    """Extrait les modalités brutes avant fusion d'un terme codé en facteur."""
    v = term.variable
    kind = _kind(v)
    if kind == "year":
        return np.asarray(years, dtype=np.int64).astype(str).astype(object)
    if kind == "geo":
        pc = np.asarray(ds.column_array(v), dtype=np.int64)
        if term.form == "region":
            return _region(pc)
        if term.form == "province":
            return _province(pc)
        return pc.astype(str).astype(object)
    raw = ds.column_array(v)
    if raw.dtype.kind in "US" or raw.dtype == object:
        return np.asarray(raw, dtype=object)
    x = np.asarray(raw, dtype=np.float64)
    out = np.full(x.shape, _MISSING, dtype=object)
    ok = np.isfinite(x)
    out[ok] = np.round(x[ok]).astype(np.int64).astype(str)
    return out

def numeric_values(variable: str, ds: PolicyDataset) -> np.ndarray:
    """Extrait les valeurs numériques en flottant d'une variable continue.

    Args:
        variable: Nom de la variable numérique.
        ds: Jeu de données des polices.

    Returns:
        Vecteur `float64` des valeurs de la variable.
    """
    return np.asarray(ds.column_array(variable), dtype=np.float64)

def _rcs(z: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Construit la base d'une spline cubique naturelle incluant la pente linéaire."""
    k = knots.size
    t_last, t_prev, t_first = knots[-1], knots[-2], knots[0]
    cols = [z]
    scale = (t_last - t_first) ** 2
    for j in range(k - 2):
        tj = knots[j]
        col = (
            np.clip(z - tj, 0.0, None) ** 3
            - np.clip(z - t_prev, 0.0, None) ** 3 * (t_last - tj) / (t_last - t_prev)
            + np.clip(z - t_last, 0.0, None) ** 3 * (t_prev - tj) / (t_last - t_prev)
        )
        cols.append(col / scale)
    return np.column_stack(cols)

def _continuous_raw(form: str, z: np.ndarray, zlog: np.ndarray, knots: Optional[np.ndarray]) -> np.ndarray:
    """Évalue les colonnes d'une forme continue sur l'échelle standardisée."""
    if form == "lin":
        return z[:, None]
    if form == "log":
        return zlog[:, None]
    if form == "quad":
        return np.column_stack([z, z * z])
    assert knots is not None
    return _rcs(z, knots)

def _learn_term(term: GLMTerm, ds: PolicyDataset, years: np.ndarray, exposure: np.ndarray, min_level_exposure: float, reference_year: int) -> dict[str, Any]:
    """Apprend les paramètres de codage d'un terme sur l'échantillon d'ajustement."""
    if _is_factor(term):
        labels = _labels(term, ds, years)
        gmap = term.group_map()
        groups = np.array([gmap.get(str(lab), str(lab)) for lab in labels], dtype=object)
        names, inverse = np.unique(groups.astype(str), return_inverse=True)
        expo = np.bincount(inverse, weights=exposure, minlength=names.size)
        if _kind(term.variable) == "year":
            # Référence prospective : l'exercice de référence s'il est observé, sinon le plus récent.
            present = [str(n) for n in names]
            reference = str(reference_year) if str(reference_year) in present else max(present, key=int)
            kept = [n for n in present if n != reference]
        else:
            reference = str(names[np.argmax(expo)])
            kept = [str(n) for n, e in zip(names, expo) if str(n) != reference and e >= min_level_exposure]
        if not kept:
            raise _FormUnavailable(f"{term.label}: a single level after pooling")
        exposure_by_group = {str(n): float(e) for n, e in zip(names, expo)}
        return {"kind": "factor", "groups": gmap, "reference": reference, "levels": tuple(kept), "exposure": exposure_by_group}
    x = numeric_values(term.variable, ds)
    active = active_mask(term.variable, ds) & np.isfinite(x)
    xa = x[active]
    if xa.size == 0 or float(np.max(xa)) <= float(np.min(xa)):
        raise _FormUnavailable(f"{term.label}: constant variable")
    if term.form == "factor":
        distinct = np.unique(xa)
        if distinct.size > _MAX_NUMERIC_FACTOR_LEVELS:
            raise _FormUnavailable(f"{term.label}: too many distinct values for a factor")
        labels = _labels(term, ds, years)
        gmap = term.group_map()
        groups = np.array([gmap.get(str(lab), str(lab)) for lab in labels], dtype=object)
        names, inverse = np.unique(groups.astype(str), return_inverse=True)
        expo = np.bincount(inverse, weights=exposure, minlength=names.size)
        reference = str(names[np.argmax(expo)])
        kept = [str(n) for n, e in zip(names, expo) if str(n) != reference and e >= min_level_exposure]
        if not kept:
            raise _FormUnavailable(f"{term.label}: a single level after pooling")
        return {"kind": "factor", "groups": gmap, "reference": reference, "levels": tuple(kept), "exposure": {str(n): float(e) for n, e in zip(names, expo)}}
    center = float(np.median(xa))
    scale = float(np.std(xa)) or 1.0
    shift = 0.0 if float(np.min(xa)) > 0.0 else 1.0 - float(np.min(xa))
    glog = np.log(xa + shift)
    log_center, log_scale = float(np.log(center + shift)), float(np.std(glog)) or 1.0
    knots = None
    if term.form in _KNOT_PROBS:
        za = (xa - center) / scale
        knots = np.quantile(za, _KNOT_PROBS[term.form])
        if np.unique(np.round(knots, 10)).size < knots.size:
            raise _FormUnavailable(f"{term.label}: tied knots")
    basis = {"kind": "continuous", "form": term.form, "center": center, "scale": scale, "shift": shift,
             "log_center": log_center, "log_scale": log_scale, "knots": knots, "x_min": float(np.min(xa)), "x_max": float(np.max(xa))}
    basis["origin"] = _continuous_columns(basis, np.array([center]))[0]
    return basis

def _continuous_columns(basis: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """Calcule les colonnes non centrées d'un terme continu."""
    z = (x - basis["center"]) / basis["scale"]
    zlog = (np.log(np.clip(x + basis["shift"], 1e-12, None)) - basis["log_center"]) / basis["log_scale"]
    return _continuous_raw(basis["form"], z, zlog, basis["knots"])

def _factor_codes(basis: Mapping[str, Any], labels: np.ndarray) -> np.ndarray:
    """Mappe chaque modalité vers son indice de colonne (0 pour la référence)."""
    gmap = basis["groups"]
    pos = {lev: i + 1 for i, lev in enumerate(basis["levels"])}
    return np.array([pos.get(gmap.get(str(lab), str(lab)), 0) for lab in labels], dtype=np.int64)

def _term_block(term: GLMTerm, basis: Mapping[str, Any], ds: PolicyDataset, years: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Construit les colonnes et les noms d'un effet principal selon son codage appris."""
    if basis["kind"] == "factor":
        codes = _factor_codes(basis, _labels(term, ds, years))
        mat = np.zeros((codes.size, len(basis["levels"])))
        hit = codes > 0
        mat[np.flatnonzero(hit), codes[hit] - 1] = 1.0
        return mat, tuple(f"{term.variable}[{lev}]" for lev in basis["levels"])
    x = numeric_values(term.variable, ds)
    active = active_mask(term.variable, ds) & np.isfinite(x)
    x = np.where(active, x, basis["center"])
    mat = (_continuous_columns(basis, x) - basis["origin"]) * active[:, None]
    suffix = ("",) if mat.shape[1] == 1 else tuple(f".{j + 1}" for j in range(mat.shape[1]))
    return mat, tuple(f"{term.variable}:{basis['form']}{s}" for s in suffix)

def _interaction_rep(term: GLMTerm, basis: Mapping[str, Any], ds: PolicyDataset, years: np.ndarray,
                     rep: str = "slope") -> tuple[np.ndarray, tuple[str, ...]]:
    """Construit la représentation d'un terme pour une interaction d'ordre deux."""
    if basis["kind"] == "factor":
        return _term_block(term, basis, ds, years)
    x = numeric_values(term.variable, ds)
    active = active_mask(term.variable, ds) & np.isfinite(x)
    x = np.where(active, x, basis["center"])
    if rep == "log":
        col = (np.log(np.clip(x + basis["shift"], 1e-12, None)) - basis["log_center"]) / basis["log_scale"]
        label = f"{term.variable}:log"
    elif rep == "hinge":
        h = _HINGES[term.variable]
        col = np.clip(h - x, 0.0, None) / basis["scale"]
        label = f"{term.variable}:charnière{h:g}"
    else:
        col = (x - basis["center"]) / basis["scale"]
        label = f"{term.variable}:pente"
    return np.where(active, col, 0.0)[:, None], (label,)

def _interaction_block(a: tuple[np.ndarray, tuple[str, ...]], b: tuple[np.ndarray, tuple[str, ...]]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Calcule les produits deux à deux des colonnes de deux termes."""
    (ma, na), (mb, nb) = a, b
    cols = [ma[:, i] * mb[:, j] for i in range(ma.shape[1]) for j in range(mb.shape[1])]
    names = tuple(f"{x} x {y}" for x in na for y in nb)
    return np.column_stack(cols), names

@dataclass(frozen=True)
class GLMDesign:
    """Codage appris d'une spécification GLM pour construire la matrice de design.

    Args:
        spec: Spécification du GLM.
        bases: Dictionnaire associant chaque variable à sa base de codage apprise.
    """

    spec: GLMSpec
    bases: Mapping[str, Mapping[str, Any]]

    @classmethod
    def learn(cls, spec: GLMSpec, ds: PolicyDataset, years: np.ndarray, min_level_exposure: float, reference_year: int) -> GLMDesign:
        """Apprend les bases de codage de tous les termes d'une spécification.

        Args:
            spec: Spécification du GLM.
            ds: Jeu de données d'ajustement.
            years: Exercices effectifs associés aux polices.
            min_level_exposure: Exposition minimale pour conserver une modalité distincte.
            reference_year: Exercice de référence du facteur annuel.

        Returns:
            Instance `GLMDesign` contenant les bases apprises.
        """
        exposure = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
        bases = {t.variable: MappingProxyType(_learn_term(t, ds, years, exposure, min_level_exposure, reference_year)) for t in spec.terms}
        return cls(spec, MappingProxyType(bases))

    def build(self, ds: PolicyDataset, years: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict[str, slice]]:
        """Construit la matrice de design avec la constante en première colonne.

        Args:
            ds: Jeu de données à encoder.
            years: Exercices effectifs associés aux polices.

        Returns:
            Triplet `(matrice, noms_colonnes, tranches_par_terme)`.
        """
        blocks: list[np.ndarray] = [np.ones((ds.size(), 1))]
        names: list[str] = ["(constante)"]
        slices: dict[str, slice] = {}
        for t in self.spec.terms:
            mat, nm = _term_block(t, self.bases[t.variable], ds, years)
            slices[t.variable] = slice(len(names), len(names) + len(nm))
            blocks.append(mat)
            names.extend(nm)
        for a, b in self.spec.interactions:
            ta, tb = self.spec.term(a), self.spec.term(b)
            ra, rb = self.spec.reps(a, b)
            mat, nm = _interaction_block(_interaction_rep(ta, self.bases[a], ds, years, ra), _interaction_rep(tb, self.bases[b], ds, years, rb))
            slices[f"{a} x {b}"] = slice(len(names), len(names) + len(nm))
            blocks.append(mat)
            names.extend(nm)
        return np.column_stack(blocks), tuple(names), slices

    def continuous_rows(self, variable: str, x: np.ndarray) -> np.ndarray:
        """Évalue les colonnes centrées d'un effet principal continu sur une grille de valeurs.

        Args:
            variable: Nom de la variable continue.
            x: Valeurs auxquelles évaluer la base.

        Returns:
            Matrice des colonnes centrées évaluées en `x`.

        Raises:
            KeyError: Si `variable` n'est pas un terme continu de la spécification.
        """
        basis = self.bases[variable]
        if basis["kind"] != "continuous":
            raise KeyError(f"{variable!r} is not a continuous term")
        return _continuous_columns(basis, np.asarray(x, dtype=np.float64)) - basis["origin"]

# Estimation
def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Calcule la déviance de Poisson totale."""
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0.0, y * np.log(y / mu), 0.0)
    return float(2.0 * np.sum(term - (y - mu)))

def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Résout le système linéaire `a x = b` par Cholesky, stabilisation diagonale ou moindres carrés."""
    try:
        return scipy.linalg.cho_solve(scipy.linalg.cho_factor(a, check_finite=False), b, check_finite=False)
    except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
        if a.shape[0] > 1:
            jitter = np.zeros(a.shape[0], dtype=np.float64)
            jitter[1:] = 1e-8
            try:
                return scipy.linalg.cho_solve(scipy.linalg.cho_factor(a + np.diag(jitter), check_finite=False), b, check_finite=False)
            except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
                pass
        return np.linalg.lstsq(a, b, rcond=None)[0]

@dataclass(frozen=True)
class _Fit:
    """Résultat interne d'un ajustement IRLS."""

    beta: np.ndarray
    mu: np.ndarray
    information: np.ndarray
    iterations: int
    converged: bool

def _irls(x: np.ndarray, y: np.ndarray, offset: np.ndarray, *, ridge: float, beta0: Optional[np.ndarray] = None, max_iter: int = 50, tol: float = 1e-10) -> _Fit:
    """Estime les coefficients du GLM de Poisson à lien log par IRLS avec pénalité ridge hors constante."""
    p = x.shape[1]
    pen = np.full(p, float(ridge))
    # La constante n'est pas pénalisée afin de préserver l'équilibre global.
    pen[0] = 0.0
    if beta0 is None:
        beta = np.zeros(p)
        beta[0] = math.log(float(y.sum()) / float(np.exp(offset).sum()))
    else:
        beta = np.asarray(beta0, dtype=np.float64).copy()
    eta = np.clip(x @ beta + offset, -30.0, 30.0)
    mu = np.exp(eta)
    obj = _poisson_deviance(y, mu) + float(np.sum(pen * beta * beta))
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        z = (eta - offset) + (y - mu) / mu
        xw = x * mu[:, None]
        info = x.T @ xw + np.diag(pen)
        beta_new = _solve(info, xw.T @ z)
        step = 1.0
        while True:
            cand = beta + step * (beta_new - beta)
            eta_c = np.clip(x @ cand + offset, -30.0, 30.0)
            mu_c = np.exp(eta_c)
            obj_c = _poisson_deviance(y, mu_c) + float(np.sum(pen * cand * cand))
            if obj_c <= obj + 1e-12 * (abs(obj) + 1.0) or step < 1e-6:
                break
            step *= 0.5
        done = abs(obj - obj_c) <= tol * (abs(obj_c) + 0.1)
        beta, eta, mu, obj = cand, eta_c, mu_c, obj_c
        if done:
            converged = True
            break
    info = x.T @ (x * mu[:, None]) + np.diag(pen)
    return _Fit(beta, mu, info, it, converged)

# Modèle
class PoissonGLMFrequencyModel(FrequencyModel):
    """GLM de Poisson à lien logarithmique avec offset d'exposition et inférence Huber-White.

    Args:
        spec: Spécification des termes et interactions.
        name: Nom du modèle dans les sorties.
        reference_prediction_year: Exercice appliqué aux exercices absents de l'apprentissage.
        min_level_exposure: Exposition minimale en années-police d'une modalité gardée distincte.
        ridge: Terme de stabilisation numérique de l'IRLS hors constante.
        max_iter: Nombre maximal d'itérations IRLS.
        tol: Tolérance relative sur la déviance pénalisée.

    Raises:
        TypeError: Si `spec` n'est pas une instance de `GLMSpec`.
        ValueError: Si un hyperparamètre est invalide.
    """

    distribution: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"
    _SUPPORTS_FREE_EXPOSURE: ClassVar[bool] = True

    def __init__(
        self,
        spec: GLMSpec,
        *,
        name: str = "GLM",
        reference_prediction_year: int = 2024,
        min_level_exposure: float = 100.0,
        ridge: float = 0.0,
        max_iter: int = 50,
        tol: float = 1e-10,
        exposure_treatment: ExposureTreatment = "offset",
    ) -> None:
        """Initialise le modèle GLM avec sa spécification et ses réglages."""
        if not isinstance(spec, GLMSpec):
            raise TypeError(f"spec must be a GLMSpec, got {type(spec).__name__}")
        self._spec = spec
        self._name = name
        self._min_level_exposure = min_level_exposure
        self._ridge = ridge
        self._max_iter = max_iter
        self._tol = tol
        self._design: Optional[GLMDesign] = None
        self._beta: Optional[np.ndarray] = None
        self._names: Optional[tuple[str, ...]] = None
        self._slices: Optional[Mapping[str, slice]] = None
        self._covariance: Optional[np.ndarray] = None
        self._robust_covariance: Optional[np.ndarray] = None
        self._stats: Optional[Mapping[str, Any]] = None
        self.dispersion: Optional[float] = None
        super().__init__(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            spec.variables,
            include_risk_year=_YEAR in spec.variables,
            reference_prediction_year=reference_prediction_year,
            exposure_treatment=exposure_treatment,
        )

    @property
    def spec(self) -> GLMSpec:
        """Spécification des termes et interactions du modèle."""
        return self._spec

    @property
    def name(self) -> str:
        """Nom du modèle utilisé dans les sorties."""
        return self._name

    def with_spec(self, spec: GLMSpec, name: Optional[str] = None) -> PoissonGLMFrequencyModel:
        """Crée un modèle non ajusté partageant les mêmes réglages pour une autre spécification.

        Args:
            spec: Nouvelle spécification du GLM.
            name: Nom optionnel du nouveau modèle (conserve le nom courant si `None`).

        Returns:
            Instance non ajustée de `PoissonGLMFrequencyModel`.
        """
        return PoissonGLMFrequencyModel(
            spec,
            name=self._name if name is None else name,
            reference_prediction_year=self._reference_prediction_year,
            min_level_exposure=self._min_level_exposure,
            ridge=self._ridge,
            max_iter=self._max_iter,
            tol=self._tol,
            exposure_treatment=self.exposure_treatment,  # type: ignore[arg-type]
        )

    def _hyperparameters(self) -> Mapping[str, Any]:
        """Retourne les hyperparamètres sérialisables du modèle."""
        return {
            "name": self._name,
            "spec": json.dumps(self._spec.to_dict(), sort_keys=True, ensure_ascii=True),
            "min_level_exposure": self._min_level_exposure,
            "ridge": self._ridge,
            "max_iter": self._max_iter,
            "tol": self._tol,
        }

    def _with_active_features(self, active_features: tuple[str, ...]) -> Self:
        """Retire de la spécification les variables dégénérées absentes de `active_features`."""
        clone = super()._with_active_features(active_features)
        spec = self._spec
        for v in spec.variables:
            if v not in active_features and v in spec.variables:
                spec = spec.without(v)
        object.__setattr__(clone, "_spec", spec)
        object.__setattr__(clone, "_features", spec.variables)
        return clone

    def _build_design(self, design: GLMDesign, dataset: PolicyDataset, years: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict[str, slice]]:
        """Assemble la matrice de design et ajoute le régresseur d'exposition si le mode est libre."""
        x, names, slices = design.build(dataset, years)
        if self.exposure_treatment == "free":
            col = self._log_exposure_covariate(dataset)[:, None]
            slices = dict(slices)
            slices[LOG_EXPOSURE_TERM] = slice(len(names), len(names) + 1)
            x = np.column_stack([x, col])
            names = (*names, LOG_EXPOSURE_TERM)
        return x, names, slices

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        """Ajuste le GLM de Poisson par IRLS et calcule les covariances."""
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonGLMFrequencyModel")
        years = self._effective_risk_years(prepared_dataset, fitting=True)
        # Les regroupements appris sur la réponse le sont ici, sur ce seul échantillon (pas de fuite en CV).
        spec = learn_spec_fusions(self._spec, prepared_dataset, make_model=self.with_spec)
        design = GLMDesign.learn(spec, prepared_dataset, years, self._min_level_exposure, self._reference_prediction_year)
        x, names, slices = self._build_design(design, prepared_dataset, years)
        offset = np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64)
        fit = _irls(x, y, offset, ridge=self._ridge, max_iter=self._max_iter, tol=self._tol)
        n, p = x.shape
        mu = fit.mu
        cov = np.linalg.pinv(fit.information)
        info_unpen = x.T @ (x * mu[:, None])
        edf = float(p) if self._ridge == 0.0 else float(np.trace(cov @ info_unpen))
        df_resid = max(n - edf, 1.0)
        phi = float(np.sum((y - mu) ** 2 / mu) / df_resid)
        loglik = float(np.sum(y * np.log(mu) - mu - scipy.special.gammaln(y + 1.0)))
        exp_off = np.exp(np.clip(offset, -30.0, 30.0))
        mu0 = exp_off * float(y.sum() / exp_off.sum())
        aic = -2.0 * loglik + 2.0 * edf
        stats = {
            "n_obs": int(n), "n_params": int(p), "edf": edf, "deviance": _poisson_deviance(y, mu),
            "null_deviance": _poisson_deviance(y, mu0), "log_likelihood": loglik, "phi_pearson": phi,
            "aic": aic, "aicc": aic + 2.0 * edf * (edf + 1.0) / max(n - edf - 1.0, 1.0), "bic": -2.0 * loglik + edf * math.log(n),
            "balance": float(y.sum() / mu.sum()), "iterations": fit.iterations, "converged": fit.converged,
        }
        # Covariance sandwich (Huber-White, HC0) : robuste à une surdispersion qui varie entre polices,
        # comme celle des courtes expositions, qui pèsent sur la statistique de Pearson globale.
        meat = x.T @ (x * ((y - mu) ** 2)[:, None])
        robust = cov @ meat @ cov
        for arr in (fit.beta, cov, robust):
            arr.flags.writeable = False
        return self._fitted_copy(
            prepared_dataset,
            _spec=spec, _design=design, _beta=fit.beta, _names=names, _slices=MappingProxyType(slices),
            _covariance=cov, _robust_covariance=robust, _stats=MappingProxyType(stats), dispersion=phi,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        """Prédit les nombres attendus de sinistres sur le jeu de données."""
        assert self._design is not None and self._beta is not None
        years = self._effective_risk_years(dataset)
        x, _, _ = self._build_design(self._design, dataset, years)
        eta = x @ self._beta + self._total_log_offset(dataset)
        return np.exp(np.clip(eta, -30.0, 30.0))

    def _require_fitted(self) -> None:
        """Lève une erreur si le modèle n'a pas encore été ajusté."""
        if not self._is_fitted:
            raise UnfittedModelError(f"{type(self).__name__} must be fitted first")

    def diagnostics_summary(self) -> dict[str, Any]:
        """Renvoie les statistiques globales d'ajustement du modèle.

        Returns:
            Dictionnaire contenant effectifs, degrés de liberté, déviances, dispersion et critères.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        self._require_fitted()
        assert self._stats is not None
        out = dict(self._stats)
        out["mean_deviance"] = out["deviance"] / out["n_obs"]
        out["df_model"] = out["n_params"] - 1
        out["df_resid"] = out["n_obs"] - out["n_params"]
        return out

    def coefficient_table(self) -> pd.DataFrame:
        """Construit la table des coefficients, relativités, erreurs-types et p-valeurs de Wald.

        Returns:
            DataFrame contenant les estimations, les intervalles sandwich à 95 % et les tests
            Poisson, quasi-Poisson et robustes.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        self._require_fitted()
        assert self._beta is not None and self._covariance is not None and self._names is not None and self._slices is not None
        assert self._robust_covariance is not None
        se_p = np.sqrt(np.clip(np.diag(self._covariance), 0.0, None))
        se_q = se_p * math.sqrt(float(self.dispersion))
        se_r = np.sqrt(np.clip(np.diag(self._robust_covariance), 0.0, None))
        df = max(int(self._stats["n_obs"]) - int(self._stats["n_params"]), 1)
        owner = {i: "(constante)" for i in range(1)}
        for term, sl in self._slices.items():
            for i in range(sl.start, sl.stop):
                owner[i] = term
        with np.errstate(divide="ignore", invalid="ignore"):
            p_p = 2.0 * scipy.stats.norm.sf(np.abs(self._beta / se_p))
            p_q = 2.0 * scipy.stats.t.sf(np.abs(self._beta / se_q), df=df)
            p_r = 2.0 * scipy.stats.norm.sf(np.abs(self._beta / se_r))
        return pd.DataFrame(
            {
                "column": self._names, "term": [owner[i] for i in range(len(self._names))], "beta": self._beta,
                "relativity": np.exp(self._beta), "ci_low": np.exp(self._beta - _Z95 * se_r), "ci_high": np.exp(self._beta + _Z95 * se_r),
                "se_poisson": se_p, "p_poisson": p_p, "se_quasipoisson": se_q, "p_quasipoisson": p_q,
                "se_robust": se_r, "p_robust": p_r,
            }
        )

    def term_tests(self) -> pd.DataFrame:
        """Calcule les tests de Wald de nullité de chaque bloc de termes.

        Returns:
            DataFrame contenant les statistiques et p-valeurs Poisson, quasi-Poisson et sandwich.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        self._require_fitted()
        assert self._beta is not None and self._covariance is not None and self._slices is not None
        assert self._robust_covariance is not None
        phi = float(self.dispersion)
        df_res = max(int(self._stats["n_obs"]) - int(self._stats["n_params"]), 1)
        rows = []
        for term, sl in self._slices.items():
            b = self._beta[sl]
            v = self._covariance[sl, sl]
            w = float(b @ np.linalg.pinv(v) @ b)
            w_r = float(b @ np.linalg.pinv(self._robust_covariance[sl, sl]) @ b)
            k = b.size
            rows.append({"term": term, "df": k, "wald_chi2": w, "p_poisson": float(scipy.stats.chi2.sf(w, k)),
                         "F_quasipoisson": w / (k * phi), "p_quasipoisson": float(scipy.stats.f.sf(w / (k * phi), k, df_res)),
                         "wald_robust": w_r, "p_robust": float(scipy.stats.chi2.sf(w_r, k))})
        return pd.DataFrame(
            rows,
            columns=["term", "df", "wald_chi2", "p_poisson", "F_quasipoisson", "p_quasipoisson", "wald_robust", "p_robust"],
        )

    def level_relativities(self) -> pd.DataFrame:
        """Calcule les relativités des modalités de tous les termes en facteur, référence comprise.

        Returns:
            DataFrame détaillant chaque groupe, son exposition, sa relativité et son intervalle
            de confiance sandwich à 95 %.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        self._require_fitted()
        assert self._design is not None and self._beta is not None and self._robust_covariance is not None and self._slices is not None
        rows = []
        for t in self._spec.terms:
            basis = self._design.bases[t.variable]
            if basis["kind"] != "factor":
                continue
            sl = self._slices[t.variable]
            members: dict[str, list[str]] = {}
            for lev, grp in basis["groups"].items():
                members.setdefault(grp, []).append(lev)
            for grp, expo in sorted(basis["exposure"].items(), key=lambda kv: -kv[1]):
                if grp in basis["levels"]:
                    i = sl.start + basis["levels"].index(grp)
                    b, se = float(self._beta[i]), math.sqrt(max(float(self._robust_covariance[i, i]), 0.0))
                    target = grp
                else:
                    b, se = 0.0, 0.0
                    target = basis["reference"]
                rows.append({"variable": t.variable, "form": t.form, "group": grp, "coded_as": target,
                             "levels": ", ".join(sorted(members.get(grp, [grp]))), "exposure": expo,
                             "relativity": math.exp(b), "ci_low": math.exp(b - _Z95 * se), "ci_high": math.exp(b + _Z95 * se)})
        return pd.DataFrame(
            rows,
            columns=["variable", "form", "group", "coded_as", "levels", "exposure", "relativity", "ci_low", "ci_high"],
        )

    def continuous_effect(self, variable: str, grid: Optional[Sequence[float]] = None, *, reference: Optional[float] = None) -> pd.DataFrame:
        """Calcule la courbe de relativité d'un effet principal continu par rapport à une référence.

        Args:
            variable: Variable continue de la spécification.
            grid: Valeurs d'évaluation (101 points sur le domaine d'apprentissage par défaut).
            reference: Valeur de référence (médiane d'apprentissage par défaut).

        Returns:
            DataFrame aux colonnes `x`, `relativity`, `ci_low` et `ci_high` (intervalles sandwich à 95 %).

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
            KeyError: Si `variable` n'est pas un terme continu du modèle.
        """
        self._require_fitted()
        assert self._design is not None and self._beta is not None and self._covariance is not None and self._slices is not None
        basis = self._design.bases[variable]
        if basis["kind"] != "continuous":
            raise KeyError(f"{variable!r} is not a continuous term")
        xs = np.linspace(basis["x_min"], basis["x_max"], 101) if grid is None else np.asarray(grid, dtype=np.float64)
        ref = basis["center"] if reference is None else float(reference)
        sl = self._slices[variable]
        rows = _continuous_columns(basis, xs) - _continuous_columns(basis, np.array([ref]))
        eff = rows @ self._beta[sl]
        assert self._robust_covariance is not None
        cov = self._robust_covariance[sl, sl]
        se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", rows, cov, rows), 0.0, None))
        return pd.DataFrame({"x": xs, "relativity": np.exp(eff), "ci_low": np.exp(eff - _Z95 * se), "ci_high": np.exp(eff + _Z95 * se)})

    def design_matrix(self, dataset: PolicyDataset) -> tuple[np.ndarray, tuple[str, ...], Mapping[str, slice]]:
        """Construit la matrice de design de `dataset` selon le codage appris.

        Args:
            dataset: Jeu de données à encoder.

        Returns:
            Triplet `(matrice, noms_colonnes, tranches_par_terme)`.

        Raises:
            UnfittedModelError: Si le modèle n'est pas ajusté.
        """
        self._require_fitted()
        assert self._design is not None
        x, names, slices = self._build_design(self._design, dataset, self._effective_risk_years(dataset))
        return x, names, slices

    def to_json(self, path: str | Path, **extra: Any) -> None:
        """Écrit la spécification et les réglages du modèle au format JSON.

        Args:
            path: Chemin du fichier JSON à écrire.
            **extra: Champs supplémentaires inclus dans le fichier sérialisé.
        """
        payload = {
            "name": self._name,
            "spec": self._spec.to_dict(),
            "reference_prediction_year": self._reference_prediction_year,
            "min_level_exposure": self._min_level_exposure,
            "ridge": self._ridge,
            "exposure_treatment": self.exposure_treatment,
            **extra,
        }
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _rep_ok(self) -> bool:
        """Vérifie les invariants internes de l'instance."""
        if not (
            isinstance(getattr(self, "_spec", None), GLMSpec)
            and isinstance(getattr(self, "_name", None), str)
            and isinstance(getattr(self, "_min_level_exposure", None), (int, float)) and self._min_level_exposure >= 0.0
            and isinstance(getattr(self, "_ridge", None), (int, float)) and self._ridge >= 0.0
            and isinstance(getattr(self, "_max_iter", None), int) and self._max_iter >= 1
            and isinstance(getattr(self, "_tol", None), (int, float)) and self._tol > 0.0
        ):
            return False
        learned = (self._design, self._beta, self._covariance, self._robust_covariance, self._stats, self.dispersion)
        if self.__dict__.get("_is_fitted", False):
            if any(v is None for v in learned):
                return False
        elif any(v is not None for v in learned):
            return False
        return super()._rep_ok()

# Fusion de modalités apprise sur la réponse
def _strip_fuse_levels(spec: GLMSpec, *, reset_groups: bool = False) -> GLMSpec:
    """Retire `fuse_level` et `fuse_steps` de tous les termes pour éviter les réapprentissages imbriqués."""
    if not any(t.fuse_level is not None or t.fuse_steps is not None for t in spec.terms):
        return spec
    terms = tuple(
        GLMTerm(
            t.variable,
            t.form,
            () if (reset_groups and (t.fuse_level is not None or t.fuse_steps is not None)) else t.groups,
        )
        for t in spec.terms
    )
    return GLMSpec(terms, spec.interactions, spec.interaction_reps)

def _group_token_key(token: str) -> tuple[int, float, str]:
    """Clé de tri plaçant les valeurs numériques par ordre croissant avant les libellés textuels."""
    try:
        return (0, float(token), token)
    except ValueError:
        return (1, 0.0, token)

def closest_pair_stat(model: PoissonGLMFrequencyModel, term: GLMTerm) -> Optional[tuple[tuple[str, str], float]]:
    """Renvoie le couple de groupes le plus proche et sa statistique de Wald robuste (HC0).

    Args:
        model: Modèle GLM de Poisson déjà ajusté.
        term: Terme en facteur dont on compare les groupes.

    Returns:
        Couple `((groupe_a, groupe_b), statistique)` ou `None` s'il y a moins de trois groupes.
    """
    assert model._design is not None and model._beta is not None and model._covariance is not None and model._slices is not None
    basis = model._design.bases[term.variable]
    groups = [basis["reference"], *basis["levels"]]
    if len(groups) < 3:
        return None
    sl = model._slices[term.variable]
    idx = {g: (None if g == basis["reference"] else sl.start + basis["levels"].index(g)) for g in groups}
    cov_mat = (
        model._robust_covariance
        if model._robust_covariance is not None
        else model._covariance * max(float(model.dispersion or 1.0), 1.0)
    )
    if _kind(term.variable) == "continuous":
        def position(group: str) -> float:
            """Extrait la borne numérique inférieure d'un groupe pour trier les modalités ordonnées."""
            try:
                return float(group.split("+")[0])
            except ValueError:
                return math.inf

        groups_sorted = sorted(groups, key=position)
        pairs = list(zip(groups_sorted[:-1], groups_sorted[1:]))
    else:
        pairs = list(combinations(groups, 2))
    best, best_stat = None, math.inf
    for a, b in pairs:
        ia, ib = idx[a], idx[b]
        ba = 0.0 if ia is None else float(model._beta[ia])
        bb = 0.0 if ib is None else float(model._beta[ib])
        var = (0.0 if ia is None else cov_mat[ia, ia]) + (0.0 if ib is None else cov_mat[ib, ib])
        if ia is not None and ib is not None:
            var -= 2.0 * cov_mat[ia, ib]
        stat = (ba - bb) ** 2 / max(float(var), 1e-12)
        if stat < best_stat:
            best, best_stat = (a, b), stat
    return None if best is None else (best, float(best_stat))

def merge_groups(term: GLMTerm, model: PoissonGLMFrequencyModel, data: PolicyDataset, a: str, b: str) -> GLMTerm:
    """Fusionne deux groupes d'un terme en facteur sur les modalités observées dans `data`.

    Args:
        term: Terme en facteur à mettre à jour.
        model: Modèle GLM ajusté portant le codage courant du terme.
        data: Échantillon d'apprentissage servant à recenser les modalités.
        a: Libellé du premier groupe.
        b: Libellé du second groupe.

    Returns:
        Nouveau `GLMTerm` sans `fuse_level` ni `fuse_steps` réunissant les groupes `a` et `b`.
    """
    assert model._design is not None
    basis = model._design.bases[term.variable]
    labels = {str(lab) for lab in _labels(term, data, np.asarray(data.column_array(_YEAR), dtype=np.int64))}
    gmap = {lab: basis["groups"].get(lab, lab) for lab in labels}
    new = "+".join(sorted({*a.split("+"), *b.split("+")}, key=_group_token_key))
    for lab, grp in gmap.items():
        if grp in (a, b):
            gmap[lab] = new
    return GLMTerm(term.variable, term.form, tuple((lab, grp) for lab, grp in gmap.items() if grp != lab))

def learn_fusion(
    spec: GLMSpec,
    term: GLMTerm,
    data: PolicyDataset,
    *,
    level: Optional[float] = None,
    max_steps: Optional[int] = None,
    make_model: Callable[[GLMSpec], PoissonGLMFrequencyModel],
) -> GLMTerm:
    """Apprend le regroupement d'un terme en facteur sur `data` par tests de Wald robustes.

    Args:
        spec: Spécification courante du modèle.
        term: Terme en facteur à regrouper.
        data: Échantillon d'apprentissage utilisé pour estimer les fusions.
        level: Seuil de significativité en dessous duquel deux groupes ne sont plus fusionnés.
        max_steps: Nombre maximal de fusions pas à pas à effectuer (alternatif à `level`).
        make_model: Fabrique créant un GLM non ajusté à partir d'une spécification.

    Returns:
        Terme sans `fuse_level` ni `fuse_steps` portant les groupes appris.
    """
    threshold = None if level is None else float(scipy.stats.chi2.ppf(1.0 - level, 1))
    steps_limit = _MAX_ROUNDS if max_steps is None else min(int(max_steps), _MAX_ROUNDS)
    # Retire les directives de fusion des autres termes pour éviter des réapprentissages imbriqués.
    base = _strip_fuse_levels(spec)
    current = GLMTerm(term.variable, term.form)
    for _ in range(steps_limit):
        try:
            model = make_model(base.with_term(current)).fit(data)
        except (_FormUnavailable, ValueError, np.linalg.LinAlgError):
            break
        found = closest_pair_stat(model, current)
        if found is None:
            break
        if threshold is not None and found[1] >= threshold:
            break
        current = merge_groups(current, model, data, *found[0])
    return current

def learn_spec_fusions(
    spec: GLMSpec,
    data: PolicyDataset,
    *,
    make_model: Callable[[GLMSpec], PoissonGLMFrequencyModel],
) -> GLMSpec:
    """Apprend sur `data` le regroupement de chaque terme muni de `fuse_level` ou `fuse_steps`.

    Args:
        spec: Spécification de départ.
        data: Échantillon d'apprentissage utilisé pour estimer les fusions.
        make_model: Fabrique créant un GLM non ajusté à partir d'une spécification.

    Returns:
        Spécification mise à jour conservant `fuse_level`/`fuse_steps` et portant les groupes appris sur `data`.
    """
    fuse_terms = [t for t in spec.terms if t.fuse_level is not None or t.fuse_steps is not None]
    if not fuse_terms:
        return spec
    # Réinitialise les groupes descriptifs des termes à fusion apprise pour éviter toute fuite en validation croisée.
    working = _strip_fuse_levels(spec, reset_groups=True)
    for t in fuse_terms:
        learned = learn_fusion(working, t, data, level=t.fuse_level, max_steps=t.fuse_steps, make_model=make_model)
        working = working.with_term(learned)
        spec = spec.with_term(GLMTerm(t.variable, t.form, learned.groups, t.fuse_level, t.fuse_steps))
    return spec

def load_glm(path: str | Path) -> PoissonGLMFrequencyModel:
    """Recrée un modèle GLM non ajusté à partir d'un fichier JSON écrit par `to_json`.

    Args:
        path: Chemin du fichier JSON de spécification.

    Returns:
        Instance non ajustée de `PoissonGLMFrequencyModel`.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return PoissonGLMFrequencyModel(
        GLMSpec.from_dict(data["spec"]),
        name=str(data.get("name", "GLM")),
        reference_prediction_year=int(data.get("reference_prediction_year", 2024)),
        min_level_exposure=float(data.get("min_level_exposure", 100.0)),
        ridge=float(data.get("ridge", 0.0)),
        exposure_treatment=str(data.get("exposure_treatment", "offset")),  # type: ignore[arg-type]
    )

def annual_stability(model: PoissonGLMFrequencyModel, dataset: PolicyDataset) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare le modèle commun à des modèles réestimés exercice par exercice sur le même codage.

    Args:
        model: Modèle ajusté sur `dataset`.
        dataset: Échantillon préparé d'ajustement.

    Returns:
        Couple formé du DataFrame des coefficients par exercice et du dictionnaire du test de stabilité.

    Raises:
        UnfittedModelError: Si `model` n'est pas ajusté.
    """
    if not model.is_fitted:
        raise UnfittedModelError("annual_stability needs a fitted model")
    x, names, slices = model.design_matrix(dataset)
    y = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    offset = np.asarray(model._total_log_offset(dataset), dtype=np.float64)
    years = np.asarray(dataset.column_array(_YEAR), dtype=np.int64)
    year_cols = set(range(slices[_YEAR].start, slices[_YEAR].stop)) if _YEAR in slices else set()
    keep = [j for j in range(x.shape[1]) if j not in year_cols]
    stats = model.diagnostics_summary()
    rows, dev_sep, p_sep = [], 0.0, 0
    for yr in np.unique(years):
        m = years == yr
        xs = x[m][:, keep]
        used = [j for j in range(xs.shape[1]) if np.any(xs[:, j] != 0.0) and (j == 0 or np.ptp(xs[:, j]) > 0.0)]
        fit = _irls(xs[:, used], y[m], offset[m], ridge=float(model.hyperparameters["ridge"]))
        dev_sep += _poisson_deviance(y[m], fit.mu)
        p_sep += len(used)
        for j, b in zip(used, fit.beta):
            rows.append({"year": int(yr), "column": names[keep[j]], "beta": float(b), "relativity": float(np.exp(b))})
    df = p_sep - int(stats["n_params"])
    phi_eff = max(float(stats["phi_pearson"]), 1.0)
    dev_diff = max(float(stats["deviance"]) - dev_sep, 0.0)
    stat = dev_diff / phi_eff
    df_num = max(df, 1)
    df_den = max(int(stats["n_obs"]) - p_sep, 1)
    f_stat = (dev_diff / df_num) / phi_eff
    p_val = float(scipy.stats.f.sf(f_stat, df_num, df_den)) if df > 0 else 1.0
    return pd.DataFrame(rows), {
        "pooled_deviance": float(stats["deviance"]),
        "separate_deviance": dev_sep,
        "df": float(df),
        "scaled_statistic": stat,
        "f_statistic": float(f_stat),
        "p_value": p_val,
    }

# Sélection par phases
@dataclass(frozen=True)
class SelectionConfig:
    """Réglages de la sélection par phases d'un GLM de fréquence.

    Args:
        n_std_errors: Nombre d'erreurs-types de la règle de choix (1 pour la règle d'un écart-type).
        min_level_exposure: Exposition minimale d'une modalité gardée distincte.
        max_interaction_df: Nombre maximal de colonnes d'une interaction candidate.
        ridge: Terme de stabilisation numérique de l'IRLS.
        reference_prediction_year: Exercice de référence du facteur annuel.
        include_redundant_ycf: Si `False`, exclut `veh_years_claim_free` continue de la sélection
            automatique en phase II au profit de l'indicatrice `flg_missing_ycf`.
        allow_year_interactions: Si `False`, interdit les interactions impliquant l'exercice.
        transform_interactions: Si `True`, teste aussi les représentations `log` et `hinge`
            des variables continues dans les interactions.
        reentry: Si `True`, réessaie les variables écartées après les étapes de vérification.
        prefuse_level: Seuil du test de Wald quasi-Poisson utilisé pour pré-fusionner les facteurs
            lors de la réentrée.
    """

    n_std_errors: float = 1.0
    min_level_exposure: float = 100.0
    max_interaction_df: int = 20
    ridge: float = 0.0
    reference_prediction_year: int = 2024
    include_redundant_ycf: bool = False
    allow_year_interactions: bool = False
    transform_interactions: bool = True
    reentry: bool = True
    prefuse_level: float = 0.05

    def model(self, spec: GLMSpec, name: str = "GLM") -> PoissonGLMFrequencyModel:
        """Instancie un GLM non ajusté configuré avec ces réglages.

        Args:
            spec: Spécification du GLM.
            name: Nom du modèle.

        Returns:
            Instance non ajustée de `PoissonGLMFrequencyModel`.
        """
        return PoissonGLMFrequencyModel(spec, name=name, reference_prediction_year=self.reference_prediction_year,
                                        min_level_exposure=self.min_level_exposure, ridge=self.ridge)

@dataclass(frozen=True)
class _Eval:
    """Évaluation hors pli d'une spécification en validation croisée."""

    spec: GLMSpec
    fold_deviance: np.ndarray
    n_params: int
    betas: tuple[Mapping[str, float], ...]

    @property
    def total(self) -> float:
        """Somme des déviances de Poisson sur l'ensemble des plis."""
        return float(self.fold_deviance.sum())

@dataclass(frozen=True)
class SelectionResult:
    """Résultat complet de la sélection par phases.

    Args:
        spec: Spécification retenue.
        trace: Historique de toutes les évaluations candidates par étape.
        path: Trajectoire des décisions retenues du modèle de base au modèle final.
    """

    spec: GLMSpec
    trace: pd.DataFrame
    path: pd.DataFrame

@dataclass
class _Fold:
    """Données d'un pli de validation croisée et cache de ses blocs de colonnes."""

    train: PolicyDataset
    valid: PolicyDataset
    y_train: np.ndarray
    y_valid: np.ndarray
    off_train: np.ndarray
    off_valid: np.ndarray
    years_train: np.ndarray
    years_valid: np.ndarray
    exposure_train: np.ndarray
    blocks: dict[GLMTerm, Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...], Mapping[str, Any]]]] = field(default_factory=dict)
    # Regroupement appris sur le seul pli d'apprentissage pour chaque terme à `fuse_level`.
    fusions: dict[GLMTerm, GLMTerm] = field(default_factory=dict)

class PhasedGLMSelection:
    """Sélection pas à pas par phases d'un GLM de fréquence selon la règle d'un écart-type hors pli.

    Args:
        folds: Plis préparés sous forme de triplets `(train, validation, indices)`.
        reference: Échantillon d'apprentissage complet préparé utilisé pour ordonner les fusions.
        config: Réglages de la sélection.
        log: Fonction optionnelle de journalisation de la progression.

    Raises:
        ValueError: Si moins de deux plis sont fournis.
    """

    def __init__(
        self,
        folds: Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]],
        reference: PolicyDataset,
        *,
        config: SelectionConfig = SelectionConfig(),
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Initialise la sélection avec les plis et l'échantillon de référence."""
        if len(folds) < 2:
            raise ValueError("the selection needs at least two folds")
        self.config = config
        self.reference = reference
        self._log = log or (lambda _msg: None)
        self._folds = [self._make_fold(tr, va) for tr, va, _ in folds]
        self._trace: list[dict[str, Any]] = []
        self._path: list[dict[str, Any]] = []
        self._step = 0

    @staticmethod
    def _make_fold(train: PolicyDataset, valid: PolicyDataset) -> _Fold:
        """Prépare les vecteurs de réponse, d'exposition et d'exercice d'un pli."""
        def arr(ds: PolicyDataset, col: str) -> np.ndarray:
            """Extrait une colonne du jeu de données en flottant."""
            return np.asarray(ds.column_array(col), dtype=np.float64)

        return _Fold(train, valid, arr(train, "claim_number"), arr(valid, "claim_number"),
                     np.log(arr(train, "admi_risk_exposure")), np.log(arr(valid, "admi_risk_exposure")),
                     np.asarray(train.column_array(_YEAR), dtype=np.int64), np.asarray(valid.column_array(_YEAR), dtype=np.int64),
                     arr(train, "admi_risk_exposure"))

    def _block(self, fold: _Fold, term: GLMTerm) -> Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...], Mapping[str, Any]]]:
        """Calcule et met en cache les blocs d'apprentissage et de validation d'un terme."""
        if term not in fold.blocks:
            try:
                basis = _learn_term(term, fold.train, fold.years_train, fold.exposure_train, self.config.min_level_exposure, self.config.reference_prediction_year)
            except _FormUnavailable:
                fold.blocks[term] = None
            else:
                tr, names = _term_block(term, basis, fold.train, fold.years_train)
                va, _ = _term_block(term, basis, fold.valid, fold.years_valid)
                fold.blocks[term] = (tr, va, names, basis)
        return fold.blocks[term]

    def _fold_spec(self, fold: _Fold, spec: GLMSpec) -> GLMSpec:
        """Remplace chaque terme à fusion apprise par le regroupement estimé sur `fold.train`."""
        fuse_terms = [t for t in spec.terms if t.fuse_level is not None or t.fuse_steps is not None]
        if not fuse_terms:
            return spec
        # Réinitialise les groupes descriptifs des termes non encore résolus pour éviter toute fuite hors pli.
        working = _strip_fuse_levels(spec, reset_groups=True)
        for t in fuse_terms:
            if t not in fold.fusions:
                fold.fusions[t] = learn_fusion(
                    working,
                    t,
                    fold.train,
                    level=t.fuse_level,
                    max_steps=t.fuse_steps,
                    make_model=self.config.model,
                )
            working = working.with_term(fold.fusions[t])
        return working

    def _matrices(self, fold: _Fold, spec: GLMSpec) -> Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...]]]:
        """Assemble les matrices de design d'apprentissage et de validation d'un pli."""
        spec = self._fold_spec(fold, spec)
        tr_blocks, va_blocks, names = [np.ones((fold.y_train.size, 1))], [np.ones((fold.y_valid.size, 1))], ["(constante)"]
        bases = {}
        for t in spec.terms:
            blk = self._block(fold, t)
            if blk is None:
                return None
            tr_blocks.append(blk[0])
            va_blocks.append(blk[1])
            names.extend(blk[2])
            bases[t.variable] = blk[3]
        for a, b in spec.interactions:
            ta, tb = spec.term(a), spec.term(b)
            rep = [(_interaction_rep(t, bases[t.variable], fold.train, fold.years_train, r),
                    _interaction_rep(t, bases[t.variable], fold.valid, fold.years_valid, r)) for t, r in zip((ta, tb), spec.reps(a, b))]
            m_tr, nm = _interaction_block(rep[0][0], rep[1][0])
            m_va, _ = _interaction_block(rep[0][1], rep[1][1])
            tr_blocks.append(m_tr)
            va_blocks.append(m_va)
            names.extend(nm)
        return np.column_stack(tr_blocks), np.column_stack(va_blocks), tuple(names)

    def evaluate(self, spec: GLMSpec, warm: Optional[_Eval] = None) -> Optional[_Eval]:
        """Évalue une spécification par déviance de Poisson hors pli sur tous les plis.

        Args:
            spec: Spécification candidate à évaluer.
            warm: Évaluation précédente utilisée pour initialiser l'IRLS à chaud.

        Returns:
            Objet `_Eval` contenant les déviances par pli, ou `None` si la spécification est inconstructible.
        """
        devs, betas, n_params = [], [], 0
        for k, fold in enumerate(self._folds):
            mats = self._matrices(fold, spec)
            if mats is None:
                return None
            x_tr, x_va, names = mats
            beta0 = None
            if warm is not None:
                prev = warm.betas[k]
                beta0 = np.array([prev.get(nm, 0.0) for nm in names])
            fit = _irls(x_tr, fold.y_train, fold.off_train, ridge=self.config.ridge, beta0=beta0)
            mu = np.exp(np.clip(x_va @ fit.beta + fold.off_valid, -30.0, 30.0))
            devs.append(_poisson_deviance(fold.y_valid, mu))
            betas.append(MappingProxyType(dict(zip(names, fit.beta.tolist()))))
            n_params = max(n_params, len(names))
        return _Eval(spec, np.array(devs), n_params, tuple(betas))

    def _choose(self, step: str, phase: str, current: _Eval, candidates: Sequence[tuple[str, _Eval]], *, adds: bool = False) -> Optional[_Eval]:
        """Sélectionne le modèle le plus parcimonieux à moins d'une erreur-type appariée du meilleur."""
        pool = [("(modèle courant)", current), *candidates]
        best = min(pool, key=lambda c: c[1].total)[1]
        n_valid = [f.y_valid.size for f in self._folds]
        rows = []
        for label, ev in pool:
            vs_best = paired_fold_comparison(ev.fold_deviance, best.fold_deviance, min_tolerance=0.0, n_std_errors=self.config.n_std_errors)
            vs_cur = paired_fold_comparison(ev.fold_deviance, current.fold_deviance, min_tolerance=0.0, n_std_errors=self.config.n_std_errors)
            rows.append({"step": self._step, "phase": phase, "action": step, "candidate": label, "k": ev.n_params,
                         "cv_mean_deviance": float(np.mean(ev.fold_deviance / np.asarray(n_valid))), "cv_total_deviance": ev.total,
                         "delta_vs_current": vs_cur.delta, "se_vs_current": vs_cur.std_error, "folds_won_vs_current": vs_cur.folds_won,
                         "delta_vs_best": vs_best.delta, "tolerance_vs_best": vs_best.tolerance,
                         "within_tolerance": vs_best.delta <= vs_best.tolerance,
                         "improves_current": vs_cur.delta < -vs_cur.tolerance, "chosen": False, "_ev": ev})
        eligible = [r for r in rows if r["within_tolerance"] and (not adds or r["_ev"] is current or r["improves_current"])]
        chosen = min(eligible, key=lambda r: (r["k"], r["cv_total_deviance"]))
        chosen["chosen"] = True
        ev = chosen["_ev"]
        self._trace.extend({k: v for k, v in r.items() if k != "_ev"} for r in rows)
        self._step += 1
        if ev is current:
            return None
        self._path.append({"step": self._step, "phase": phase, "action": step, "change": chosen["candidate"], "k": ev.n_params,
                           "cv_mean_deviance": chosen["cv_mean_deviance"], "delta_vs_previous": chosen["delta_vs_current"],
                           "se_vs_previous": chosen["se_vs_current"], "spec": ev.spec.describe()})
        self._log(f"  [{phase}] {step} : {chosen['candidate']} (k={ev.n_params}, écart {chosen['delta_vs_current']:+.1f}, ET {chosen['se_vs_current']:.1f})")
        return ev

    def _forms_to_try(self, variable: str) -> tuple[str, ...]:
        """Détermine les formes candidates d'une variable à l'entrée."""
        out = []
        for form in _allowed_forms(variable):
            if form == "factor" and _kind(variable) == "continuous":
                distinct = np.unique(np.asarray(self.reference.column_array(variable), dtype=np.float64))
                if np.isfinite(distinct).sum() > _MAX_NUMERIC_FACTOR_LEVELS:
                    continue
            out.append(form)
        return tuple(out)

    def _has_mergeable_levels(self, term: GLMTerm) -> bool:
        """Indique si le facteur compte au moins trois modalités suffisamment exposées (sans lire la cible)."""
        years = np.asarray(self.reference.column_array(_YEAR), dtype=np.int64)
        exposure = np.asarray(self.reference.column_array("admi_risk_exposure"), dtype=np.float64)
        labels = _labels(term, self.reference, years)
        names, inverse = np.unique(labels.astype(str), return_inverse=True)
        expo = np.bincount(inverse, weights=exposure, minlength=names.size)
        return int(np.sum(expo >= self.config.min_level_exposure)) >= 3

    def _entry_candidates(self, spec: GLMSpec, variables: Sequence[str], prefuse: bool) -> list[tuple[str, GLMSpec]]:
        """Construit les spécifications candidates à l'ajout d'une variable."""
        present = set(spec.variables)
        out: list[tuple[str, GLMSpec]] = []
        for v in variables:
            if v in present:
                # Si la géographie est entrée en région, la réentrée propose aussi les provinces pré-fusionnées.
                if prefuse and _kind(v) == "geo" and spec.term(v).form == "region":
                    prov_term = GLMTerm(v, "province")
                    if self._has_mergeable_levels(prov_term):
                        fused = GLMTerm(v, "province", fuse_level=self.config.prefuse_level)
                        out.append((f"{v} : region -> province pré-fusionné", spec.with_term(fused)))
                continue
            parent = _PARENT.get(v)
            base, prefix = spec, ""
            if parent is not None and parent not in present:
                # Bloc atomique parent + enfant, seulement pour un parent catégoriel de la même liste.
                if parent not in variables or _allowed_forms(parent) != ("factor",) or _PARENT.get(parent) is not None:
                    continue
                base, prefix = spec.with_term(GLMTerm(parent, "factor")), f"+ {parent}:factor "
            for form in self._forms_to_try(v):
                term = GLMTerm(v, form)
                out.append((f"{prefix}+ {v}:{form}", base.with_term(term)))
                if prefuse and not prefix and _is_factor(term) and v != _YEAR and self._has_mergeable_levels(term):
                    fused = GLMTerm(v, form, fuse_level=self.config.prefuse_level)
                    out.append((f"+ {v}:{form} pré-fusionné", base.with_term(fused)))
        return out

    def _forward(self, current: _Eval, phase_name: str, variables: Sequence[str], *, prefuse: bool = False) -> _Eval:
        """Ajoute pas à pas les variables retenues pour une phase."""
        for _ in range(_MAX_ROUNDS):
            cands = []
            for label, spec in self._entry_candidates(current.spec, variables, prefuse):
                ev = self.evaluate(spec, warm=current)
                if ev is not None:
                    cands.append((label, ev))
            if not cands:
                return current
            chosen = self._choose("ajout", phase_name, current, cands, adds=True)
            if chosen is None:
                return current
            current = chosen
        return current

    def _backward(self, current: _Eval) -> _Eval:
        """Retire pas à pas les variables dont la suppression reste dans la tolérance."""
        for _ in range(_MAX_ROUNDS):
            cands = []
            for v in current.spec.variables:
                if v == _YEAR:
                    continue
                spec = current.spec.without(v)
                ev = self.evaluate(spec, warm=current)
                if ev is not None:
                    cands.append((f"- {v}", ev))
            if not cands:
                return current
            chosen = self._choose("retrait", "vérification", current, cands)
            if chosen is None:
                return current
            current = chosen
        return current

    def _fuse(self, current: _Eval) -> _Eval:
        """Fusionne pas à pas les modalités proches des termes en facteur, avec apprentissage strict dans chaque pli."""
        for _ in range(_MAX_ROUNDS):
            cands = []
            for t in current.spec.terms:
                if not _is_factor(t) or t.variable == _YEAR or t.fuse_level is not None:
                    continue
                if not self._has_mergeable_levels(t):
                    continue
                next_steps = (t.fuse_steps or 0) + 1
                cand_term = GLMTerm(t.variable, t.form, fuse_steps=next_steps)
                ev = self.evaluate(current.spec.with_term(cand_term), warm=None)
                if ev is not None and ev.n_params < current.n_params:
                    cands.append((f"{t.variable} : fusion étape {next_steps}", ev))
            if not cands:
                return current
            chosen = self._choose("fusion", "vérification", current, cands)
            if chosen is None:
                return current
            current = chosen
        return current

    def _reforms(self, current: _Eval) -> _Eval:
        """Réexamine les formes fonctionnelles des variables continues retenues."""
        for _ in range(_MAX_ROUNDS):
            cands = []
            for t in current.spec.terms:
                if _kind(t.variable) != "continuous" or t.form == "factor":
                    continue
                for form in CONTINUOUS_FORMS:
                    if form == t.form:
                        continue
                    ev = self.evaluate(current.spec.with_term(GLMTerm(t.variable, form)), warm=current)
                    if ev is not None:
                        cands.append((f"{t.variable} : {t.form} -> {form}", ev))
            if not cands:
                return current
            chosen = self._choose("forme", "vérification", current, cands)
            if chosen is None:
                return current
            current = chosen
        return current

    def _rep_width(self, spec: GLMSpec, variable: str) -> Optional[int]:
        """Calcule le nombre de colonnes d'un terme dans une interaction sur le premier pli."""
        fold = self._folds[0]
        resolved = self._fold_spec(fold, spec)
        blk = self._block(fold, resolved.term(variable))
        if blk is None:
            return None
        return len(blk[3]["levels"]) if blk[3]["kind"] == "factor" else 1

    def _interaction_reps(self, spec: GLMSpec, a: str, b: str) -> list[tuple[str, str]]:
        """Construit les couples de représentations candidats pour l'interaction `a x b`."""

        def options(variable: str) -> list[str]:
            """Liste les représentations admissibles d'une variable en interaction."""
            term = spec.term(variable)
            if not self.config.transform_interactions or term.form not in CONTINUOUS_FORMS:
                return ["slope"]
            out = ["slope"]
            if term.form == "log":
                out.append("log")
            if variable in _HINGES:
                out.append("hinge")
            return out

        return [(ra, rb) for ra in options(a) for rb in options(b)]

    def _interactions(self, current: _Eval) -> _Eval:
        """Ajoute pas à pas les interactions d'ordre deux retenues."""
        for _ in range(_MAX_ROUNDS):
            cands = []
            present = set(current.spec.interactions)
            for a, b in combinations(current.spec.variables, 2):
                if (a, b) in present or (b, a) in present:
                    continue
                if not self.config.allow_year_interactions and _YEAR in (a, b):
                    continue
                wa, wb = self._rep_width(current.spec, a), self._rep_width(current.spec, b)
                if wa is None or wb is None or wa * wb > self.config.max_interaction_df:
                    continue
                for ra, rb in self._interaction_reps(current.spec, a, b):
                    spec = current.spec.with_interaction(a, b, (ra, rb))
                    ev = self.evaluate(spec, warm=current)
                    if ev is not None:
                        la = a if ra == "slope" else f"{ra}({a})"
                        lb = b if rb == "slope" else f"{rb}({b})"
                        cands.append((f"+ {la} x {lb}", ev))
            if not cands:
                return current
            chosen = self._choose("interaction", "interactions", current, cands, adds=True)
            if chosen is None:
                return current
            current = chosen
        return current

    def _reentry(self, current: _Eval, variables: Sequence[str]) -> _Eval:
        """Réessaie les variables écartées puis revérifie les fusions de modalités."""
        before = current
        current = self._forward(current, "réentrée", variables, prefuse=True)
        if current is not before:
            self._log("réentrée : fusions de modalités")
            current = self._fuse(current)
        return current

    def run(self) -> SelectionResult:
        """Exécute la sélection complète par phases et renvoie le résultat.

        Returns:
            Instance `SelectionResult` contenant la spécification finale, la trace et la trajectoire.
        """
        base = GLMSpec((GLMTerm(_YEAR, "factor"),))
        current = self.evaluate(base)
        assert current is not None
        n_valid = np.asarray([f.y_valid.size for f in self._folds])
        self._path.append({"step": 0, "phase": "base", "action": "base", "change": f"{_YEAR}:factor", "k": current.n_params,
                           "cv_mean_deviance": float(np.mean(current.fold_deviance / n_valid)), "delta_vs_previous": float("nan"),
                           "se_vs_previous": float("nan"), "spec": base.describe()})
        labels = {ModelingPhase.PHASE_1_DRIVER_VEHICLE: "phase I", ModelingPhase.PHASE_2_CONTRACT_HISTORY: "phase II",
                  ModelingPhase.PHASE_3_GEOGRAPHIC: "phase III"}
        all_variables: list[str] = []
        for phase, variables in phase_variables().items():
            if not self.config.include_redundant_ycf:
                variables = tuple(v for v in variables if v != "veh_years_claim_free")
            all_variables.extend(variables)
            self._log(f"{labels[phase]} : {', '.join(variables)}")
            current = self._forward(current, labels[phase], variables)
        self._log("vérification : retraits")
        current = self._backward(current)
        self._log("vérification : formes fonctionnelles")
        current = self._reforms(current)
        self._log("vérification : fusions de modalités")
        current = self._fuse(current)
        if self.config.reentry:
            self._log("réentrée des variables écartées (phases I à III)")
            current = self._reentry(current, all_variables)
        self._log("interactions d'ordre deux")
        current = self._interactions(current)
        trace = pd.DataFrame(self._trace)
        path = pd.DataFrame(self._path)
        return SelectionResult(current.spec, trace, path)
