"""GLM de Poisson pour la fréquence des sinistres : modèle et sélection par phases.

Le modèle est décrit par une spécification : une liste de termes (variable, forme fonctionnelle,
regroupement de modalités) et d'interactions d'ordre deux. Les éléments de la matrice de design
(centres, échelles, nœuds, modalités, référence) sont appris sur l'échantillon d'ajustement puis
réappliqués tels quels en prédiction. L'estimation est le maximum de vraisemblance de Poisson à lien
logarithmique avec ``log(e_i)`` en offset (IRLS) ; l'inférence est quasi-Poisson.

La sélection suit la modélisation par phases : à partir d'une base qui contient l'exercice, la phase I
(conducteur et véhicule), puis la phase II (contrat et historique), puis la phase III (géographie)
ajoutent une variable à la fois, chaque variable restante de la phase étant essayée sous toutes ses
formes ; une variable définie sur un sous-ensemble (âge du conducteur additionnel) entre au besoin en
bloc avec son indicatrice parente. Un retrait pas à pas, la révision des formes et la fusion des
modalités suivent, puis une réentrée des variables écartées (facteurs aussi essayés pré-fusionnés) et
enfin les interactions d'ordre deux : pente standardisée, logarithme si l'effet principal est ``log``
ou charnière des jeunes conducteurs, sans l'exercice par défaut (les pentes tarifaires mettent en
commun tous les exercices). Chaque décision applique la règle d'un écart-type sur les mêmes plis de
validation croisée : parmi le modèle courant et ses candidats, on retient le plus simple dont la
déviance hors pli totale reste à moins d'une erreur-type appariée de la meilleure.
"""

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
    NUMERIC_FEATURES,
    PHASE_FEATURES,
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
    "load_glm",
    "numeric_values",
    "phase_variables",
]

# ---------------------------------------------------------------------------------------------
# Registre des variables
# ---------------------------------------------------------------------------------------------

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
# Terme dont la présence conditionne celle d'un autre : une variable définie sur un sous-ensemble
# (l'âge du conducteur additionnel n'existe que s'il est déclaré, les années sans sinistre que si
# elles sont renseignées) ou une indicatrice de borne qui corrige l'effet de sa variable.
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
# Quantiles des nœuds des splines cubiques naturelles à 3, 4 et 5 nœuds (Harrell).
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
# Représentations à un degré de liberté d'une variable continue dans une interaction (Slides 32-33) :
# pente standardisée (défaut), logarithme standardisé (cohérent avec un effet principal ``log``) ou
# charnière ``max(0, h - x)`` qui concentre l'interaction sur les petites valeurs (jeunes conducteurs).
INTERACTION_REPS: Final[tuple[str, ...]] = ("slope", "log", "hinge")
_HINGES: Final[Mapping[str, float]] = MappingProxyType({"driv_m_age": 30.0})


def phase_variables() -> dict[ModelingPhase, tuple[str, ...]]:
    """Variables candidates de chaque phase, indicatrices comprises (rattachées à la variable signalée).

    Returns:
        Dictionnaire phase -> variables, dans l'ordre du registre des phases.
    """
    out: dict[ModelingPhase, tuple[str, ...]] = {}
    for phase in sorted(ModelingPhase, key=lambda p: p.value):
        base = PHASE_FEATURES[phase]
        flags = tuple(f for f, target in _FLAG_OF.items() if target in base)
        out[phase] = tuple(base) + flags
    return out


def _kind(variable: str) -> str:
    """Nature d'une variable : ``year``, ``geo``, ``categorical``, ``binary`` ou ``continuous``."""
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
    """Formes admises pour une variable."""
    kind = _kind(variable)
    if kind == "geo":
        return _GEO_FORMS
    if kind == "continuous":
        return CONTINUOUS_FORMS + ("factor",)
    return ("factor",)


def _is_factor(term: GLMTerm) -> bool:
    """Vrai si le terme est codé par des indicatrices de modalités."""
    return term.form == "factor" or term.form in _GEO_FORMS


# ---------------------------------------------------------------------------------------------
# Spécification
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GLMTerm:
    """Effet principal d'une variable.

    Args:
        variable: Colonne du jeu de données.
        form: Forme fonctionnelle (``lin``, ``log``, ``quad``, ``ns3``, ``ns4``, ``ns5``, ``factor``,
            ou ``region``, ``province``, ``postcode`` pour la géographie).
        groups: Fusions de modalités, couples ``(modalité, groupe)`` ; une modalité absente reste seule.
    """

    variable: str
    form: str
    groups: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.form not in _allowed_forms(self.variable):
            raise ValueError(f"form {self.form!r} is not allowed for {self.variable!r}")
        if self.groups and not _is_factor(self):
            raise ValueError(f"groups are only allowed on factor terms, got {self!r}")
        object.__setattr__(self, "groups", tuple(sorted((str(a), str(b)) for a, b in self.groups)))

    @property
    def label(self) -> str:
        """Libellé court ``variable:forme``."""
        return f"{self.variable}:{self.form}"

    def group_map(self) -> dict[str, str]:
        """Dictionnaire modalité -> groupe."""
        return dict(self.groups)


def _rep_allowed(term: GLMTerm, rep: str) -> bool:
    """Vrai si ``rep`` est une représentation admise de ``term`` dans une interaction."""
    if rep == "slope":
        return True
    if term.form not in CONTINUOUS_FORMS:
        return False
    return rep == "log" or (rep == "hinge" and term.variable in _HINGES)


@dataclass(frozen=True)
class GLMSpec:
    """Spécification d'un GLM de fréquence : effets principaux et interactions d'ordre deux.

    Args:
        terms: Un terme au plus par variable.
        interactions: Couples de variables présentes parmi les termes.
        interaction_reps: Représentations non standard des variables continues d'une interaction,
            quadruplets ``(a, b, rep_a, rep_b)`` pris dans ``INTERACTION_REPS`` ; une interaction absente
            de la liste croise les pentes standardisées (``slope``) ou les indicatrices des facteurs.
    """

    terms: tuple[GLMTerm, ...]
    interactions: tuple[tuple[str, str], ...] = ()
    interaction_reps: tuple[tuple[str, str, str, str], ...] = ()

    def __post_init__(self) -> None:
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
        """Représentations de ``a`` et ``b`` dans leur interaction (``slope`` par défaut)."""
        for x, y, rx, ry in self.interaction_reps:
            if (x, y) == (a, b):
                return rx, ry
            if (x, y) == (b, a):
                return ry, rx
        return "slope", "slope"

    @property
    def variables(self) -> tuple[str, ...]:
        """Variables des effets principaux."""
        return tuple(t.variable for t in self.terms)

    def term(self, variable: str) -> GLMTerm:
        """Terme d'une variable."""
        return next(t for t in self.terms if t.variable == variable)

    def _kept_reps(self, terms: Sequence[GLMTerm], pairs: Sequence[tuple[str, str]]) -> tuple[tuple[str, str, str, str], ...]:
        """Représentations encore valides pour de nouveaux termes et de nouvelles interactions."""
        by_var = {t.variable: t for t in terms}
        kept = []
        for a, b, ra, rb in self.interaction_reps:
            if (a, b) in pairs and _rep_allowed(by_var[a], ra) and _rep_allowed(by_var[b], rb):
                kept.append((a, b, ra, rb))
        return tuple(kept)

    def with_term(self, term: GLMTerm) -> GLMSpec:
        """Ajoute ou remplace le terme de ``term.variable`` (les représentations devenues invalides retombent sur la pente)."""
        terms = tuple(t for t in self.terms if t.variable != term.variable) + (term,)
        return GLMSpec(terms, self.interactions, self._kept_reps(terms, self.interactions))

    def without(self, variable: str) -> GLMSpec:
        """Retire une variable, les termes qui en dépendent et leurs interactions."""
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
        """Ajoute l'interaction entre deux variables présentes, avec les représentations ``reps`` de ``a`` et ``b``."""
        return GLMSpec(self.terms, self.interactions + ((a, b),), self.interaction_reps + ((a, b, *reps),))

    def to_dict(self) -> dict[str, Any]:
        """Représentation sérialisable (``interaction_reps`` n'est écrit que s'il est non vide)."""
        out: dict[str, Any] = {
            "terms": [{"variable": t.variable, "form": t.form, "groups": [list(g) for g in t.groups]} for t in self.terms],
            "interactions": [list(p) for p in self.interactions],
        }
        if self.interaction_reps:
            out["interaction_reps"] = [list(r) for r in self.interaction_reps]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GLMSpec:
        """Reconstruit une spécification depuis ``to_dict`` (les fichiers sans ``interaction_reps`` restent lisibles)."""
        terms = tuple(
            GLMTerm(str(t["variable"]), str(t["form"]), tuple((str(a), str(b)) for a, b in t.get("groups", ())))
            for t in data["terms"]
        )
        reps = tuple(tuple(str(v) for v in r) for r in data.get("interaction_reps", ()))
        return cls(terms, tuple((str(a), str(b)) for a, b in data.get("interactions", ())), reps)  # type: ignore[arg-type]

    def describe(self) -> str:
        """Description en une ligne."""
        parts = []
        for t in self.terms:
            groups = f" ({len({g for _, g in t.groups})} groupes fusionnés)" if t.groups else ""
            parts.append(f"{t.label}{groups}")
        for a, b in self.interactions:
            ra, rb = self.reps(a, b)
            la = a if ra == "slope" else f"{ra}({a})"
            lb = b if rb == "slope" else f"{rb}({b})"
            parts.append(f"{la} x {lb}")
        return " + ".join(parts)


# ---------------------------------------------------------------------------------------------
# Construction de la matrice de design
# ---------------------------------------------------------------------------------------------


class _FormUnavailable(ValueError):
    """La forme ne peut pas être construite sur cet échantillon (nœuds confondus, variable constante)."""


def _province(prefix: np.ndarray) -> np.ndarray:
    """Province belge déduite des deux premiers chiffres du code postal."""
    p = np.asarray(prefix, dtype=np.int64)
    out = np.full(p.shape, "inconnue", dtype=object)
    for lo, hi, name in _PROVINCES:
        out[(p >= lo) & (p <= hi)] = name
    return out


def _region(prefix: np.ndarray) -> np.ndarray:
    """Région belge (Bruxelles, Flandre, Wallonie) déduite du code postal."""
    prov = _province(prefix)
    return np.where(prov == "Bruxelles", "Bruxelles", np.where(np.isin(prov, list(_WALLONIA)), "Wallonie", "Flandre")).astype(object)


def active_mask(variable: str, ds: PolicyDataset) -> np.ndarray:
    """Polices sur lesquelles une variable est définie (sous-ensemble signalé par son terme parent)."""
    if variable == "driv_y_age":
        return np.asarray(ds.column_array("driv_y_add_flg"), dtype=np.float64) == 1.0
    if variable == "veh_years_claim_free":
        return np.asarray(ds.column_array("flg_missing_ycf"), dtype=np.float64) == 0.0
    return np.ones(ds.size(), dtype=bool)


def _labels(term: GLMTerm, ds: PolicyDataset, years: np.ndarray) -> np.ndarray:
    """Modalités brutes (avant fusion) d'un terme codé en facteur."""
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
    """Valeurs numériques d'une variable continue."""
    return np.asarray(ds.column_array(variable), dtype=np.float64)


def _rcs(z: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Base de spline cubique naturelle (linéaire au-delà des nœuds extrêmes), pente comprise."""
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
    """Colonnes d'une forme continue sur l'échelle standardisée."""
    if form == "lin":
        return z[:, None]
    if form == "log":
        return zlog[:, None]
    if form == "quad":
        return np.column_stack([z, z * z])
    assert knots is not None
    return _rcs(z, knots)


def _learn_term(term: GLMTerm, ds: PolicyDataset, years: np.ndarray, exposure: np.ndarray, min_level_exposure: float, reference_year: int) -> dict[str, Any]:
    """Apprend les éléments de codage d'un terme sur l'échantillon d'ajustement."""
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
    """Colonnes non centrées d'un terme continu."""
    z = (x - basis["center"]) / basis["scale"]
    zlog = (np.log(np.clip(x + basis["shift"], 1e-12, None)) - basis["log_center"]) / basis["log_scale"]
    return _continuous_raw(basis["form"], z, zlog, basis["knots"])


def _factor_codes(basis: Mapping[str, Any], labels: np.ndarray) -> np.ndarray:
    """Indice de colonne (0 = référence) de chaque police pour un terme en facteur."""
    gmap = basis["groups"]
    pos = {lev: i + 1 for i, lev in enumerate(basis["levels"])}
    return np.array([pos.get(gmap.get(str(lab), str(lab)), 0) for lab in labels], dtype=np.int64)


def _term_block(term: GLMTerm, basis: Mapping[str, Any], ds: PolicyDataset, years: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    """Colonnes d'un effet principal selon le codage appris."""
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
    """Représentation d'un terme dans une interaction : indicatrices d'un facteur ou une colonne continue.

    Pour une variable continue, ``rep`` choisit la colonne (nulle hors du sous-ensemble actif) :
    ``slope`` la pente standardisée ``(x - médiane) / écart-type`` ; ``log`` le logarithme standardisé
    ``(log(x + shift) - log(médiane + shift)) / écart-type`` du même domaine que l'effet principal
    ``log`` ; ``hinge`` la charnière ``max(0, h - x) / écart-type`` (``h`` = 30 ans pour ``driv_m_age``).
    """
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
    """Produits deux à deux des colonnes de deux termes."""
    (ma, na), (mb, nb) = a, b
    cols = [ma[:, i] * mb[:, j] for i in range(ma.shape[1]) for j in range(mb.shape[1])]
    names = tuple(f"{x} x {y}" for x in na for y in nb)
    return np.column_stack(cols), names


@dataclass(frozen=True)
class GLMDesign:
    """Codage appris d'une spécification : bases des termes (centres, échelles, nœuds, modalités, référence)."""

    spec: GLMSpec
    bases: Mapping[str, Mapping[str, Any]]

    @classmethod
    def learn(cls, spec: GLMSpec, ds: PolicyDataset, years: np.ndarray, min_level_exposure: float, reference_year: int) -> GLMDesign:
        exposure = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
        bases = {t.variable: MappingProxyType(_learn_term(t, ds, years, exposure, min_level_exposure, reference_year)) for t in spec.terms}
        return cls(spec, MappingProxyType(bases))

    def build(self, ds: PolicyDataset, years: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict[str, slice]]:
        """Matrice de design (constante en première colonne), noms et blocs par terme."""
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
        """Colonnes centrées de l'effet principal continu de ``variable`` évaluées aux valeurs ``x``."""
        basis = self.bases[variable]
        if basis["kind"] != "continuous":
            raise KeyError(f"{variable!r} is not a continuous term")
        return _continuous_columns(basis, np.asarray(x, dtype=np.float64)) - basis["origin"]


# ---------------------------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------------------------


def _poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Déviance de Poisson totale."""
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0.0, y * np.log(y / mu), 0.0)
    return float(2.0 * np.sum(term - (y - mu)))


def _solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Résout ``a x = b`` (Cholesky, moindres carrés en secours)."""
    try:
        return scipy.linalg.cho_solve(scipy.linalg.cho_factor(a, check_finite=False), b, check_finite=False)
    except (np.linalg.LinAlgError, scipy.linalg.LinAlgError):
        return np.linalg.lstsq(a, b, rcond=None)[0]


@dataclass(frozen=True)
class _Fit:
    """Résultat d'un ajustement IRLS."""

    beta: np.ndarray
    mu: np.ndarray
    information: np.ndarray
    iterations: int
    converged: bool


def _irls(x: np.ndarray, y: np.ndarray, offset: np.ndarray, *, ridge: float, beta0: Optional[np.ndarray] = None, max_iter: int = 50, tol: float = 1e-10) -> _Fit:
    """Maximum de vraisemblance de Poisson à lien log par IRLS, avec un léger terme de stabilisation.

    Le terme ``ridge * ||beta||^2`` (constante exclue) garantit l'existence de l'estimateur quand une
    modalité n'a aucun sinistre ; la constante n'étant pas pénalisée, l'équilibre global est exact.
    """
    p = x.shape[1]
    pen = np.full(p, float(ridge))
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


# ---------------------------------------------------------------------------------------------
# Modèle
# ---------------------------------------------------------------------------------------------


class PoissonGLMFrequencyModel(FrequencyModel):
    """GLM de Poisson à lien logarithmique, ``log(e_i)`` en offset, inférence quasi-Poisson.

    Args:
        spec: Spécification des termes et interactions.
        name: Nom du modèle dans les sorties.
        reference_prediction_year: Exercice appliqué aux polices d'un exercice absent de l'apprentissage.
        min_level_exposure: Exposition minimale (années-police) d'une modalité gardée distincte ;
            les modalités plus rares rejoignent la référence (même seuil que le prétraitement commun).
        ridge: Terme de stabilisation numérique de l'IRLS (constante exclue).
        max_iter: Nombre maximal d'itérations IRLS.
        tol: Tolérance relative sur la déviance pénalisée.

    Raises:
        TypeError: Si ``spec`` n'est pas une GLMSpec.
        ValueError: Si un hyperparamètre est invalide.
    """

    distribution: ClassVar[str] = "poisson"
    link_function: ClassVar[str] = "log"

    def __init__(
        self,
        spec: GLMSpec,
        *,
        name: str = "GLM",
        reference_prediction_year: int = 2024,
        min_level_exposure: float = 100.0,
        ridge: float = 1e-4,
        max_iter: int = 50,
        tol: float = 1e-10,
    ) -> None:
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
        self._stats: Optional[Mapping[str, Any]] = None
        self.dispersion: Optional[float] = None
        super().__init__(
            ModelingPhase.PHASE_3_GEOGRAPHIC,
            spec.variables,
            include_risk_year=_YEAR in spec.variables,
            reference_prediction_year=reference_prediction_year,
            exposure_treatment="offset",
        )

    @property
    def spec(self) -> GLMSpec:
        """Spécification du modèle."""
        return self._spec

    @property
    def name(self) -> str:
        """Nom du modèle."""
        return self._name

    def with_spec(self, spec: GLMSpec, name: Optional[str] = None) -> PoissonGLMFrequencyModel:
        """Modèle non ajusté de même réglage pour une autre spécification."""
        return PoissonGLMFrequencyModel(spec, name=self._name if name is None else name, reference_prediction_year=self._reference_prediction_year,
                                        min_level_exposure=self._min_level_exposure, ridge=self._ridge, max_iter=self._max_iter, tol=self._tol)

    def _hyperparameters(self) -> Mapping[str, Any]:
        return {
            "name": self._name,
            "spec": json.dumps(self._spec.to_dict(), sort_keys=True, ensure_ascii=True),
            "min_level_exposure": self._min_level_exposure,
            "ridge": self._ridge,
            "max_iter": self._max_iter,
            "tol": self._tol,
        }

    def _with_active_features(self, active_features: tuple[str, ...]) -> Self:
        """Retire de la spécification les variables dégénérées de l'échantillon."""
        clone = super()._with_active_features(active_features)
        spec = self._spec
        for v in spec.variables:
            if v not in active_features and v in spec.variables:
                spec = spec.without(v)
        object.__setattr__(clone, "_spec", spec)
        object.__setattr__(clone, "_features", spec.variables)
        return clone

    def _fit_impl(self, prepared_dataset: PolicyDataset) -> Self:
        y = np.asarray(self._claim_counts(prepared_dataset), dtype=np.float64)
        if float(y.sum()) <= 0.0:
            raise ValueError("no claim in the training sample: cannot fit PoissonGLMFrequencyModel")
        years = self._effective_risk_years(prepared_dataset, fitting=True)
        design = GLMDesign.learn(self._spec, prepared_dataset, years, self._min_level_exposure, self._reference_prediction_year)
        x, names, slices = design.build(prepared_dataset, years)
        offset = np.asarray(self._total_log_offset(prepared_dataset), dtype=np.float64)
        fit = _irls(x, y, offset, ridge=self._ridge, max_iter=self._max_iter, tol=self._tol)
        n, p = x.shape
        mu = fit.mu
        phi = float(np.sum((y - mu) ** 2 / mu) / max(n - p, 1))
        loglik = float(np.sum(y * np.log(mu) - mu - scipy.special.gammaln(y + 1.0)))
        mu0 = np.exp(offset) * float(y.sum() / np.exp(offset).sum())
        aic = -2.0 * loglik + 2.0 * p
        stats = {
            "n_obs": int(n), "n_params": int(p), "deviance": _poisson_deviance(y, mu),
            "null_deviance": _poisson_deviance(y, mu0), "log_likelihood": loglik, "phi_pearson": phi,
            "aic": aic, "aicc": aic + 2.0 * p * (p + 1) / max(n - p - 1, 1), "bic": -2.0 * loglik + p * math.log(n),
            "balance": float(y.sum() / mu.sum()), "iterations": fit.iterations, "converged": fit.converged,
        }
        cov = np.linalg.pinv(fit.information)
        for arr in (fit.beta, cov):
            arr.flags.writeable = False
        return self._fitted_copy(
            prepared_dataset,
            _design=design, _beta=fit.beta, _names=names, _slices=MappingProxyType(slices),
            _covariance=cov, _stats=MappingProxyType(stats), dispersion=phi,
        )

    def _predict_impl(self, dataset: PolicyDataset) -> np.ndarray:
        assert self._design is not None and self._beta is not None
        years = self._effective_risk_years(dataset)
        x, _, _ = self._design.build(dataset, years)
        eta = x @ self._beta + self._total_log_offset(dataset)
        return np.exp(np.clip(eta, -30.0, 30.0))

    def _require_fitted(self) -> None:
        if not self._is_fitted:
            raise UnfittedModelError(f"{type(self).__name__} must be fitted first")

    def diagnostics_summary(self) -> dict[str, Any]:
        """Statistiques d'ajustement : effectifs, paramètres, déviances, dispersion, critères d'information."""
        self._require_fitted()
        assert self._stats is not None
        out = dict(self._stats)
        out["mean_deviance"] = out["deviance"] / out["n_obs"]
        out["df_model"] = out["n_params"] - 1
        out["df_resid"] = out["n_obs"] - out["n_params"]
        return out

    def coefficient_table(self) -> pd.DataFrame:
        """Coefficients, relativités, erreurs-types et p-valeurs de Wald sous Poisson et quasi-Poisson.

        Returns:
            Tableau ``column, term, beta, relativity, ci_low, ci_high, se_poisson, p_poisson,
            se_quasipoisson, p_quasipoisson`` (intervalles quasi-Poisson à 95 %).
        """
        self._require_fitted()
        assert self._beta is not None and self._covariance is not None and self._names is not None and self._slices is not None
        se_p = np.sqrt(np.clip(np.diag(self._covariance), 0.0, None))
        se_q = se_p * math.sqrt(float(self.dispersion))
        df = max(int(self._stats["n_obs"]) - int(self._stats["n_params"]), 1)
        owner = {i: "(constante)" for i in range(1)}
        for term, sl in self._slices.items():
            for i in range(sl.start, sl.stop):
                owner[i] = term
        with np.errstate(divide="ignore", invalid="ignore"):
            p_p = 2.0 * scipy.stats.norm.sf(np.abs(self._beta / se_p))
            p_q = 2.0 * scipy.stats.t.sf(np.abs(self._beta / se_q), df=df)
        return pd.DataFrame(
            {
                "column": self._names, "term": [owner[i] for i in range(len(self._names))], "beta": self._beta,
                "relativity": np.exp(self._beta), "ci_low": np.exp(self._beta - _Z95 * se_q), "ci_high": np.exp(self._beta + _Z95 * se_q),
                "se_poisson": se_p, "p_poisson": p_p, "se_quasipoisson": se_q, "p_quasipoisson": p_q,
            }
        )

    def term_tests(self) -> pd.DataFrame:
        """Test de Wald quasi-Poisson de nullité de chaque bloc de termes.

        Returns:
            Tableau ``term, df, wald_chi2, p_poisson, F_quasipoisson, p_quasipoisson``.
        """
        self._require_fitted()
        assert self._beta is not None and self._covariance is not None and self._slices is not None
        phi = float(self.dispersion)
        df_res = max(int(self._stats["n_obs"]) - int(self._stats["n_params"]), 1)
        rows = []
        for term, sl in self._slices.items():
            b = self._beta[sl]
            v = self._covariance[sl, sl]
            w = float(b @ np.linalg.pinv(v) @ b)
            k = b.size
            rows.append({"term": term, "df": k, "wald_chi2": w, "p_poisson": float(scipy.stats.chi2.sf(w, k)),
                         "F_quasipoisson": w / (k * phi), "p_quasipoisson": float(scipy.stats.f.sf(w / (k * phi), k, df_res))})
        return pd.DataFrame(
            rows,
            columns=["term", "df", "wald_chi2", "p_poisson", "F_quasipoisson", "p_quasipoisson"],
        )

    def level_relativities(self) -> pd.DataFrame:
        """Relativités des modalités (groupes) des termes en facteur, référence comprise.

        Returns:
            Tableau ``variable, form, group, levels, exposure, relativity, ci_low, ci_high`` (quasi-Poisson).
        """
        self._require_fitted()
        assert self._design is not None and self._beta is not None and self._covariance is not None and self._slices is not None
        rows = []
        phi = float(self.dispersion)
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
                    b, se = float(self._beta[i]), math.sqrt(max(float(self._covariance[i, i]) * phi, 0.0))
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
        """Relativité d'une variable continue (effet principal) par rapport à une valeur de référence.

        Args:
            variable: Variable continue de la spécification.
            grid: Valeurs où évaluer l'effet (101 points du domaine d'apprentissage par défaut).
            reference: Valeur de référence (médiane d'apprentissage par défaut).

        Returns:
            Tableau ``x, relativity, ci_low, ci_high`` (intervalles quasi-Poisson à 95 %).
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
        cov = self._covariance[sl, sl] * float(self.dispersion)
        se = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", rows, cov, rows), 0.0, None))
        return pd.DataFrame({"x": xs, "relativity": np.exp(eff), "ci_low": np.exp(eff - _Z95 * se), "ci_high": np.exp(eff + _Z95 * se)})

    def design_matrix(self, dataset: PolicyDataset) -> tuple[np.ndarray, tuple[str, ...], Mapping[str, slice]]:
        """Matrice de design de ``dataset`` selon le codage appris."""
        self._require_fitted()
        assert self._design is not None
        x, names, slices = self._design.build(dataset, self._effective_risk_years(dataset))
        return x, names, slices

    def to_json(self, path: str | Path, **extra: Any) -> None:
        """Écrit la spécification et les réglages du modèle dans un fichier JSON."""
        payload = {"name": self._name, "spec": self._spec.to_dict(), "reference_prediction_year": self._reference_prediction_year,
                   "min_level_exposure": self._min_level_exposure, "ridge": self._ridge, **extra}
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _rep_ok(self) -> bool:
        if not (
            isinstance(getattr(self, "_spec", None), GLMSpec)
            and isinstance(getattr(self, "_name", None), str)
            and isinstance(getattr(self, "_min_level_exposure", None), (int, float)) and self._min_level_exposure >= 0.0
            and isinstance(getattr(self, "_ridge", None), (int, float)) and self._ridge >= 0.0
            and isinstance(getattr(self, "_max_iter", None), int) and self._max_iter >= 1
            and isinstance(getattr(self, "_tol", None), (int, float)) and self._tol > 0.0
        ):
            return False
        learned = (self._design, self._beta, self._covariance, self._stats, self.dispersion)
        if self.__dict__.get("_is_fitted", False):
            if any(v is None for v in learned):
                return False
        elif any(v is not None for v in learned):
            return False
        return super()._rep_ok()


def load_glm(path: str | Path) -> PoissonGLMFrequencyModel:
    """Recrée le modèle (non ajusté) décrit par un fichier écrit par ``to_json``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return PoissonGLMFrequencyModel(
        GLMSpec.from_dict(data["spec"]),
        name=str(data.get("name", "GLM")),
        reference_prediction_year=int(data.get("reference_prediction_year", 2024)),
        min_level_exposure=float(data.get("min_level_exposure", 100.0)),
        ridge=float(data.get("ridge", 1e-4)),
    )


def annual_stability(model: PoissonGLMFrequencyModel, dataset: PolicyDataset) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare le modèle commun à des modèles réestimés exercice par exercice sur le même codage.

    Le modèle commun garde l'effet de l'exercice ; les modèles annuels réestiment tous les autres
    coefficients séparément. La statistique ``(D_commun - somme des D_annuels) / phi`` suit
    approximativement un khi-deux à ``somme des p_annuels - p_commun`` degrés de liberté.

    Args:
        model: Modèle ajusté sur ``dataset``.
        dataset: Échantillon préparé d'ajustement.

    Returns:
        Coefficients par exercice et dictionnaire du test.
    """
    if not model.is_fitted:
        raise UnfittedModelError("annual_stability needs a fitted model")
    x, names, slices = model.design_matrix(dataset)
    y = np.asarray(dataset.column_array("claim_number"), dtype=np.float64)
    offset = np.log(np.asarray(dataset.column_array("admi_risk_exposure"), dtype=np.float64))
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
    stat = (float(stats["deviance"]) - dev_sep) / float(stats["phi_pearson"])
    return pd.DataFrame(rows), {"pooled_deviance": float(stats["deviance"]), "separate_deviance": dev_sep, "df": float(df),
                                "scaled_statistic": stat, "p_value": float(scipy.stats.chi2.sf(stat, max(df, 1)))}


# ---------------------------------------------------------------------------------------------
# Sélection par phases
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectionConfig:
    """Réglages de la sélection.

    Args:
        n_std_errors: Nombre d'erreurs-types de la règle de choix (1 : règle d'un écart-type).
        min_level_exposure: Exposition minimale d'une modalité gardée distincte.
        max_interaction_df: Nombre maximal de colonnes d'une interaction candidate (garde-fou de calcul).
        ridge: Terme de stabilisation de l'IRLS.
        reference_prediction_year: Exercice de référence (prospectif) du facteur exercice.
        include_redundant_ycf: Si False (défaut), écarte ``veh_years_claim_free`` continue de la sélection
            automatique en phase II (car identique à ``veh_age`` partout où elle est renseignée) et ne teste
            que l'indicatrice de modalité manquante ``flg_missing_ycf`` (ainsi que son interaction éventuelle
            avec ``veh_age``).
        allow_year_interactions: Si False (défaut), l'exercice n'entre dans aucune interaction : les pentes
            tarifaires mettent en commun tous les exercices au lieu de reposer, pour 2024, sur un seul.
        transform_interactions: Si True (défaut), une interaction continue est aussi essayée sous ses
            représentations cohérentes à un degré de liberté (logarithme si l'effet principal est ``log``,
            charnière des jeunes conducteurs pour ``driv_m_age``) en plus de la pente standardisée.
        reentry: Si True (défaut), une fois les retraits, formes et fusions vérifiés, les variables écartées
            des trois phases sont réessayées (avec une version pré-fusionnée des facteurs), puis les fusions
            sont revérifiées.
        prefuse_level: Niveau du test de Wald quasi-Poisson sous lequel deux groupes voisins sont fusionnés
            avant le criblage d'un facteur lors de la réentrée.
    """

    n_std_errors: float = 1.0
    min_level_exposure: float = 100.0
    max_interaction_df: int = 20
    ridge: float = 1e-4
    reference_prediction_year: int = 2024
    include_redundant_ycf: bool = False
    allow_year_interactions: bool = False
    transform_interactions: bool = True
    reentry: bool = True
    prefuse_level: float = 0.05

    def model(self, spec: GLMSpec, name: str = "GLM") -> PoissonGLMFrequencyModel:
        """Modèle non ajusté d'une spécification avec ces réglages."""
        return PoissonGLMFrequencyModel(spec, name=name, reference_prediction_year=self.reference_prediction_year,
                                        min_level_exposure=self.min_level_exposure, ridge=self.ridge)


@dataclass(frozen=True)
class _Eval:
    """Évaluation hors pli d'une spécification."""

    spec: GLMSpec
    fold_deviance: np.ndarray
    n_params: int
    betas: tuple[Mapping[str, float], ...]

    @property
    def total(self) -> float:
        return float(self.fold_deviance.sum())


@dataclass(frozen=True)
class SelectionResult:
    """Résultat de la sélection.

    Args:
        spec: Spécification retenue.
        trace: Toutes les évaluations (une ligne par candidat et par décision).
        path: Une ligne par décision retenue, du modèle de base au modèle final.
    """

    spec: GLMSpec
    trace: pd.DataFrame
    path: pd.DataFrame


@dataclass
class _Fold:
    """Données d'un pli et blocs de colonnes déjà construits."""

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


class PhasedGLMSelection:
    """Sélection d'un GLM de fréquence par phases, jugée par la règle d'un écart-type hors pli.

    Args:
        folds: Plis préparés ``(train, validation, indices)`` (``prepare_cv_folds``).
        reference: Échantillon d'apprentissage complet préparé (classement des fusions de modalités).
        config: Réglages.
        log: Fonction d'affichage de la progression.
    """

    def __init__(
        self,
        folds: Sequence[tuple[PolicyDataset, PolicyDataset, Sequence[int]]],
        reference: PolicyDataset,
        *,
        config: SelectionConfig = SelectionConfig(),
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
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
        def arr(ds: PolicyDataset, col: str) -> np.ndarray:
            return np.asarray(ds.column_array(col), dtype=np.float64)

        return _Fold(train, valid, arr(train, "claim_number"), arr(valid, "claim_number"),
                     np.log(arr(train, "admi_risk_exposure")), np.log(arr(valid, "admi_risk_exposure")),
                     np.asarray(train.column_array(_YEAR), dtype=np.int64), np.asarray(valid.column_array(_YEAR), dtype=np.int64),
                     arr(train, "admi_risk_exposure"))

    # --- blocs de colonnes -------------------------------------------------------------------

    def _block(self, fold: _Fold, term: GLMTerm) -> Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...], Mapping[str, Any]]]:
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

    def _matrices(self, fold: _Fold, spec: GLMSpec) -> Optional[tuple[np.ndarray, np.ndarray, tuple[str, ...]]]:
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

    # --- évaluation --------------------------------------------------------------------------

    def evaluate(self, spec: GLMSpec, warm: Optional[_Eval] = None) -> Optional[_Eval]:
        """Déviance de Poisson totale de chaque pli de validation, ``None`` si la spécification est inconstructible."""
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
        """Règle d'un écart-type : le plus simple parmi les modèles à moins d'une erreur-type du meilleur.

        Quand les candidats ajoutent des paramètres (``adds``), un candidat n'est en outre admissible
        que s'il améliore lui-même le modèle courant de plus d'une erreur-type.
        """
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

    # --- étapes ------------------------------------------------------------------------------

    def _forms_to_try(self, variable: str) -> tuple[str, ...]:
        """Formes d'une variable essayées à l'entrée (facteur d'une numérique seulement si peu de valeurs)."""
        out = []
        for form in _allowed_forms(variable):
            if form == "factor" and _kind(variable) == "continuous":
                distinct = np.unique(np.asarray(self.reference.column_array(variable), dtype=np.float64))
                if np.isfinite(distinct).sum() > _MAX_NUMERIC_FACTOR_LEVELS:
                    continue
            out.append(form)
        return tuple(out)

    def _entry_candidates(self, spec: GLMSpec, variables: Sequence[str], prefuse: bool) -> list[tuple[str, GLMSpec]]:
        """Spécifications candidates à l'ajout d'une variable de ``variables`` à ``spec``.

        Une variable dont le terme parent est absent entre en bloc avec lui, parent en facteur (Slide 33) :
        l'âge du conducteur additionnel n'est sinon jamais essayé quand l'indicatrice seule, qui mélange
        conducteurs de 18 et de 30 ans, ne passe pas la règle d'un écart-type. Avec ``prefuse``, chaque
        facteur à trois groupes ou plus est aussi essayé avec ses groupes voisins déjà fusionnés.
        """
        present = set(spec.variables)
        out: list[tuple[str, GLMSpec]] = []
        for v in variables:
            if v in present:
                # Si la géographie est entrée en région, la réentrée propose aussi les provinces pré-fusionnées.
                if prefuse and _kind(v) == "geo" and spec.term(v).form == "region":
                    fused = self._prefused(spec, GLMTerm(v, "province"))
                    if fused is not None:
                        n_groups = len({g for _, g in fused.groups})
                        out.append((f"{v} : region -> province pré-fusionné ({n_groups} groupes fusionnés)", spec.with_term(fused)))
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
                if prefuse and not prefix and _is_factor(term) and v != _YEAR:
                    fused = self._prefused(base, term)
                    if fused is not None:
                        n_groups = len({g for _, g in fused.groups})
                        out.append((f"+ {v}:{form} pré-fusionné ({n_groups} groupes fusionnés)", base.with_term(fused)))
        return out

    def _forward(self, current: _Eval, phase_name: str, variables: Sequence[str], *, prefuse: bool = False) -> _Eval:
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

    def _closest_pair(self, model: PoissonGLMFrequencyModel, term: GLMTerm) -> Optional[tuple[str, str]]:
        """Couple de groupes le plus proche au sens du test de Wald (adjacents si la variable est ordonnée)."""
        found = self._closest_pair_stat(model, term)
        return None if found is None else found[0]

    def _prefused(self, spec: GLMSpec, term: GLMTerm) -> Optional[GLMTerm]:
        """Version de ``term`` dont les groupes indiscernables sont fusionnés avant le criblage (Slides 86-88).

        Le modèle ``spec + term`` est ajusté sur l'échantillon de référence ; tant que le couple de groupes
        le plus proche n'est pas significativement différent au niveau ``prefuse_level`` (Wald
        quasi-Poisson), il est fusionné et le modèle réajusté. Renvoie None si rien n'est fusionné.
        """
        threshold = float(scipy.stats.chi2.ppf(1.0 - self.config.prefuse_level, 1))
        current, merged = term, False
        for _ in range(_MAX_ROUNDS):
            try:
                model = self.config.model(spec.with_term(current)).fit(self.reference)
            except (_FormUnavailable, ValueError, np.linalg.LinAlgError):
                break
            found = self._closest_pair_stat(model, current)
            if found is None or found[1] / max(float(model.dispersion), 1.0) >= threshold:
                break
            current, merged = self._merge(current, model, *found[0]), True
        return current if merged else None

    def _closest_pair_stat(self, model: PoissonGLMFrequencyModel, term: GLMTerm) -> Optional[tuple[tuple[str, str], float]]:
        """Couple de groupes le plus proche et sa statistique de Wald de Poisson (avant correction de dispersion)."""
        assert model._design is not None and model._beta is not None and model._covariance is not None and model._slices is not None
        basis = model._design.bases[term.variable]
        groups = [basis["reference"], *basis["levels"]]
        if len(groups) < 3:
            return None
        sl = model._slices[term.variable]
        idx = {g: (None if g == basis["reference"] else sl.start + basis["levels"].index(g)) for g in groups}
        if _kind(term.variable) == "continuous":
            # Variable numérique codée en facteur : seules des modalités voisines fusionnent.
            def position(group: str) -> float:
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
            var = (0.0 if ia is None else model._covariance[ia, ia]) + (0.0 if ib is None else model._covariance[ib, ib])
            if ia is not None and ib is not None:
                var -= 2.0 * model._covariance[ia, ib]
            stat = (ba - bb) ** 2 / max(float(var), 1e-12)
            if stat < best_stat:
                best, best_stat = (a, b), stat
        return None if best is None else (best, float(best_stat))

    def _merge(self, term: GLMTerm, model: PoissonGLMFrequencyModel, a: str, b: str) -> GLMTerm:
        """Terme où les groupes ``a`` et ``b`` (et leurs modalités) sont fusionnés."""
        assert model._design is not None
        basis = model._design.bases[term.variable]
        labels = {str(lab) for lab in _labels(term, self.reference, np.asarray(self.reference.column_array(_YEAR), dtype=np.int64))}
        gmap = {lab: basis["groups"].get(lab, lab) for lab in labels}
        new = "+".join(sorted({*a.split("+"), *b.split("+")}, key=lambda s: (len(s), s)))
        for lab, grp in gmap.items():
            if grp in (a, b):
                gmap[lab] = new
        return GLMTerm(term.variable, term.form, tuple((lab, grp) for lab, grp in gmap.items() if grp != lab))

    def _fuse(self, current: _Eval) -> _Eval:
        for _ in range(_MAX_ROUNDS):
            model = self.config.model(current.spec).fit(self.reference)
            cands = []
            for t in current.spec.terms:
                if not _is_factor(t) or t.variable == _YEAR:
                    continue
                pair = self._closest_pair(model, t)
                if pair is None:
                    continue
                ev = self.evaluate(current.spec.with_term(self._merge(t, model, *pair)), warm=None)
                if ev is not None:
                    cands.append((f"{t.variable} : {pair[0]} = {pair[1]}", ev))
            if not cands:
                return current
            chosen = self._choose("fusion", "vérification", current, cands)
            if chosen is None:
                return current
            current = chosen
        return current

    def _reforms(self, current: _Eval) -> _Eval:
        """Réexamine la forme de chaque variable continue une fois toutes les variables entrées."""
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
        """Nombre de colonnes d'un terme dans une interaction (pente : 1 ; facteur : modalités non de référence)."""
        blk = self._block(self._folds[0], spec.term(variable))
        if blk is None:
            return None
        return len(blk[3]["levels"]) if blk[3]["kind"] == "factor" else 1

    def _interaction_reps(self, spec: GLMSpec, a: str, b: str) -> list[tuple[str, str]]:
        """Représentations essayées pour l'interaction ``a x b`` (pente, plus les formes cohérentes)."""

        def options(variable: str) -> list[str]:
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
        """Réessaie les variables écartées une fois le modèle complet, puis revérifie les fusions.

        Un facteur criblé en phase I (``veh_fuel``, ``veh_make``) l'a été avant que l'ancienneté du contrat
        et la géographie ne le déconfondent, et avant que la fusion de ses modalités ne réduise son
        nombre de degrés de liberté (Slides 86-88) : il est réessayé tel quel et pré-fusionné.
        """
        before = current
        current = self._forward(current, "réentrée", variables, prefuse=True)
        if current is not before:
            self._log("réentrée : fusions de modalités")
            current = self._fuse(current)
        return current

    def run(self) -> SelectionResult:
        """Exécute la sélection complète et renvoie la spécification retenue."""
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
