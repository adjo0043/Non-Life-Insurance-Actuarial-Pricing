"""Spécification et construction de la matrice de design des GLM de fréquence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Optional

import numpy as np
import pandas as pd

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.domain.exceptions import ModelingPhase
from actuarial_pricing.modeling.base import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PHASE_FEATURES

__all__ = [
    "CONTINUOUS_FORMS",
    "GLMDesign",
    "GLMSpec",
    "GLMTerm",
    "INTERACTION_REPS",
    "active_mask",
    "numeric_values",
    "phase_variables",
]

# Registre des variables et constantes de codage
_YEAR: Final[str] = "admi_risk_year"
_GEO: Final[str] = "geo_postcode_2digits"
_MISSING: Final[str] = "manquant"
_FLAG_OF: Final[Mapping[str, str]] = MappingProxyType({
    "flg_driv_m_age": "driv_m_age",
    "flg_driv_y_age": "driv_y_age",
    "flg_veh_age": "veh_age",
    "flg_missing_ycf": "veh_years_claim_free",
})
_PARENT: Final[Mapping[str, str]] = MappingProxyType({
    "driv_y_age": "driv_y_add_flg",
    "veh_years_claim_free": "flg_missing_ycf",
    "flg_driv_m_age": "driv_m_age",
    "flg_veh_age": "veh_age",
    "flg_driv_y_age": "driv_y_age",
})
CONTINUOUS_FORMS: Final[tuple[str, ...]] = ("lin", "log", "quad", "ns3", "ns4", "ns5")
_KNOT_PROBS: Final[Mapping[str, tuple[float, ...]]] = MappingProxyType({
    "ns3": (0.10, 0.50, 0.90),
    "ns4": (0.05, 0.35, 0.65, 0.95),
    "ns5": (0.05, 0.275, 0.50, 0.725, 0.95),
})
_GEO_FORMS: Final[tuple[str, ...]] = ("region", "province", "postcode")
_MAX_NUMERIC_FACTOR_LEVELS: Final[int] = 10
_PROVINCES: Final[tuple[tuple[int, int, str], ...]] = (
    (10, 12, "Bruxelles"), (13, 14, "Brabant wallon"), (15, 19, "Brabant flamand"),
    (20, 29, "Anvers"), (30, 34, "Brabant flamand"), (35, 39, "Limbourg"),
    (40, 49, "Liège"), (50, 59, "Namur"), (60, 65, "Hainaut"),
    (66, 69, "Luxembourg"), (70, 79, "Hainaut"), (80, 89, "Flandre occidentale"),
    (90, 99, "Flandre orientale"),
)
_WALLONIA: Final[frozenset[str]] = frozenset({"Brabant wallon", "Liège", "Namur", "Hainaut", "Luxembourg"})
INTERACTION_REPS: Final[tuple[str, ...]] = ("slope", "log", "hinge")
_HINGES: Final[Mapping[str, float]] = MappingProxyType({"driv_m_age": 30.0})


def phase_variables() -> dict[ModelingPhase, tuple[str, ...]]:
    """Renvoie les variables candidates de chaque phase, indicatrices comprises."""
    return {
        p: tuple(PHASE_FEATURES[p]) + tuple(f for f, t in _FLAG_OF.items() if t in PHASE_FEATURES[p])
        for p in sorted(ModelingPhase, key=lambda p: p.value)
    }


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
    return CONTINUOUS_FORMS + ("factor",) if kind == "continuous" else ("factor",)


def _is_factor(term: GLMTerm) -> bool:
    """Indique si le terme est codé par des indicatrices de modalités."""
    return term.form == "factor" or term.form in _GEO_FORMS


@dataclass(frozen=True)
class GLMTerm:
    """Effet principal d'une variable dans un GLM de fréquence."""

    variable: str
    form: str
    groups: tuple[tuple[str, str], ...] = ()
    fuse_level: Optional[float] = None
    fuse_steps: Optional[int] = None

    def __post_init__(self) -> None:
        if self.form not in _allowed_forms(self.variable):
            raise ValueError(f"form {self.form!r} is not allowed for {self.variable!r}")
        if (self.groups or self.fuse_level is not None or self.fuse_steps is not None) and not _is_factor(self):
            raise ValueError(f"groups/fusion are only allowed on factor terms, got {self!r}")
        if self.fuse_level is not None and self.fuse_steps is not None:
            raise ValueError("fuse_level and fuse_steps are mutually exclusive")
        if self.fuse_level is not None:
            if not 0.0 < float(self.fuse_level) < 1.0:
                raise ValueError(f"fuse_level must lie in (0, 1), got {self.fuse_level!r}")
            object.__setattr__(self, "fuse_level", float(self.fuse_level))
        if self.fuse_steps is not None and (
            isinstance(self.fuse_steps, bool) or not isinstance(self.fuse_steps, int) or self.fuse_steps < 1
        ):
            raise ValueError(f"fuse_steps must be an int >= 1, got {self.fuse_steps!r}")
        object.__setattr__(self, "groups", tuple(sorted((str(a), str(b)) for a, b in self.groups)))

    @property
    def label(self) -> str:
        """Libellé court au format `variable:forme`."""
        return f"{self.variable}:{self.form}"

    def group_map(self) -> dict[str, str]:
        """Construit la correspondance entre modalités brutes et groupes fusionnés."""
        return dict(self.groups)


def _rep_allowed(term: GLMTerm, rep: str) -> bool:
    """Indique si `rep` est une représentation admise de `term` dans une interaction."""
    if rep == "slope":
        return True
    return term.form in CONTINUOUS_FORMS and (rep == "log" or (rep == "hinge" and term.variable in _HINGES))


@dataclass(frozen=True)
class GLMSpec:
    """Spécification d'un GLM de fréquence avec effets principaux et interactions d'ordre deux."""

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
        """Renvoie les représentations `(rep_a, rep_b)` de l'interaction entre `a` et `b`."""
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
        """Renvoie le terme associé à une variable."""
        return next(t for t in self.terms if t.variable == variable)

    def _kept_reps(self, terms: Sequence[GLMTerm], pairs: Sequence[tuple[str, str]]) -> tuple[tuple[str, str, str, str], ...]:
        """Filtre les représentations d'interaction encore valides pour les nouveaux termes."""
        by_var = {t.variable: t for t in terms}
        return tuple(
            (a, b, ra, rb)
            for a, b, ra, rb in self.interaction_reps
            if (a, b) in pairs and _rep_allowed(by_var[a], ra) and _rep_allowed(by_var[b], rb)
        )

    def with_term(self, term: GLMTerm) -> GLMSpec:
        """Ajoute ou remplace le terme d'une variable dans la spécification."""
        terms = tuple(t for t in self.terms if t.variable != term.variable) + (term,)
        return GLMSpec(terms, self.interactions, self._kept_reps(terms, self.interactions))

    def without(self, variable: str) -> GLMSpec:
        """Retire une variable, ses termes dépendants et leurs interactions."""
        removed = {variable}
        while True:
            extra = {v for v, p in _PARENT.items() if p in removed and v not in removed and v in self.variables}
            if not extra:
                break
            removed |= extra
        terms = tuple(t for t in self.terms if t.variable not in removed)
        inter = tuple(p for p in self.interactions if not set(p) & removed)
        return GLMSpec(terms, inter, self._kept_reps(terms, inter))

    def with_interaction(self, a: str, b: str, reps: tuple[str, str] = ("slope", "slope")) -> GLMSpec:
        """Ajoute une interaction d'ordre deux entre deux variables présentes."""
        return GLMSpec(self.terms, self.interactions + ((a, b),), self.interaction_reps + ((a, b, *reps),))

    def to_dict(self) -> dict[str, Any]:
        """Sérialise la spécification en dictionnaire JSON-compatible."""
        terms = [
            {
                "variable": t.variable,
                "form": t.form,
                "groups": [list(g) for g in t.groups],
                **({"fuse_level": t.fuse_level} if t.fuse_level is not None else {}),
                **({"fuse_steps": t.fuse_steps} if t.fuse_steps is not None else {}),
            }
            for t in self.terms
        ]
        out: dict[str, Any] = {"terms": terms, "interactions": [list(p) for p in self.interactions]}
        if self.interaction_reps:
            out["interaction_reps"] = [list(r) for r in self.interaction_reps]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GLMSpec:
        """Reconstruit une spécification à partir d'un dictionnaire issu de `to_dict`."""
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
        """Formate la spécification sur une seule ligne lisible."""
        parts = []
        for t in self.terms:
            n_grp = len({g for _, g in t.groups})
            if t.fuse_level is not None or t.fuse_steps is not None:
                groups = f" (fusion apprise par pli, {n_grp} groupes fusionnés sur train)"
            elif t.groups:
                groups = f" ({n_grp} groupes fusionnés)"
            else:
                groups = ""
            parts.append(f"{t.label}{groups}")
        for a, b in self.interactions:
            ra, rb = self.reps(a, b)
            parts.append(f"{a if ra == 'slope' else f'{ra}({a})'} x {b if rb == 'slope' else f'{rb}({b})'}")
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
    return np.where(
        prov == "Bruxelles",
        "Bruxelles",
        np.where(np.isin(prov, list(_WALLONIA)), "Wallonie", np.where(prov == "inconnue", "inconnue", "Flandre")),
    ).astype(object)


def active_mask(variable: str, ds: PolicyDataset) -> np.ndarray:
    """Renvoie le masque booléen des polices où la variable est définie."""
    if variable == "driv_y_age":
        return np.asarray(ds.column_array("driv_y_add_flg"), dtype=np.float64) == 1.0
    if variable == "veh_years_claim_free":
        return np.asarray(ds.column_array("flg_missing_ycf"), dtype=np.float64) == 0.0
    return np.ones(ds.size(), dtype=bool)


def _factor_codes(term: GLMTerm, ds: PolicyDataset, years: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Renvoie `(modalites_uniques, indices)` sans allouer un tableau de chaînes de longueur `n`."""
    n = ds.size()
    if n == 0:
        return [], np.empty(0, dtype=np.int64)
    kind = _kind(term.variable)
    if kind == "year":
        uniq, inv = np.unique(np.asarray(years, dtype=np.int64), return_inverse=True)
        return [str(int(v)) for v in uniq.tolist()], inv.reshape(-1)
    if kind == "geo":
        pc = np.asarray(ds.column_array(term.variable), dtype=np.int64)
        uniq, inv = np.unique(pc, return_inverse=True)
        if term.form == "region":
            u_labels = [str(v) for v in _region(uniq).tolist()]
        elif term.form == "province":
            u_labels = [str(v) for v in _province(uniq).tolist()]
        else:
            u_labels = [str(int(v)) for v in uniq.tolist()]
        return u_labels, inv.reshape(-1)
    raw = ds.column_array(term.variable)
    if raw.dtype.kind in "US":
        inv, uniq = pd.factorize(raw, sort=False)
        return [str(v) for v in uniq.tolist()], np.asarray(inv, dtype=np.int64)
    if raw.dtype == object:
        uniq, inv = np.unique(np.asarray(raw, dtype=str), return_inverse=True)
        return [str(v) for v in uniq.tolist()], inv.reshape(-1)
    x = np.asarray(raw, dtype=np.float64)
    uniq, inv = np.unique(x, return_inverse=True)
    u_labels = [_MISSING if not math.isfinite(float(v)) else str(int(np.round(float(v)))) for v in uniq.tolist()]
    return u_labels, inv.reshape(-1)


def numeric_values(variable: str, ds: PolicyDataset) -> np.ndarray:
    """Extrait les valeurs numériques en flottant d'une variable continue."""
    return np.asarray(ds.column_array(variable), dtype=np.float64)


def _rcs(z: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Construit la base d'une spline cubique naturelle incluant la pente linéaire."""
    t_last, t_prev, t_first = knots[-1], knots[-2], knots[0]
    scale = (t_last - t_first) ** 2
    d = t_last - t_prev
    c_prev = np.clip(z - t_prev, 0.0, None) ** 3 / d
    c_last = np.clip(z - t_last, 0.0, None) ** 3 / d
    cols = [z] + [
        (np.clip(z - tj, 0.0, None) ** 3 - c_prev * (t_last - tj) + c_last * (t_prev - tj)) / scale
        for tj in knots[:-2]
    ]
    return np.column_stack(cols)


def _learn_term(
    term: GLMTerm,
    ds: PolicyDataset,
    years: np.ndarray,
    exposure: np.ndarray,
    min_level_exposure: float,
    reference_year: int,
    *,
    factor_cache: Optional[dict[str, tuple[list[str], np.ndarray]]] = None,
) -> dict[str, Any]:
    """Apprend les paramètres de codage d'un terme sur l'échantillon d'ajustement."""
    if _is_factor(term):
        gmap = term.group_map()
        u_labels, inv = _factor_codes(term, ds, years)
        if factor_cache is not None:
            factor_cache[term.variable] = (u_labels, inv)
        u_groups = [gmap.get(lab, lab) for lab in u_labels]
        names_sorted = sorted(set(u_groups))
        grp_pos = {g: i for i, g in enumerate(names_sorted)}
        u_to_grp = np.array([grp_pos[g] for g in u_groups], dtype=np.int64)
        grp_inv = u_to_grp[inv]
        expo = np.bincount(grp_inv, weights=exposure, minlength=len(names_sorted))
        if _kind(term.variable) == "year":
            reference = str(reference_year) if str(reference_year) in names_sorted else max(names_sorted, key=int)
            kept = [n for n in names_sorted if n != reference]
            if not kept and len(names_sorted) == 1:
                return {"kind": "factor", "groups": gmap, "reference": reference, "levels": (),
                        "exposure": {n: float(e) for n, e in zip(names_sorted, expo)}}
        else:
            reference = names_sorted[int(np.argmax(expo))]
            kept = [n for n, e in zip(names_sorted, expo) if n != reference and e >= min_level_exposure]
        if not kept:
            raise _FormUnavailable(f"{term.label}: a single level after pooling")
        return {"kind": "factor", "groups": gmap, "reference": reference, "levels": tuple(kept),
                "exposure": {n: float(e) for n, e in zip(names_sorted, expo)}}
    x = numeric_values(term.variable, ds)
    xa = x[active_mask(term.variable, ds) & np.isfinite(x)]
    if xa.size == 0 or float(np.max(xa)) <= float(np.min(xa)):
        raise _FormUnavailable(f"{term.label}: constant variable")
    center, scale = float(np.median(xa)), float(np.std(xa)) or 1.0
    shift = 0.0 if float(np.min(xa)) > 0.0 else 1.0 - float(np.min(xa))
    log_center, log_scale = float(np.log(center + shift)), float(np.std(np.log(xa + shift))) or 1.0
    knots = None
    rcs_transform = None
    if term.form in _KNOT_PROBS:
        za = (xa - center) / scale
        knots = np.quantile(za, _KNOT_PROBS[term.form])
        if np.unique(np.round(knots, 10)).size < knots.size:
            raise _FormUnavailable(f"{term.label}: tied knots")
        raw_rcs = _rcs(za, knots)
        raw_origin = _rcs(np.array([0.0]), knots)[0]
        centered_rcs = raw_rcs - raw_origin
        _, r_mat = np.linalg.qr(centered_rcs, mode="reduced")
        if r_mat.shape[0] == r_mat.shape[1] and float(np.min(np.abs(np.diag(r_mat)))) > 1e-10:
            inv_r = np.linalg.inv(r_mat) * math.sqrt(float(za.size))
            signs = np.where(np.diag(inv_r) < 0.0, -1.0, 1.0)
            rcs_transform = inv_r * signs[None, :]
            rcs_transform.flags.writeable = False
    basis: dict[str, Any] = {
        "kind": "continuous", "form": term.form, "center": center, "scale": scale, "shift": shift,
        "log_center": log_center, "log_scale": log_scale, "knots": knots, "rcs_transform": rcs_transform,
        "x_min": float(np.min(xa)), "x_max": float(np.max(xa)),
    }
    basis["origin"] = _continuous_columns(basis, np.array([center]))[0]
    return basis


def _continuous_columns(basis: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """Calcule les colonnes non centrées d'un terme continu."""
    form = basis["form"]
    z = (x - basis["center"]) / basis["scale"]
    if form == "lin":
        return z[:, None]
    if form == "log":
        return ((np.log(np.clip(x + basis["shift"], 1e-12, None)) - basis["log_center"]) / basis["log_scale"])[:, None]
    if form == "quad":
        return np.column_stack([z, z * z])
    raw = _rcs(z, basis["knots"])
    tmat = basis.get("rcs_transform")
    return raw if tmat is None else raw @ tmat


def _term_block(
    term: GLMTerm,
    basis: Mapping[str, Any],
    ds: PolicyDataset,
    years: np.ndarray,
    *,
    factor_cache: Optional[Mapping[str, tuple[list[str], np.ndarray]]] = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Construit les colonnes et les noms d'un effet principal selon son codage appris."""
    if basis["kind"] == "factor":
        gmap = basis["groups"]
        pos = {lev: i + 1 for i, lev in enumerate(basis["levels"])}
        cached = None if factor_cache is None else factor_cache.get(term.variable)
        u_labels, inv = _factor_codes(term, ds, years) if cached is None else cached
        u_codes = np.array([pos.get(gmap.get(lab, lab), 0) for lab in u_labels], dtype=np.int64)
        codes = u_codes[inv] if u_codes.size else np.empty(0, dtype=np.int64)
        mat = np.zeros((codes.size, len(basis["levels"])))
        hit = codes > 0
        mat[np.flatnonzero(hit), codes[hit] - 1] = 1.0
        return mat, tuple(f"{term.variable}[{lev}]" for lev in basis["levels"])
    x = numeric_values(term.variable, ds)
    active = active_mask(term.variable, ds) & np.isfinite(x)
    mat = (_continuous_columns(basis, np.where(active, x, basis["center"])) - basis["origin"]) * active[:, None]
    suffix = ("",) if mat.shape[1] == 1 else tuple(f".{j + 1}" for j in range(mat.shape[1]))
    return mat, tuple(f"{term.variable}:{basis['form']}{s}" for s in suffix)


def _interaction_rep(term: GLMTerm, basis: Mapping[str, Any], ds: PolicyDataset, rep: str = "slope") -> tuple[np.ndarray, tuple[str, ...]]:
    """Construit la représentation d'un terme continu pour une interaction d'ordre deux."""
    x = numeric_values(term.variable, ds)
    active = active_mask(term.variable, ds) & np.isfinite(x)
    xv = np.where(active, x, basis["center"])
    if rep == "log":
        col = (np.log(np.clip(xv + basis["shift"], 1e-12, None)) - basis["log_center"]) / basis["log_scale"]
        label = f"{term.variable}:log"
    elif rep == "hinge":
        h = _HINGES[term.variable]
        col = np.clip(h - xv, 0.0, None) / basis["scale"]
        label = f"{term.variable}:charnière{h:g}"
    else:
        col = (xv - basis["center"]) / basis["scale"]
        label = f"{term.variable}:pente"
    return np.where(active, col, 0.0)[:, None], (label,)


def _interaction_block(a: tuple[np.ndarray, tuple[str, ...]], b: tuple[np.ndarray, tuple[str, ...]]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Calcule les produits deux à deux des colonnes de deux termes."""
    (ma, na), (mb, nb) = a, b
    if ma.shape[1] == 0 or mb.shape[1] == 0:
        return np.zeros((ma.shape[0], 0), dtype=np.float64), ()
    return np.column_stack([ma[:, i] * mb[:, j] for i in range(ma.shape[1]) for j in range(mb.shape[1])]), tuple(f"{x} x {y}" for x in na for y in nb)


@dataclass(frozen=True)
class GLMDesign:
    """Codage appris d'une spécification GLM pour construire la matrice de design."""

    spec: GLMSpec
    bases: Mapping[str, Mapping[str, Any]]

    @classmethod
    def learn(cls, spec: GLMSpec, ds: PolicyDataset, years: np.ndarray, min_level_exposure: float, reference_year: int) -> GLMDesign:
        """Apprend les bases de codage de tous les termes d'une spécification."""
        exposure = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
        bases = {t.variable: MappingProxyType(_learn_term(t, ds, years, exposure, min_level_exposure, reference_year)) for t in spec.terms}
        return cls(spec, MappingProxyType(bases))

    @classmethod
    def learn_and_build(
        cls,
        spec: GLMSpec,
        ds: PolicyDataset,
        years: np.ndarray,
        min_level_exposure: float,
        reference_year: int,
    ) -> tuple[GLMDesign, np.ndarray, tuple[str, ...], dict[str, slice]]:
        """Apprend les bases et construit la matrice de design en réutilisant les codes facteurs."""
        exposure = np.asarray(ds.column_array("admi_risk_exposure"), dtype=np.float64)
        fcache: dict[str, tuple[list[str], np.ndarray]] = {}
        bases = {
            t.variable: MappingProxyType(_learn_term(t, ds, years, exposure, min_level_exposure, reference_year, factor_cache=fcache))
            for t in spec.terms
        }
        design = cls(spec, MappingProxyType(bases))
        x, names, slices = design._build_with_cache(ds, years, fcache)
        return design, x, names, slices

    def _build_with_cache(
        self,
        ds: PolicyDataset,
        years: np.ndarray,
        factor_cache: Optional[Mapping[str, tuple[list[str], np.ndarray]]] = None,
    ) -> tuple[np.ndarray, tuple[str, ...], dict[str, slice]]:
        """Construit la matrice de design avec la constante en première colonne."""
        blocks, names, slices = [np.ones((ds.size(), 1))], ["(constante)"], {}
        main_blocks: dict[str, tuple[np.ndarray, tuple[str, ...]]] = {}
        for t in self.spec.terms:
            mat, nm = _term_block(t, self.bases[t.variable], ds, years, factor_cache=factor_cache)
            main_blocks[t.variable] = (mat, nm)
            slices[t.variable] = slice(len(names), len(names) + len(nm))
            blocks.append(mat)
            names.extend(nm)
        for a, b in self.spec.interactions:
            ra, rb = self.spec.reps(a, b)
            rep_a = main_blocks[a] if self.bases[a]["kind"] == "factor" else _interaction_rep(self.spec.term(a), self.bases[a], ds, ra)
            rep_b = main_blocks[b] if self.bases[b]["kind"] == "factor" else _interaction_rep(self.spec.term(b), self.bases[b], ds, rb)
            mat, nm = _interaction_block(rep_a, rep_b)
            slices[f"{a} x {b}"] = slice(len(names), len(names) + len(nm))
            blocks.append(mat)
            names.extend(nm)
        return np.column_stack(blocks), tuple(names), slices

    def build(self, ds: PolicyDataset, years: np.ndarray) -> tuple[np.ndarray, tuple[str, ...], dict[str, slice]]:
        """Construit la matrice de design avec la constante en première colonne."""
        return self._build_with_cache(ds, years)

    def continuous_rows(self, variable: str, x: np.ndarray) -> np.ndarray:
        """Évalue les colonnes centrées d'un effet principal continu sur une grille de valeurs."""
        basis = self.bases[variable]
        if basis["kind"] != "continuous":
            raise KeyError(f"{variable!r} is not a continuous term")
        return _continuous_columns(basis, np.asarray(x, dtype=np.float64)) - basis["origin"]