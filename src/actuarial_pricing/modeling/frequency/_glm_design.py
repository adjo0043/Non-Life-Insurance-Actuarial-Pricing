"""Construction de la matrice de design et schéma d'encodage du GLM de fréquence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final, Optional

import numpy as np

from actuarial_pricing.domain.dataset import PolicyDataset
from actuarial_pricing.modeling.base import NUMERIC_FEATURES
from actuarial_pricing.preprocessing.transformers import (
    extract_flg_driv_m_age,
    extract_flg_driv_y_age,
    extract_flg_missing_ycf,
    extract_flg_veh_age,
)

# Variables traitées comme catégorielles dans la matrice de design du GLM.
_GLM_CATEGORICAL_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "veh_type",
        "veh_seats",
        "driv_y_add_flg",
        "veh_use",
        "veh_fuel",
        "veh_make",
        "geo_postcode_2digits",
        "admi_risk_year",
    }
)

# Paires d'interactions candidates par défaut lorsque include_interactions=True.
# Le couple (veh_years_claim_free, flg_missing_ycf) en est exclu : veh_years_claim_free valant
# la constante imputée (7 ans) lorsque flg_missing_ycf == 1, le produit vaut 7 * flg_missing_ycf
# et est strictement colinéaire à l'effet principal flg_missing_ycf (ajouté automatiquement).
_DEFAULT_INTERACTION_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("driv_m_age", "flg_driv_m_age"),
    ("driv_m_age", "veh_power"),
    ("driv_m_age", "veh_age"),
    ("veh_type", "veh_use"),
    ("driv_m_age", "admi_risk_year"),
)

_RARE_LEVEL_TOKEN: Final[str] = "_RARE_OR_OTHER_"
_MIN_TOTAL_EXPOSURE_FOR_RARE_GROUPING: Final[float] = 500.0
_DEFAULT_MEDIAN_YCF: Final[float] = 7.0
_DEFAULT_MEDIAN_YOUNG_AGE: Final[float] = 29.0
_REF_MAIN_DRIVER_AGE: Final[float] = 49.0
_REF_VEH_POWER: Final[float] = 80.0
_REF_VEH_AGE: Final[float] = 6.0


def _is_int(x: object, minimum: int = 1) -> bool:
    """Renvoie True si x est un entier supérieur ou égal à minimum (hors booléen)."""
    return isinstance(x, int) and not isinstance(x, bool) and x >= minimum


def _is_real(
    x: object,
    low: float = -math.inf,
    high: float = math.inf,
    *,
    low_open: bool = False,
) -> bool:
    """Renvoie True si x est un nombre réel fini compris dans les bornes indiquées."""
    if not (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)):
        return False
    return (low < x if low_open else low <= x) and x <= high


def _is_valid_interaction_terms(terms: object) -> bool:
    """Vérifie que interaction_terms est None ou un tuple de paires de chaînes non vides."""
    if terms is None:
        return True
    if not isinstance(terms, tuple):
        return False
    for pair in terms:
        if not (isinstance(pair, tuple) and len(pair) == 2):
            return False
        a, b = pair
        if not (isinstance(a, str) and a.strip() and isinstance(b, str) and b.strip()):
            return False
    return True


def _is_valid_kept_category_levels(kept: object) -> bool:
    """Vérifie que kept_category_levels est None ou un mapping {colonne catégorielle: tuple de modalités}."""
    if kept is None:
        return True
    if not isinstance(kept, Mapping):
        return False
    for col, levels in kept.items():
        if not (isinstance(col, str) and col in _GLM_CATEGORICAL_COLUMNS):
            return False
        if not (isinstance(levels, tuple) and all(isinstance(lvl, str) and lvl.strip() for lvl in levels)):
            return False
        if len(set(levels)) != len(levels):
            return False
    return True


def _normalize_kept_category_levels(
    kept: Optional[Mapping[str, Sequence[str]]],
) -> Optional[Mapping[str, tuple[str, ...]]]:
    """Fige kept_category_levels en mapping en lecture seule de tuples de chaînes (si possible)."""
    if kept is None or not isinstance(kept, Mapping):
        return kept  # type: ignore[return-value]
    normalized: dict[Any, Any] = {}
    for col, levels in kept.items():
        if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence):
            normalized[col] = levels
        else:
            normalized[col] = tuple(str(lvl) for lvl in levels)
    return MappingProxyType(normalized)


def _is_valid_category_groups(groups: object) -> bool:
    """Vérifie que category_groups est None ou un mapping {colonne catégorielle: {modalité: groupe}}."""
    if groups is None:
        return True
    if not isinstance(groups, Mapping):
        return False
    for col, mapping in groups.items():
        if not (isinstance(col, str) and col in _GLM_CATEGORICAL_COLUMNS):
            return False
        if not isinstance(mapping, Mapping) or len(mapping) == 0:
            return False
        for k, v in mapping.items():
            if not (isinstance(k, str) and k.strip() and isinstance(v, str) and v.strip()):
                return False
    return True


def _normalize_category_groups(
    groups: Optional[Mapping[str, Mapping[str, str]]],
) -> Optional[Mapping[str, Mapping[str, str]]]:
    """Fige category_groups en mapping imbriqué en lecture seule."""
    if groups is None or not isinstance(groups, Mapping):
        return groups  # type: ignore[return-value]
    normalized: dict[Any, Any] = {}
    for col, mapping in groups.items():
        if not isinstance(mapping, Mapping):
            normalized[col] = mapping
        else:
            normalized[col] = MappingProxyType({str(k): str(v) for k, v in mapping.items()})
    return MappingProxyType(normalized)


def _format_interval_label(lo: float, hi: float) -> str:
    """Construit un libellé lisible pour un intervalle [lo, hi)."""
    def _fmt(v: float) -> str:
        return str(int(v)) if v == int(v) else f"{v:g}"

    if math.isinf(lo) and lo < 0.0 and math.isinf(hi) and hi > 0.0:
        return "all"
    if math.isinf(lo) and lo < 0.0:
        return f"<{_fmt(hi)}"
    if math.isinf(hi) and hi > 0.0:
        return f"{_fmt(lo)}+"
    return f"{_fmt(lo)}-{_fmt(hi)}"


def _is_valid_numeric_bins(bins: object) -> bool:
    """Vérifie que numeric_bins est None ou un mapping valide de tranches numériques."""
    if bins is None:
        return True
    if not isinstance(bins, Mapping):
        return False
    for col, spec in bins.items():
        if not (isinstance(col, str) and col in NUMERIC_FEATURES):
            return False
        if not isinstance(spec, tuple) or len(spec) < 2:
            return False
        labels: list[str] = []
        for idx, item in enumerate(spec):
            if not (isinstance(item, tuple) and len(item) == 3):
                return False
            lo, hi, lbl = item
            if not (
                isinstance(lo, (int, float))
                and not isinstance(lo, bool)
                and not math.isnan(lo)
                and isinstance(hi, (int, float))
                and not isinstance(hi, bool)
                and not math.isnan(hi)
                and float(lo) < float(hi)
                and isinstance(lbl, str)
                and lbl.strip()
            ):
                return False
            if idx > 0 and float(lo) < float(spec[idx - 1][1]):
                return False
            labels.append(lbl)
        if len(set(labels)) != len(labels):
            return False
    return True


def _normalize_numeric_bins(
    bins: Optional[Mapping[str, Any]],
) -> Optional[Mapping[str, tuple[tuple[float, float, str], ...]]]:
    """Normalise numeric_bins en mapping en lecture seule de tuples ``(lo, hi, label)``."""
    if bins is None or not isinstance(bins, Mapping):
        return bins  # type: ignore[return-value]
    normalized: dict[Any, Any] = {}
    for col, raw_spec in bins.items():
        if isinstance(raw_spec, (str, bytes)) or not isinstance(raw_spec, Sequence) or len(raw_spec) == 0:
            normalized[col] = raw_spec
            continue
        first = raw_spec[0]
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            try:
                edges = [float(x) for x in raw_spec]
            except (TypeError, ValueError):
                normalized[col] = raw_spec
                continue
            if any(math.isnan(x) for x in edges) or any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
                normalized[col] = raw_spec
                continue
            full_edges = list(edges)
            if not math.isinf(full_edges[0]):
                full_edges.insert(0, -math.inf)
            if not math.isinf(full_edges[-1]):
                full_edges.append(math.inf)
            if len(full_edges) < 3:
                normalized[col] = raw_spec
                continue
            normalized[col] = tuple(
                (float(lo), float(hi), _format_interval_label(float(lo), float(hi)))
                for lo, hi in zip(full_edges[:-1], full_edges[1:])
            )
        else:
            parsed_intervals: list[Any] = []
            valid = True
            for item in raw_spec:
                if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) not in (2, 3):
                    valid = False
                    break
                try:
                    lo_f = float(item[0])
                    hi_f = float(item[1])
                except (TypeError, ValueError):
                    valid = False
                    break
                lbl = _format_interval_label(lo_f, hi_f) if len(item) == 2 else item[2]
                parsed_intervals.append((lo_f, hi_f, lbl))
            normalized[col] = tuple(parsed_intervals) if valid else raw_spec
    return MappingProxyType(normalized)


def _bin_numeric_codes(
    values: np.ndarray,
    intervals: Sequence[tuple[float, float, str]],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Associe chaque valeur numérique finie à l'indice de son intervalle ``(lo, hi, label)``."""
    vals = np.asarray(values, dtype=np.float64)
    n_int = len(intervals)
    codes = np.full(vals.size, -1, dtype=np.int64)
    for idx in range(n_int - 1, -1, -1):
        lo, hi, _ = intervals[idx]
        if idx == n_int - 1:
            mask = (vals >= lo) & (vals <= hi)
        else:
            mask = (vals >= lo) & (vals < hi)
        codes[mask] = idx
    unmatched = codes < 0
    if bool(np.any(unmatched)):
        first_lo = intervals[0][0]
        codes[unmatched] = np.where(vals[unmatched] < first_lo, 0, n_int - 1)
    return tuple(lbl for _, _, lbl in intervals), codes


def _bin_numeric_values(
    values: np.ndarray,
    intervals: Sequence[tuple[float, float, str]],
) -> np.ndarray:
    """Discrétise un vecteur numérique fini selon les intervalles ``(lo, hi, label)``."""
    labels, codes = _bin_numeric_codes(values, intervals)
    return np.asarray(labels, dtype=object)[codes]


def _is_non_degenerate_binary(vec: np.ndarray) -> bool:
    """Renvoie True si le vecteur binaire contient à la fois des 0 et des 1."""
    return bool(vec.size > 0 and np.any(vec == 1.0) and np.any(vec == 0.0))


def _level_totals(str_vals: Sequence[str] | np.ndarray, exposures: np.ndarray) -> tuple[dict[str, float], dict[str, int]]:
    """Calcule l'exposition cumulée et l'effectif de chaque modalité."""
    vals = np.asarray(str_vals, dtype=object)
    if vals.size == 0:
        return {}, {}
    uniq, inv = np.unique(vals, return_inverse=True)
    exp_sums = np.bincount(inv, weights=exposures, minlength=uniq.size)
    cnt_sums = np.bincount(inv, minlength=uniq.size)
    exp_by_lvl = {str(lvl): float(e) for lvl, e in zip(uniq.tolist(), exp_sums.tolist())}
    cnt_by_lvl = {str(lvl): int(c) for lvl, c in zip(uniq.tolist(), cnt_sums.tolist())}
    return exp_by_lvl, cnt_by_lvl


def _totals_from_code_labels(
    code_labels: Sequence[str],
    raw_exp: np.ndarray,
    raw_cnt: np.ndarray,
) -> tuple[dict[str, float], dict[str, int]]:
    """Agrège expositions et effectifs déjà bincountés après regroupement des modalités."""
    exp_by_lvl: dict[str, float] = {}
    cnt_by_lvl: dict[str, int] = {}
    for lbl, e, c in zip(code_labels, raw_exp.tolist(), raw_cnt.tolist()):
        if c > 0:
            exp_by_lvl[lbl] = exp_by_lvl.get(lbl, 0.0) + float(e)
            cnt_by_lvl[lbl] = cnt_by_lvl.get(lbl, 0) + int(c)
    return exp_by_lvl, cnt_by_lvl


def _categorical_codes_and_levels(
    col: str,
    dataset: PolicyDataset,
    effective_years: np.ndarray,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Renvoie ``(modalités_uniques, codes_lignes)`` pour une colonne catégorielle."""
    if col == "admi_risk_year":
        uniq_y, inv = np.unique(effective_years, return_inverse=True)
        return tuple(str(int(yr)) for yr in uniq_y.tolist()), inv
    arr = dataset.column_array(col)
    if arr.size == 0:
        return (), np.empty(0, dtype=np.int64)
    if col == "driv_y_add_flg":
        is_nan = np.isnan(arr)
        codes = np.where(is_nan, 2, np.where(arr == 1.0, 1, 0))
        all_labels = ("0", "1", "Missing")
        present = np.flatnonzero(np.bincount(codes, minlength=3) > 0)
        if present.size == 3:
            return all_labels, codes
        remap = np.empty(3, dtype=np.int64)
        remap[present] = np.arange(present.size, dtype=np.int64)
        return tuple(all_labels[i] for i in present.tolist()), remap[codes]
    if col in ("veh_seats", "geo_postcode_2digits"):
        uniq_v, inv = np.unique(arr, return_inverse=True)
        labels = tuple(
            "Missing" if math.isnan(float(v)) else str(int(round(float(v))))
            for v in uniq_v.tolist()
        )
        if len(set(labels)) == len(labels):
            return labels, inv
        u_arr, u_inv = np.unique(np.asarray(labels, dtype=object), return_inverse=True)
        return tuple(str(x) for x in u_arr.tolist()), u_inv[inv]
    if arr.dtype.kind == "U":
        uniq_s, inv = np.unique(arr, return_inverse=True)
        return tuple(uniq_s.tolist()), inv
    uniq_o, inv = np.unique(np.asarray(arr, dtype=object), return_inverse=True)
    return tuple(str(v) for v in uniq_o.tolist()), inv


def _format_categorical_values(col: str, dataset: PolicyDataset, effective_years: np.ndarray) -> np.ndarray:
    """Convertit les valeurs d'une colonne catégorielle en tableau de modalités textuelles."""
    labels, codes = _categorical_codes_and_levels(col, dataset, effective_years)
    return np.asarray(labels, dtype=object)[codes]


def _indicator_for_level(code_arr: np.ndarray, row_codes: np.ndarray, level: str, n_rows: int) -> np.ndarray:
    """Construit la colonne indicatrice 0/1 d'une modalité à partir de la table des codes."""
    matching = np.flatnonzero(code_arr == level)
    if matching.size == 1:
        return (row_codes == int(matching[0])).astype(np.float64)
    if matching.size > 1:
        lut = code_arr == level
        return lut[row_codes].astype(np.float64)
    return np.zeros(n_rows, dtype=np.float64)


def _encode_non_categorical_column(
    col: str,
    dataset: PolicyDataset,
    *,
    flg_add_arr: np.ndarray,
    ya_arr: np.ndarray,
    ycf_arr: np.ndarray,
    med_ya: float,
    med_ycf: float,
    numeric_medians: Mapping[str, float],
    include_quadratic_age: bool,
    flg_ycf_vec: Optional[np.ndarray] = None,
) -> list[tuple[str, np.ndarray]]:
    """Encode une variable numérique ou indicatrice (et son éventuel carré centré)."""
    if col == "driv_y_age":
        # Âge du second conducteur centré sur la médiane (environ 29 ans) des seconds
        # conducteurs et nul en l'absence de second conducteur : driv_y_add_flg[T.1]
        # mesure alors la log-relativité d'un second conducteur d'âge médian, sans
        # colinéarité avec driv_y_age (pente par année d'écart à la médiane).
        is_second_driver = flg_add_arr == 1.0
        ya_imputed = np.where(np.isnan(ya_arr), med_ya, ya_arr)
        vec = np.where(is_second_driver, ya_imputed - med_ya, 0.0).astype(np.float64)
        return [("driv_y_age", vec)]
    if col == "veh_years_claim_free":
        vec = np.where(np.isnan(ycf_arr), med_ycf, ycf_arr).astype(np.float64)
        return [("veh_years_claim_free", vec)]
    if col == "flg_driv_m_age":
        vec = np.asarray(extract_flg_driv_m_age(dataset), dtype=np.float64)
        return [("flg_driv_m_age", vec)]
    if col == "flg_driv_y_age":
        vec = np.asarray(extract_flg_driv_y_age(dataset), dtype=np.float64)
        return [("flg_driv_y_age", vec)]
    if col == "flg_veh_age":
        vec = np.asarray(extract_flg_veh_age(dataset), dtype=np.float64)
        return [("flg_veh_age", vec)]
    if col == "flg_missing_ycf":
        vec = flg_ycf_vec if flg_ycf_vec is not None else np.asarray(extract_flg_missing_ycf(dataset), dtype=np.float64)
        return [("flg_missing_ycf", vec)]

    raw_arr = dataset.column_array(col)
    med_val = float(numeric_medians.get(col, 0.0))
    vec = np.where(np.isnan(raw_arr), med_val, raw_arr).astype(np.float64)
    encoded: list[tuple[str, np.ndarray]] = [(col, vec)]
    if col == "driv_m_age" and include_quadratic_age:
        sq_vec = (((vec - _REF_MAIN_DRIVER_AGE) / 10.0) ** 2).astype(np.float64)
        encoded.append(("driv_m_age_sq_centered", sq_vec))
    return encoded


def _encode_interaction_spec(
    spec: Mapping[str, Any],
    dataset: PolicyDataset,
    encoded_columns_by_name: Mapping[str, np.ndarray],
    effective_years: np.ndarray,
    *,
    flg_ycf_vec: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Évalue la colonne numérique correspondant à une spécification d'interaction."""
    kind = spec["kind"]
    if kind == "driv_m_age:flg_driv_m_age":
        flg_age = np.asarray(extract_flg_driv_m_age(dataset), dtype=np.float64)
        return encoded_columns_by_name["driv_m_age"] * flg_age
    if kind == "veh_years_claim_free:flg_missing_ycf":
        flg_ycf = (
            flg_ycf_vec
            if flg_ycf_vec is not None
            else np.asarray(extract_flg_missing_ycf(dataset), dtype=np.float64)
        )
        return encoded_columns_by_name["veh_years_claim_free"] * flg_ycf
    if kind == "driv_m_age:veh_power":
        age_c = (encoded_columns_by_name["driv_m_age"] - _REF_MAIN_DRIVER_AGE) / 10.0
        pow_c = (encoded_columns_by_name["veh_power"] - _REF_VEH_POWER) / 50.0
        return (age_c * pow_c).astype(np.float64)
    if kind == "driv_m_age:veh_age":
        age_c = (encoded_columns_by_name["driv_m_age"] - _REF_MAIN_DRIVER_AGE) / 10.0
        vage_c = (encoded_columns_by_name["veh_age"] - _REF_VEH_AGE) / 5.0
        return (age_c * vage_c).astype(np.float64)
    if kind == "veh_type_van:veh_use":
        u_lvl = spec["use_level"]
        use_col_name = f"veh_use[T.{u_lvl}]"
        if "veh_type[T.van]" in encoded_columns_by_name and use_col_name in encoded_columns_by_name:
            is_van = encoded_columns_by_name["veh_type[T.van]"]
            is_use = encoded_columns_by_name[use_col_name]
        else:
            vtype_vals = np.asarray(_format_categorical_values("veh_type", dataset, effective_years), dtype=object)
            vuse_vals = np.asarray(_format_categorical_values("veh_use", dataset, effective_years), dtype=object)
            is_van = np.where(vtype_vals == "van", 1.0, 0.0)
            is_use = np.where(vuse_vals == u_lvl, 1.0, 0.0)
        return (is_van * is_use).astype(np.float64)
    if kind == "young_driver_u25:year_2021":
        is_u25 = np.where(encoded_columns_by_name["driv_m_age"] < 25.0, 1.0, 0.0)
        is_2021 = np.where(effective_years == 2021, 1.0, 0.0)
        return (is_u25 * is_2021).astype(np.float64)
    if kind == "generic_product":
        return (encoded_columns_by_name[spec["a"]] * encoded_columns_by_name[spec["b"]]).astype(np.float64)
    raise ValueError(f"Unknown interaction spec kind: {kind!r}")


def build_glm_design_matrix_fit(
    prepared_dataset: PolicyDataset,
    *,
    active_features_init: tuple[str, ...],
    include_risk_year: bool,
    min_category_exposure: float,
    kept_category_levels: Optional[Mapping[str, tuple[str, ...]]],
    include_quadratic_age: bool,
    requested_interaction_pairs: tuple[tuple[str, str], ...],
    exposures: np.ndarray,
    category_groups: Optional[Mapping[str, Mapping[str, str]]] = None,
    numeric_bins: Optional[Mapping[str, tuple[tuple[float, float, str], ...]]] = None,
) -> tuple[np.ndarray, tuple[str, ...], dict[str, Any]]:
    """Construit la matrice de design X et fige le schéma d'encodage sur l'entraînement."""
    n = prepared_dataset.size()
    deg = prepared_dataset.degenerate_columns()
    active_feats = [f for f in active_features_init if f not in deg]
    active_set = set(active_feats)

    total_exposure = float(np.sum(exposures))
    apply_rare_grouping = total_exposure > _MIN_TOTAL_EXPOSURE_FOR_RARE_GROUPING and min_category_exposure > 0.0

    raw_years = np.array(prepared_dataset.column_array("admi_risk_year"), dtype=np.int64, copy=True)
    unique_years = sorted(set(int(y) for y in raw_years.tolist()))
    year_active = bool(include_risk_year and len(unique_years) > 1 and "admi_risk_year" not in deg)
    if year_active and "admi_risk_year" not in active_set:
        active_feats.append("admi_risk_year")
        active_set.add("admi_risk_year")

    # Effet principal flg_missing_ycf : dès que veh_years_claim_free est actif et que
    # l'indicateur d'imputation n'est pas dégénéré, il est inséré juste après
    # veh_years_claim_free afin de capter le niveau de risque propre aux polices dont
    # l'historique était manquant (valeur imputée constante). Un indicateur dégénéré
    # (tout à 0 ou tout à 1) est retiré pour éviter une colonne colinéaire à l'intercept.
    flg_ycf_vec = np.asarray(extract_flg_missing_ycf(prepared_dataset), dtype=np.float64)
    flg_ycf_ok = _is_non_degenerate_binary(flg_ycf_vec)
    if "flg_missing_ycf" in active_set and not flg_ycf_ok:
        active_feats.remove("flg_missing_ycf")
        active_set.discard("flg_missing_ycf")
    elif flg_ycf_ok and "veh_years_claim_free" in active_set and "flg_missing_ycf" not in active_set:
        active_feats.insert(active_feats.index("veh_years_claim_free") + 1, "flg_missing_ycf")
        active_set.add("flg_missing_ycf")

    # Si flg_driv_y_age est explicitement demandé mais dégénéré (tout à 0 ou tout à 1),
    # il est retiré pour éviter une colonne nulle ou colinéaire à l'intercept.
    if "flg_driv_y_age" in active_set:
        flg_ya_vec = np.asarray(extract_flg_driv_y_age(prepared_dataset), dtype=np.float64)
        if not _is_non_degenerate_binary(flg_ya_vec):
            active_feats.remove("flg_driv_y_age")
            active_set.discard("flg_driv_y_age")

    # Calcul des médianes d'imputation sur l'échantillon d'entraînement uniquement
    ycf_arr = prepared_dataset.column_array("veh_years_claim_free")
    valid_ycf = ycf_arr[~np.isnan(ycf_arr)]
    med_ycf = float(np.median(valid_ycf)) if valid_ycf.size > 0 else _DEFAULT_MEDIAN_YCF

    ya_arr = prepared_dataset.column_array("driv_y_age")
    flg_add_arr = prepared_dataset.column_array("driv_y_add_flg")
    valid_ya = ya_arr[(flg_add_arr == 1.0) & (~np.isnan(ya_arr))]
    med_ya = float(np.median(valid_ya)) if valid_ya.size > 0 else _DEFAULT_MEDIAN_YOUNG_AGE

    numeric_medians: dict[str, float] = {
        "veh_years_claim_free": med_ycf,
        "driv_y_age": med_ya,
    }
    _special_non_cat = {
        "flg_driv_m_age",
        "flg_driv_y_age",
        "flg_veh_age",
        "flg_missing_ycf",
        "veh_years_claim_free",
        "driv_y_age",
    }
    for col in active_feats:
        if col not in _GLM_CATEGORICAL_COLUMNS and col not in _special_non_cat:
            arr = prepared_dataset.column_array(col)
            valid = arr[~np.isnan(arr)]
            numeric_medians[col] = float(np.median(valid)) if valid.size > 0 else 0.0

    columns: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    term_names: list[str] = ["Intercept"]

    base_levels: dict[str, str] = {}
    non_base_levels: dict[str, tuple[str, ...]] = {}
    rare_grouped_levels: dict[str, frozenset[str]] = {}
    merged_category_levels: dict[str, tuple[str, frozenset[str]]] = {}
    encoded_columns_by_name: dict[str, np.ndarray] = {}
    kept_spec: Mapping[str, tuple[str, ...]] = kept_category_levels or {}
    groups_spec: Mapping[str, Mapping[str, str]] = category_groups or {}
    bins_spec: Mapping[str, tuple[tuple[float, float, str], ...]] = numeric_bins or {}

    for col in active_feats:
        if col in _GLM_CATEGORICAL_COLUMNS or col in bins_spec:
            is_binned_num = col in bins_spec
            if is_binned_num:
                raw_num = prepared_dataset.column_array(col)
                med_val = float(numeric_medians.get(col, 0.0))
                filled_num = np.where(np.isnan(raw_num), med_val, raw_num).astype(np.float64)
                orig_labels, row_codes = _bin_numeric_codes(filled_num, bins_spec[col])
                code_labels = list(orig_labels)
            else:
                orig_labels, row_codes = _categorical_codes_and_levels(col, prepared_dataset, raw_years)
                col_group_map = groups_spec.get(col)
                code_labels = (
                    [col_group_map.get(v, v) for v in orig_labels]
                    if col_group_map is not None
                    else list(orig_labels)
                )

            raw_exp = np.bincount(row_codes, weights=exposures, minlength=len(code_labels))
            raw_cnt = np.bincount(row_codes, minlength=len(code_labels))
            exp_by_lvl, cnt_by_lvl = _totals_from_code_labels(code_labels, raw_exp, raw_cnt)
            kept_levels = None if is_binned_num else kept_spec.get(col)

            rare_set: set[str] = set()
            if (
                not is_binned_num
                and kept_levels is None
                and col not in groups_spec
                and apply_rare_grouping
                and col not in ("admi_risk_year", "driv_y_add_flg")
            ):
                for lvl, exp_sum in exp_by_lvl.items():
                    if exp_sum < min_category_exposure:
                        rare_set.add(lvl)
            if rare_set:
                code_labels = [_RARE_LEVEL_TOKEN if v in rare_set else v for v in code_labels]
                exp_by_lvl, cnt_by_lvl = _totals_from_code_labels(code_labels, raw_exp, raw_cnt)

            # Regroupement des modalités non significatives dans la modalité de référence :
            # seules les modalités conservées restent distinctes, les autres sont fusionnées
            # dans la modalité non conservée la plus exposée (nouvelle référence).
            merged_base: Optional[str] = None
            if kept_levels is not None:
                kept_set = frozenset(kept_levels)
                non_kept = [lvl for lvl in exp_by_lvl if lvl not in kept_set]
                if non_kept:
                    merged_base = max(non_kept, key=lambda k: (exp_by_lvl[k], cnt_by_lvl[k], k))
                    present_kept = frozenset(lvl for lvl in exp_by_lvl if lvl in kept_set)
                    code_labels = [v if v in present_kept else merged_base for v in code_labels]
                    exp_by_lvl, cnt_by_lvl = _totals_from_code_labels(code_labels, raw_exp, raw_cnt)
                    merged_category_levels[col] = (merged_base, present_kept)

            if merged_base is not None:
                base_lvl = merged_base
            elif col == "admi_risk_year" and "2024" in exp_by_lvl:
                base_lvl = "2024"
            else:
                base_lvl = max(
                    exp_by_lvl.keys(),
                    key=lambda k: (exp_by_lvl[k], cnt_by_lvl[k], k),
                )
            if is_binned_num:
                ordered_bin_labels = [lbl for _, _, lbl in bins_spec[col]]
                other_lvls = tuple(
                    lbl for lbl in ordered_bin_labels if lbl in exp_by_lvl and lbl != base_lvl
                )
            else:
                other_lvls = tuple(sorted(k for k in exp_by_lvl if k != base_lvl))
            base_levels[col] = base_lvl
            non_base_levels[col] = other_lvls
            rare_grouped_levels[col] = frozenset(rare_set)

            code_arr = np.asarray(code_labels, dtype=object)
            for lvl in other_lvls:
                ind = _indicator_for_level(code_arr, row_codes, lvl, n)
                t_name = f"{col}[T.{lvl}]"
                columns.append(ind)
                term_names.append(t_name)
                encoded_columns_by_name[t_name] = ind
        else:
            for t_name, vec in _encode_non_categorical_column(
                col,
                prepared_dataset,
                flg_add_arr=flg_add_arr,
                ya_arr=ya_arr,
                ycf_arr=ycf_arr,
                med_ya=med_ya,
                med_ycf=med_ycf,
                numeric_medians=numeric_medians,
                include_quadratic_age=include_quadratic_age,
                flg_ycf_vec=flg_ycf_vec,
            ):
                columns.append(vec)
                term_names.append(t_name)
                encoded_columns_by_name[t_name] = vec

    # Construction des interactions demandées dont les variables parentes sont présentes
    candidate_specs: list[dict[str, Any]] = []
    for a, b in requested_interaction_pairs:
        pair_set = {a, b}
        if pair_set == {"driv_m_age", "flg_driv_m_age"}:
            if "driv_m_age" in encoded_columns_by_name:
                candidate_specs.append({"kind": "driv_m_age:flg_driv_m_age", "name": "inter[driv_m_age:flg_driv_m_age]"})
        elif pair_set == {"veh_years_claim_free", "flg_missing_ycf"}:
            # Si flg_missing_ycf est déjà un effet principal, le produit (égal à la constante
            # imputée x flg_missing_ycf) lui est strictement colinéaire : terme ignoré.
            if "veh_years_claim_free" in encoded_columns_by_name and "flg_missing_ycf" not in encoded_columns_by_name:
                candidate_specs.append(
                    {"kind": "veh_years_claim_free:flg_missing_ycf", "name": "inter[veh_years_claim_free:flg_missing_ycf]"}
                )
        elif pair_set == {"driv_m_age", "veh_power"}:
            if "driv_m_age" in encoded_columns_by_name and "veh_power" in encoded_columns_by_name:
                candidate_specs.append({"kind": "driv_m_age:veh_power", "name": "inter[driv_m_age:veh_power]"})
        elif pair_set == {"driv_m_age", "veh_age"}:
            if "driv_m_age" in encoded_columns_by_name and "veh_age" in encoded_columns_by_name:
                candidate_specs.append({"kind": "driv_m_age:veh_age", "name": "inter[driv_m_age:veh_age]"})
        elif pair_set == {"veh_type", "veh_use"}:
            if "veh_type[T.van]" in encoded_columns_by_name and "veh_use" in base_levels:
                use_candidates = [
                    lvl
                    for lvl in non_base_levels.get("veh_use", ())
                    if lvl == "professional" or not apply_rare_grouping
                ]
                for u_lvl in use_candidates:
                    if f"veh_use[T.{u_lvl}]" in encoded_columns_by_name:
                        candidate_specs.append(
                            {
                                "kind": "veh_type_van:veh_use",
                                "use_level": u_lvl,
                                "name": f"inter[veh_type[T.van]:veh_use[T.{u_lvl}]]",
                            }
                        )
        elif pair_set in ({"driv_m_age", "admi_risk_year"}, {"young_driver_u25", "year_2021"}):
            if "driv_m_age" in encoded_columns_by_name and (year_active or "admi_risk_year" in active_set):
                candidate_specs.append(
                    {"kind": "young_driver_u25:year_2021", "name": "inter[young_driver_u25:year_2021]"}
                )
        elif a in encoded_columns_by_name and b in encoded_columns_by_name:
            candidate_specs.append({"kind": "generic_product", "a": a, "b": b, "name": f"inter[{a}:{b}]"})

    for spec in candidate_specs:
        columns.append(
            _encode_interaction_spec(
                spec,
                prepared_dataset,
                encoded_columns_by_name,
                raw_years,
                flg_ycf_vec=flg_ycf_vec,
            )
        )
        term_names.append(spec["name"])

    X = np.column_stack(columns).astype(np.float64)
    schema: dict[str, Any] = {
        "active_features": tuple(active_feats),
        "base_levels": MappingProxyType(base_levels),
        "non_base_levels": MappingProxyType(non_base_levels),
        "rare_grouped_levels": MappingProxyType(rare_grouped_levels),
        "merged_category_levels": MappingProxyType(merged_category_levels),
        "category_groups": MappingProxyType(dict(groups_spec)),
        "numeric_bins": MappingProxyType(dict(bins_spec)),
        "numeric_medians": MappingProxyType(numeric_medians),
        "interaction_specs": tuple(MappingProxyType(s) for s in candidate_specs),
    }
    return X, tuple(term_names), schema


def build_glm_design_matrix_predict(
    dataset: PolicyDataset,
    *,
    backend: Mapping[str, Any],
    include_quadratic_age: bool,
    effective_years: np.ndarray,
) -> np.ndarray:
    """Reconstruit la matrice de design X_pred selon le schéma gelé à l'entraînement."""
    n = dataset.size()
    active_feats: tuple[str, ...] = backend["active_features"]
    base_levels: Mapping[str, str] = backend["base_levels"]
    non_base_levels: Mapping[str, tuple[str, ...]] = backend["non_base_levels"]
    rare_grouped_levels: Mapping[str, frozenset[str]] = backend["rare_grouped_levels"]
    merged_category_levels: Mapping[str, tuple[str, frozenset[str]]] = backend.get(
        "merged_category_levels", MappingProxyType({})
    )
    groups_spec: Mapping[str, Mapping[str, str]] = backend.get(
        "category_groups", MappingProxyType({})
    )
    bins_spec: Mapping[str, tuple[tuple[float, float, str], ...]] = backend.get(
        "numeric_bins", MappingProxyType({})
    )
    numeric_medians: Mapping[str, float] = backend["numeric_medians"]
    interaction_specs: tuple[Mapping[str, Any], ...] = backend["interaction_specs"]

    flg_add_arr = dataset.column_array("driv_y_add_flg")
    ya_arr = dataset.column_array("driv_y_age")
    ycf_arr = dataset.column_array("veh_years_claim_free")
    med_ya = float(numeric_medians.get("driv_y_age", _DEFAULT_MEDIAN_YOUNG_AGE))
    med_ycf = float(numeric_medians.get("veh_years_claim_free", _DEFAULT_MEDIAN_YCF))

    columns: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    encoded_columns_by_name: dict[str, np.ndarray] = {}

    for col in active_feats:
        if col in _GLM_CATEGORICAL_COLUMNS or col in bins_spec:
            if col in bins_spec:
                raw_num = dataset.column_array(col)
                med_val = float(numeric_medians.get(col, 0.0))
                filled_num = np.where(np.isnan(raw_num), med_val, raw_num).astype(np.float64)
                orig_labels, row_codes = _bin_numeric_codes(filled_num, bins_spec[col])
                code_labels = list(orig_labels)
            else:
                orig_labels, row_codes = _categorical_codes_and_levels(col, dataset, effective_years)
                col_group_map = groups_spec.get(col)
                code_labels = (
                    [col_group_map.get(v, v) for v in orig_labels]
                    if col_group_map is not None
                    else list(orig_labels)
                )
                rare_set = rare_grouped_levels.get(col, frozenset())
                known_lvls = frozenset(non_base_levels.get(col, ())) | {base_levels[col]}
                has_rare_bucket = _RARE_LEVEL_TOKEN in known_lvls
                if rare_set or has_rare_bucket:
                    code_labels = [
                        _RARE_LEVEL_TOKEN if (v in rare_set or (has_rare_bucket and v not in known_lvls)) else v
                        for v in code_labels
                    ]
                if col in merged_category_levels:
                    merged_base, present_kept = merged_category_levels[col]
                    code_labels = [v if v in present_kept else merged_base for v in code_labels]
            code_arr = np.asarray(code_labels, dtype=object)
            for lvl in non_base_levels.get(col, ()):
                ind = _indicator_for_level(code_arr, row_codes, lvl, n)
                t_name = f"{col}[T.{lvl}]"
                columns.append(ind)
                encoded_columns_by_name[t_name] = ind
        else:
            for t_name, vec in _encode_non_categorical_column(
                col,
                dataset,
                flg_add_arr=flg_add_arr,
                ya_arr=ya_arr,
                ycf_arr=ycf_arr,
                med_ya=med_ya,
                med_ycf=med_ycf,
                numeric_medians=numeric_medians,
                include_quadratic_age=include_quadratic_age,
            ):
                columns.append(vec)
                encoded_columns_by_name[t_name] = vec

    for spec in interaction_specs:
        columns.append(
            _encode_interaction_spec(
                spec,
                dataset,
                encoded_columns_by_name,
                effective_years,
            )
        )

    return np.column_stack(columns).astype(np.float64)
