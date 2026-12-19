"""Collection de polices d'assurance (`PolicyDataset`)."""

from __future__ import annotations

import csv
import io
import math
import operator
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal, Optional, Union

import numpy as np

from ._parsing import NA_TOKENS
from .exceptions import DataQualityError, EmptyDatasetError
from .policy import EXPOSURE_UPPER_BOUND, REQUIRED_COLUMNS, PolicyRecord
from .primitives import (
    DRIVER_AGE_CAPPING_BOUNDS,
    DRIVER_AGE_RANGE,
    POSTCODE_2DIGITS_RANGE,
    VEHICLE_AGE_CAP,
    ClaimOutcome,
    DriverProfile,
    VehicleSpec,
)

__all__ = ["PolicyDataset"]

_NAN: Final = math.nan
_MIN_CAP_AGE, _MAX_CAP_AGE = DRIVER_AGE_CAPPING_BOUNDS
_ZERO_OUTCOME: Final = ClaimOutcome(0, 0.0)
_DEGENERATE_STR_TOKENS: Final[tuple[str, ...]] = ("", "NA", "0", "False")
_DEGENERATE_STR_TOKEN_SET: Final[frozenset[str]] = frozenset(_DEGENERATE_STR_TOKENS)
_EXPLANATORY_FEATURE_SET: Final[frozenset[str]] = frozenset(
    {
        "driv_m_age",
        "driv_y_age",
        "driv_y_add_flg",
        "veh_age",
        "veh_power",
        "veh_value",
        "veh_weight",
        "veh_seats",
        "veh_fuel",
        "veh_make",
        "veh_type",
        "veh_use",
        "cont_seniority",
        "veh_years_claim_free",
        "geo_postcode_2digits",
    }
)
_Kind = Literal["int", "float", "str"]

def _opt(x: Optional[float]) -> float:
    """Convertit une valeur optionnelle en flottant ou `NaN`."""
    return _NAN if x is None else float(x)

_Peril = Literal["md", "bi"]
_PERILS: Final[tuple[str, ...]] = ("md", "bi")
_OUTCOME_FIELD: Final[Mapping[str, str]] = {"md": "outcome", "bi": "outcome_bi"}

def _claim(attr: str, peril: _Peril = "md") -> Callable[[PolicyRecord], float]:
    """Construit un extracteur de sinistralité pour l'attribut et le péril demandés."""
    field = _OUTCOME_FIELD[peril]

    def get(r: PolicyRecord) -> float:
        """Extrait la valeur de sinistralité d'une police."""
        out = getattr(r, field)
        return _NAN if out is None else float(getattr(out, attr))

    return get

# Variables explicatives inspectées par `PolicyDataset.degenerate_columns`.
_EXPLANATORY_FEATURES: Final[tuple[str, ...]] = (
    "driv_m_age",
    "driv_y_age",
    "driv_y_add_flg",
    "veh_age",
    "veh_power",
    "veh_value",
    "veh_weight",
    "veh_seats",
    "veh_fuel",
    "veh_make",
    "veh_type",
    "veh_use",
    "cont_seniority",
    "veh_years_claim_free",
    "geo_postcode_2digits",
)

# Registre des colonnes : nom -> (fonction d'extraction, type).
_COLUMNS: Final[Mapping[str, tuple[Callable[[PolicyRecord], Any], _Kind]]] = {
    "id": (lambda r: r.policy_id, "int"),
    "purpose": (lambda r: r.purpose, "str"),
    "admi_risk_year": (lambda r: r.admi_risk_year, "int"),
    "admi_risk_exposure": (lambda r: r.admi_risk_exposure, "float"),
    "cont_seniority": (lambda r: r.cont_seniority, "int"),
    "veh_age": (lambda r: r.vehicle.veh_age, "int"),
    "veh_power": (lambda r: r.vehicle.veh_power, "float"),
    "veh_value": (lambda r: r.vehicle.veh_value, "float"),
    "veh_weight": (lambda r: r.vehicle.veh_weight, "float"),
    "veh_seats": (lambda r: r.vehicle.veh_seats, "int"),
    "veh_fuel": (lambda r: r.vehicle.veh_fuel, "str"),
    "veh_make": (lambda r: r.vehicle.veh_make, "str"),
    "veh_type": (lambda r: r.vehicle.veh_type, "str"),
    "veh_use": (lambda r: r.vehicle.veh_use, "str"),
    "veh_years_claim_free": (lambda r: _opt(r.vehicle.veh_years_claim_free), "float"),
    "driv_m_age": (lambda r: r.driver.driv_m_age, "int"),
    "driv_y_age": (lambda r: _opt(r.driver.driv_y_age), "float"),
    "driv_y_add_flg": (lambda r: _opt(r.driver.driv_y_add_flg), "float"),  # 1.0 / 0.0 / NaN
    # Indicateurs de plafonnement aux bornes et de valeurs manquantes.
    "flg_driv_m_age": (
        lambda r: 1.0 if (r.driver.driv_m_age < _MIN_CAP_AGE or r.driver.driv_m_age > _MAX_CAP_AGE) else 0.0,
        "float",
    ),
    # 0.0 lorsqu'aucun conducteur additionnel n'est renseigné.
    "flg_driv_y_age": (
        lambda r: 1.0
        if (
            r.driver.driv_y_age is not None
            and (r.driver.driv_y_age < _MIN_CAP_AGE or r.driver.driv_y_age > _MAX_CAP_AGE)
        )
        else 0.0,
        "float",
    ),
    "flg_veh_age": (lambda r: 1.0 if r.vehicle.veh_age > VEHICLE_AGE_CAP else 0.0, "float"),
    "flg_missing_ycf": (lambda r: 1.0 if r.vehicle.veh_years_claim_free is None else 0.0, "float"),
    "geo_postcode_2digits": (lambda r: r.geo_postcode_2digits, "int"),
    # Sinistres du péril actif (RC matérielle par défaut, RC corporelle via for_peril("bi")).
    "claim_number": (_claim("claim_number"), "float"),
    "claim_amount": (_claim("claim_amount"), "float"),
    # Sinistres explicites par péril, indépendants de la vue active.
    "claim_number_md": (_claim("claim_number", "md"), "float"),
    "claim_amount_md": (_claim("claim_amount", "md"), "float"),
    "claim_number_bi": (_claim("claim_number", "bi"), "float"),
    "claim_amount_bi": (_claim("claim_amount", "bi"), "float"),
}
_COLUMN_ALIASES: Final[Mapping[str, str]] = {
    "policy_id": "id",
    "claim_nb_tpl_md": "claim_number_md",
    "claim_amt_cut_tpl_md": "claim_amount_md",
    "claim_nb_tpl_bi": "claim_number_bi",
    "claim_amt_cut_tpl_bi": "claim_amount_bi",
}

def _freeze(a: np.ndarray) -> np.ndarray:
    """Rend le tableau NumPy en lecture seule."""
    a.flags.writeable = False
    return a

# Indicateurs d'origine mis en cache avant écrêtement ou imputation, propagés lors des découpages.
_PROPAGATED_INDICATOR_COLUMNS: Final[tuple[str, ...]] = (
    "flg_missing_ycf",
    "flg_driv_m_age",
    "flg_driv_y_age",
    "flg_veh_age",
)
_EXPOSURE_MODIFIED: Final[frozenset[str]] = frozenset({"admi_risk_exposure"})
_RISK_YEAR_MODIFIED: Final[frozenset[str]] = frozenset({"admi_risk_year"})

def _slice_cached_columns(
    source: "PolicyDataset",
    target: "PolicyDataset",
    idx: Union[np.ndarray, Sequence[int]],
) -> None:
    """Recopie dans `target` toutes les colonnes en cache de `source` selon `idx`."""
    target._overridden_cols = source._overridden_cols
    if not source._col_cache:
        return
    idx_arr = idx if (isinstance(idx, np.ndarray) and idx.dtype == np.int64) else np.asarray(idx, dtype=np.int64)
    for col, cached in source._col_cache.items():
        sliced = cached[idx_arr]
        if sliced.base is not None or sliced is cached:
            sliced = np.array(sliced, copy=True)
        sliced.flags.writeable = False
        target._col_cache[col] = sliced
    for col, (codes, uniques) in source._factor_cache.items():
        sliced_codes = codes[idx_arr]
        if sliced_codes.base is not None or sliced_codes is codes:
            sliced_codes = np.array(sliced_codes, copy=True)
        sliced_codes.flags.writeable = False
        target._factor_cache[col] = (sliced_codes, uniques)

def _readonly_view(a: np.ndarray) -> np.ndarray:
    """Retourne une vue en lecture seule d'un tableau NumPy."""
    view = a.view()
    view.flags.writeable = False
    return view

class PolicyDataset:
    """Collection ordonnée de polices d'assurance (`PolicyRecord`) à identifiants uniques."""

    __slots__ = (
        "__weakref__",
        "_records",
        "_id_set",
        "_positive_claim_indices",
        "_col_cache",
        "_factor_cache",
        "_overridden_cols",
        "_degenerate_cols",
        "_mod_count",
    )

    _records: list[PolicyRecord]
    _id_set: set[int]
    _positive_claim_indices: Optional[np.ndarray]
    _col_cache: dict[str, np.ndarray]
    _factor_cache: dict[str, tuple[np.ndarray, tuple[str, ...]]]
    _overridden_cols: frozenset[str]
    _degenerate_cols: Optional[frozenset[str]]
    _mod_count: int

    def __init__(self, records: Iterable[PolicyRecord] = ()) -> None:
        """Crée un jeu de données à partir d'une séquence de polices.

        Args:
            records: Polices à insérer dans l'ordre.

        Raises:
            TypeError: Si un élément n'est pas un `PolicyRecord`.
            DataQualityError: Si deux polices ont le même identifiant.
        """
        self._records = []
        self._id_set = set()
        self._mod_count = 0
        self._invalidate_caches()
        self.extend(records)
        assert self._rep_ok()

    @classmethod
    def _from_trusted(
        cls,
        records: list[PolicyRecord],
        *,
        id_set: Optional[set[int]] = None,
        check_rep: bool = True,
    ) -> "PolicyDataset":
        """Construit directement un jeu de données à partir d'une liste déjà validée."""
        ds = cls.__new__(cls)
        ds._records = records
        ds._id_set = {r.policy_id for r in records} if id_set is None else id_set
        ds._mod_count = 0
        ds._invalidate_caches()
        if check_rep:
            assert ds._rep_ok()
        return ds

    def _propagate_unchanged_from(
        self,
        source: "PolicyDataset",
        modified: frozenset[str],
    ) -> None:
        """Recopie depuis `source` le cache des colonnes et indices non modifiés."""
        self._overridden_cols = source._overridden_cols - modified
        for col, cached in source._col_cache.items():
            if col not in modified:
                self._col_cache[col] = cached
        for col, factor in source._factor_cache.items():
            if col not in modified:
                self._factor_cache[col] = factor
        if "claim_number" not in modified and source._positive_claim_indices is not None:
            self._positive_claim_indices = source._positive_claim_indices
        if not (modified & _EXPLANATORY_FEATURE_SET) and source._degenerate_cols is not None:
            self._degenerate_cols = source._degenerate_cols

    @classmethod
    def from_csv_file(
        cls,
        path: Union[Path, str],
        delimiter: str = ";",
        *,
        encoding: str = "utf-8",
    ) -> "PolicyDataset":
        """Charge un jeu de données depuis un fichier CSV.

        Args:
            path: Chemin vers le fichier CSV.
            delimiter: Séparateur de colonnes (`;` par défaut ; bascule sur `,` s'il est absent de l'en-tête).
            encoding: Encodage du fichier CSV.

        Returns:
            Jeu de données validé.

        Raises:
            FileNotFoundError: Si le fichier n'existe pas.
            EmptyDatasetError: Si le fichier ne contient aucune ligne de données.
            DataQualityError: Si une colonne est manquante, une ligne mal formée ou un identifiant dupliqué.
        """
        path = Path(path)
        with path.open("r", encoding=encoding, newline="") as fh:
            header = fh.readline()
            # Bascule automatiquement sur la virgule si le séparateur attendu est absent de l'en-tête.
            if delimiter not in header and "," in header:
                delimiter = ","
            fh.seek(0)
            return cls._from_lines(fh, delimiter, source=str(path))

    @classmethod
    def from_csv_text(
        cls,
        text: str,
        delimiter: str = ";",
    ) -> "PolicyDataset":
        """Charge un jeu de données depuis une chaîne de caractères au format CSV.

        Args:
            text: Contenu CSV complet avec ligne d'en-tête.
            delimiter: Séparateur de colonnes.

        Returns:
            Jeu de données validé.

        Raises:
            EmptyDatasetError: Si le texte ne contient aucune ligne de données.
            DataQualityError: Si les données sont invalides.
        """
        return cls._from_lines(
            io.StringIO(text.lstrip("\ufeff"), newline=""), delimiter, source="<text>"
        )

    @classmethod
    def _from_lines(
        cls,
        lines: Iterable[str],
        delimiter: str,
        *,
        source: str,
    ) -> "PolicyDataset":
        """Parse et valide un flux de lignes CSV avec chemin rapide et repli sur `PolicyRecord.from_csv_row`."""
        raw_reader = csv.reader(lines, delimiter=delimiter)
        raw_header = next(raw_reader, None)
        if raw_header is None:
            raise EmptyDatasetError(f"{source}: no header row")
        header = [c.lstrip("\ufeff") for c in raw_header]
        absent = [c for c in REQUIRED_COLUMNS if c not in header]
        if absent:
            raise DataQualityError(f"{source}: missing required columns {absent}")

        n_cols = len(header)
        col_pos = {name: i for i, name in enumerate(header)}
        idx_id = col_pos["id"]
        idx_purpose = col_pos["purpose"]
        idx_year = col_pos["admi_risk_year"]
        idx_expo = col_pos["admi_risk_exposure"]
        idx_sen = col_pos["cont_seniority"]
        idx_vage = col_pos["veh_age"]
        idx_vpow = col_pos["veh_power"]
        idx_vval = col_pos["veh_value"]
        idx_vwgt = col_pos["veh_weight"]
        idx_vseats = col_pos["veh_seats"]
        idx_vfuel = col_pos["veh_fuel"]
        idx_vmake = col_pos["veh_make"]
        idx_vtype = col_pos["veh_type"]
        idx_vuse = col_pos["veh_use"]
        idx_vycf = col_pos["veh_years_claim_free"]
        idx_mage = col_pos["driv_m_age"]
        idx_yage = col_pos["driv_y_age"]
        idx_yflg = col_pos["driv_y_add_flg"]
        idx_pc = col_pos["geo_postcode_2digits"]
        idx_nb_md = col_pos["claim_nb_tpl_md"]
        idx_amt_md = col_pos["claim_amt_cut_tpl_md"]
        idx_nb_bi = col_pos["claim_nb_tpl_bi"]
        idx_amt_bi = col_pos["claim_amt_cut_tpl_bi"]

        _int = int
        _float = float
        _isfinite = math.isfinite
        _new = object.__new__
        _set = object.__setattr__
        _intern = sys.intern
        _na = NA_TOKENS
        _exp_hi = EXPOSURE_UPPER_BOUND
        _age_lo, _age_hi = DRIVER_AGE_RANGE
        _pc_lo, _pc_hi = POSTCODE_2DIGITS_RANGE
        _zero = _ZERO_OUTCOME

        records: list[PolicyRecord] = []
        seen: dict[int, int] = {}
        driver_cache: dict[tuple[int, Optional[bool]], DriverProfile] = {}

        for parts in raw_reader:
            line = raw_reader.line_num
            if len(parts) != n_cols:
                raise DataQualityError(f"{source}:{line}: expected {n_cols} fields")
            try:
                purpose = _intern(parts[idx_purpose].strip())
                if purpose != "train" and purpose != "game":
                    raise ValueError
                pid = _int(parts[idx_id])
                if pid <= 0:
                    raise ValueError
                yr = _int(parts[idx_year])
                if yr < 1900 or yr > 2100:
                    raise ValueError
                expo = _float(parts[idx_expo])
                if not (_isfinite(expo) and 0.0 < expo <= _exp_hi):
                    raise ValueError
                sen = _int(parts[idx_sen])
                if sen < 0:
                    raise ValueError

                vage = _int(parts[idx_vage])
                vpow = _float(parts[idx_vpow])
                vval = _float(parts[idx_vval])
                vwgt = _float(parts[idx_vwgt])
                vseats = _int(parts[idx_vseats])
                if (
                    vage < 0
                    or vseats < 1
                    or not (_isfinite(vpow) and vpow >= 0.0)
                    or not (_isfinite(vval) and vval > 0.0)
                    or not (_isfinite(vwgt) and vwgt >= 0.0)
                ):
                    raise ValueError
                vfuel = _intern(parts[idx_vfuel].strip())
                vmake = _intern(parts[idx_vmake].strip())
                vtype = _intern(parts[idx_vtype].strip())
                vuse = _intern(parts[idx_vuse].strip())
                if not (vfuel and vmake and vtype and vuse):
                    raise ValueError
                s_ycf = parts[idx_vycf].strip()
                if s_ycf in _na:
                    vycf: Optional[int] = None
                else:
                    vycf = _int(s_ycf)
                    if vycf < 0:
                        raise ValueError

                mage = _int(parts[idx_mage])
                if mage < _age_lo or mage > _age_hi:
                    raise ValueError
                s_yage = parts[idx_yage].strip()
                s_yflg = parts[idx_yflg].strip()
                if s_yage in _na and s_yflg == "0":
                    drv = driver_cache.get((mage, False))
                    if drv is None:
                        drv = _new(DriverProfile)
                        _set(drv, "driv_m_age", mage)
                        _set(drv, "driv_y_age", None)
                        _set(drv, "driv_y_add_flg", False)
                        driver_cache[(mage, False)] = drv
                elif s_yage in _na and s_yflg in _na:
                    drv = driver_cache.get((mage, None))
                    if drv is None:
                        drv = _new(DriverProfile)
                        _set(drv, "driv_m_age", mage)
                        _set(drv, "driv_y_age", None)
                        _set(drv, "driv_y_add_flg", None)
                        driver_cache[(mage, None)] = drv
                elif s_yflg == "1" and s_yage not in _na:
                    yage = _int(s_yage)
                    if yage < _age_lo or yage > _age_hi:
                        raise ValueError
                    drv = _new(DriverProfile)
                    _set(drv, "driv_m_age", mage)
                    _set(drv, "driv_y_age", yage)
                    _set(drv, "driv_y_add_flg", True)
                else:
                    raise ValueError

                pc_raw = _int(parts[idx_pc])
                pc = pc_raw // 100 if pc_raw >= 1000 else pc_raw
                if pc < _pc_lo or pc > _pc_hi:
                    raise ValueError

                if purpose != "train":
                    out_md: Optional[ClaimOutcome] = None
                    out_bi: Optional[ClaimOutcome] = None
                else:
                    s_nb_md = parts[idx_nb_md].strip()
                    s_amt_md = parts[idx_amt_md].strip()
                    if s_nb_md == "0" and (s_amt_md == "0" or s_amt_md == "0.0"):
                        out_md = _zero
                    elif s_nb_md in _na and s_amt_md in _na:
                        out_md = None
                    elif s_nb_md in _na or s_amt_md in _na:
                        raise ValueError
                    else:
                        nb_md = _int(s_nb_md)
                        amt_md = _float(s_amt_md)
                        if nb_md < 0 or not _isfinite(amt_md) or amt_md < 0.0 or (nb_md == 0 and amt_md != 0.0):
                            raise ValueError
                        out_md = _new(ClaimOutcome)
                        _set(out_md, "claim_number", nb_md)
                        _set(out_md, "claim_amount", amt_md)

                    s_nb_bi = parts[idx_nb_bi].strip()
                    s_amt_bi = parts[idx_amt_bi].strip()
                    if s_nb_bi == "0" and (s_amt_bi == "0" or s_amt_bi == "0.0"):
                        out_bi = _zero
                    elif s_nb_bi in _na and s_amt_bi in _na:
                        out_bi = None
                    elif s_nb_bi in _na or s_amt_bi in _na:
                        raise ValueError
                    else:
                        nb_bi = _int(s_nb_bi)
                        amt_bi = _float(s_amt_bi)
                        if nb_bi < 0 or not _isfinite(amt_bi) or amt_bi < 0.0 or (nb_bi == 0 and amt_bi != 0.0):
                            raise ValueError
                        out_bi = _new(ClaimOutcome)
                        _set(out_bi, "claim_number", nb_bi)
                        _set(out_bi, "claim_amount", amt_bi)

                veh = _new(VehicleSpec)
                _set(veh, "veh_age", vage)
                _set(veh, "veh_power", vpow)
                _set(veh, "veh_value", vval)
                _set(veh, "veh_weight", vwgt)
                _set(veh, "veh_seats", vseats)
                _set(veh, "veh_fuel", vfuel)
                _set(veh, "veh_make", vmake)
                _set(veh, "veh_type", vtype)
                _set(veh, "veh_use", vuse)
                _set(veh, "veh_years_claim_free", vycf)

                rec = _new(PolicyRecord)
                _set(rec, "policy_id", pid)
                _set(rec, "purpose", purpose)
                _set(rec, "admi_risk_year", yr)
                _set(rec, "admi_risk_exposure", expo)
                _set(rec, "cont_seniority", sen)
                _set(rec, "vehicle", veh)
                _set(rec, "driver", drv)
                _set(rec, "geo_postcode_2digits", pc)
                _set(rec, "outcome", out_md)
                _set(rec, "outcome_bi", out_bi)
            except ValueError:
                try:
                    rec = PolicyRecord.from_csv_row(dict(zip(header, parts)))
                except DataQualityError as exc:
                    raise type(exc)(f"{source}:{line}: {exc}") from exc

            first = seen.setdefault(rec.policy_id, line)
            if first != line:
                raise DataQualityError(f"{source}:{line}: duplicate policy id {rec.policy_id} (first at line {first})")
            records.append(rec)

        if not records:
            raise EmptyDatasetError(f"{source}: no data rows")
        return cls._from_trusted(records, id_set=set(seen), check_rep=False)

    def add(self, record: PolicyRecord) -> None:
        """Ajoute une police à la fin du jeu de données.

        Args:
            record: Police à ajouter.

        Raises:
            TypeError: Si `record` n'est pas un `PolicyRecord`.
            DataQualityError: Si l'identifiant existe déjà.
        """
        self.extend((record,))

    def extend(self, records: Iterable[PolicyRecord]) -> None:
        """Ajoute plusieurs polices au jeu de données.

        Args:
            records: Polices à ajouter.

        Raises:
            TypeError: Si un élément n'est pas un `PolicyRecord`.
            DataQualityError: Si un identifiant est en doublon.
        """
        batch = list(records)
        new_ids: set[int] = set()
        for r in batch:
            if not isinstance(r, PolicyRecord):
                raise TypeError(f"expected PolicyRecord, got {type(r).__name__}")
            if r.policy_id in self._id_set or r.policy_id in new_ids:
                raise DataQualityError(f"duplicate policy id {r.policy_id}")
            new_ids.add(r.policy_id)
        if not batch:
            return
        self._records.extend(batch)
        self._id_set = self._id_set | new_ids
        self._mod_count += 1
        self._invalidate_caches()

    def copy(self) -> "PolicyDataset":
        """Retourne une copie indépendante du jeu de données.

        Returns:
            Nouvelle instance de `PolicyDataset` partageant les enregistrements immuables.
        """
        ds = PolicyDataset._from_trusted(list(self._records), id_set=self._id_set, check_rep=False)
        ds._positive_claim_indices = self._positive_claim_indices
        ds._col_cache = dict(self._col_cache)
        ds._factor_cache = dict(self._factor_cache)
        ds._overridden_cols = self._overridden_cols
        ds._degenerate_cols = self._degenerate_cols
        return ds

    def _with_col_overrides(self, overrides: Mapping[str, np.ndarray]) -> "PolicyDataset":
        """Crée une copie légère remplaçant uniquement des colonnes en cache."""
        n = len(self._records)
        ds = PolicyDataset._from_trusted(self._records, id_set=self._id_set, check_rep=False)
        ds._positive_claim_indices = self._positive_claim_indices
        ds._propagate_unchanged_from(self, frozenset(overrides))
        ds._overridden_cols = self._overridden_cols | frozenset(overrides)
        for col, arr in overrides.items():
            vec = np.array(arr, copy=True)
            if vec.shape != (n,):
                raise ValueError(f"override column {col!r} expected length {n}, got shape {vec.shape}")
            ds._col_cache[col] = _freeze(vec)
        return ds

    def split_by_purpose(self) -> tuple["PolicyDataset", "PolicyDataset"]:
        """Sépare le jeu de données en sous-ensembles `train` et `game`.

        Returns:
            Couple `(train, game)` de `PolicyDataset`.
        """
        if self._col_cache:
            train_idx = [i for i, r in enumerate(self._records) if r.purpose == "train"]
            game_idx = [i for i, r in enumerate(self._records) if r.purpose == "game"]
            train_ds = PolicyDataset._from_trusted([self._records[i] for i in train_idx], check_rep=False)
            game_ds = PolicyDataset._from_trusted([self._records[i] for i in game_idx], check_rep=False)
            _slice_cached_columns(self, train_ds, train_idx)
            _slice_cached_columns(self, game_ds, game_idx)
            return train_ds, game_ds
        train_recs: list[PolicyRecord] = []
        game_recs: list[PolicyRecord] = []
        for r in self._records:
            if r.purpose == "train":
                train_recs.append(r)
            elif r.purpose == "game":
                game_recs.append(r)
        return (
            PolicyDataset._from_trusted(train_recs, check_rep=False),
            PolicyDataset._from_trusted(game_recs, check_rep=False),
        )

    def with_exposure(self, value: float = 1.0) -> "PolicyDataset":
        """Retourne une copie dont toutes les polices portent l'exposition `value` tout en conservant les indicateurs `flg_*`.

        Args:
            value: Exposition commune dans `(0, EXPOSURE_UPPER_BOUND]`.

        Returns:
            Nouveau `PolicyDataset`.

        Raises:
            ValueError: Si `value` est hors de `(0, EXPOSURE_UPPER_BOUND]`.
        """
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0.0 < value <= EXPOSURE_UPPER_BOUND):
            raise ValueError(f"value must be a float in (0, {EXPOSURE_UPPER_BOUND}], got {value!r}")
        fval = float(value)
        records = [r._clone_trusted(admi_risk_exposure=fval) for r in self._records]
        result = PolicyDataset._from_trusted(records, id_set=self._id_set, check_rep=False)
        result._propagate_unchanged_from(self, _EXPOSURE_MODIFIED)
        result._col_cache["admi_risk_exposure"] = _freeze(np.full(len(records), fval, dtype=np.float64))
        return result

    def with_risk_year(self, year: int) -> "PolicyDataset":
        """Retourne une copie dont toutes les polices portent l'exercice `year` tout en conservant les indicateurs `flg_*`.

        Args:
            year: Exercice commun compris entre 1900 et 2100.

        Returns:
            Nouveau `PolicyDataset`.

        Raises:
            ValueError: Si `year` n'est pas un entier compris entre 1900 et 2100.
        """
        if isinstance(year, bool) or not isinstance(year, int) or not (1900 <= year <= 2100):
            raise ValueError(f"year must be an int in [1900, 2100], got {year!r}")
        records = [r._clone_trusted(admi_risk_year=year) for r in self._records]
        result = PolicyDataset._from_trusted(records, id_set=self._id_set, check_rep=False)
        result._propagate_unchanged_from(self, _RISK_YEAR_MODIFIED)
        result._col_cache["admi_risk_year"] = _freeze(np.full(len(records), year, dtype=np.int64))
        return result

    def for_peril(self, peril: _Peril) -> "PolicyDataset":
        """Retourne une vue dont `claim_number` et `claim_amount` portent sur le péril demandé.

        Args:
            peril: Péril actif, `"md"` (RC dommages matériels) ou `"bi"` (RC dommages corporels).

        Returns:
            Nouveau `PolicyDataset` partageant les polices d'origine avec les colonnes du péril sélectionné.

        Raises:
            ValueError: Si `peril` n'est ni `"md"` ni `"bi"`.
        """
        if peril not in _PERILS:
            raise ValueError(f"peril must be one of {_PERILS}, got {peril!r}")
        overrides = {
            "claim_number": self.column_array(f"claim_number_{peril}"),
            "claim_amount": self.column_array(f"claim_amount_{peril}"),
        }
        ds = self._with_col_overrides(overrides)
        ds._positive_claim_indices = None  # Recalculé paresseusement sur le péril actif.
        return ds

    def filter_positive_claims(self) -> "PolicyDataset":
        """Extrait les polices ayant au moins un sinistre pour le péril actif en propageant les indicateurs `flg_*`.

        Returns:
            Nouveau `PolicyDataset` restreint aux polices sinistrées.
        """
        idx = self._get_positive_claim_indices()
        idx_list = idx.tolist()
        ds = PolicyDataset._from_trusted([self._records[i] for i in idx_list], check_rep=False)
        _slice_cached_columns(self, ds, idx)
        return ds

    def subset_by_indices(self, indices: Sequence[int]) -> "PolicyDataset":
        """Extrait un sous-ensemble de polices selon les indices demandés.

        Args:
            indices: Séquence d'indices entiers uniques.

        Returns:
            Nouveau `PolicyDataset` contenant les polices sélectionnées.

        Raises:
            TypeError: Si les indices ne sont pas des entiers.
            IndexError: Si un indice est hors bornes.
            ValueError: Si des indices sont dupliqués.
        """
        n = len(self._records)
        if isinstance(indices, np.ndarray):
            if indices.dtype.kind not in "iu":
                raise TypeError(f"indices must be integers, got dtype {indices.dtype}")
            idx_arr = np.asarray(indices, dtype=np.int64).ravel()
        elif isinstance(indices, range):
            idx_arr = np.arange(indices.start, indices.stop, indices.step, dtype=np.int64)
        else:
            idx_list = []
            for i in indices:
                if isinstance(i, (bool, np.bool_)):
                    raise TypeError("boolean indices are not supported")
                idx_list.append(operator.index(i))
            idx_arr = np.asarray(idx_list, dtype=np.int64)
        if idx_arr.size > 0:
            is_strictly_sorted = idx_arr.size == 1 or bool(np.all(idx_arr[1:] > idx_arr[:-1]))
            if is_strictly_sorted:
                if int(idx_arr[0]) < 0 or int(idx_arr[-1]) >= n:
                    bad = idx_arr[(idx_arr < 0) | (idx_arr >= n)][:5].tolist()
                    raise IndexError(f"indices out of range [0, {n}): {bad}")
            else:
                if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= n:
                    bad = idx_arr[(idx_arr < 0) | (idx_arr >= n)][:5].tolist()
                    raise IndexError(f"indices out of range [0, {n}): {bad}")
                if np.unique(idx_arr).size != idx_arr.size:
                    raise ValueError("indices must be unique")
        idx_list = idx_arr.tolist()
        ds = PolicyDataset._from_trusted([self._records[i] for i in idx_list], check_rep=False)
        _slice_cached_columns(self, ds, idx_arr)
        return ds

    def size(self) -> int:
        """Retourne le nombre de polices du jeu de données.

        Returns:
            Effectif total du jeu de données.
        """
        return len(self._records)

    def __len__(self) -> int:
        """Retourne le nombre de polices du jeu de données."""
        return len(self._records)

    def __iter__(self) -> Iterator[PolicyRecord]:
        """Parcourt les polices dans l'ordre en détectant les mutations concurrentes."""
        expected = self._mod_count
        for r in self._records:
            if self._mod_count != expected:
                raise RuntimeError("PolicyDataset mutated during iteration")
            yield r

    def __getitem__(self, index: int) -> PolicyRecord:
        """Retourne la police située à la position `index`."""
        return self._records[operator.index(index)]

    def __contains__(self, policy_id: object) -> bool:
        """Indique si l'identifiant `policy_id` est présent dans le jeu de données."""
        return policy_id in self._id_set

    def __repr__(self) -> str:
        """Retourne une représentation textuelle synthétique du jeu de données."""
        n_train = sum(1 for r in self._records if r.purpose == "train")
        return f"PolicyDataset(n={len(self)}, train={n_train}, game={len(self) - n_train})"

    @staticmethod
    def available_columns() -> tuple[str, ...]:
        """Retourne les noms de colonnes accessibles via `column_array`.

        Returns:
            Tuple ordonné des noms de colonnes disponibles.
        """
        return tuple(_COLUMNS)

    def column_array(self, col_name: str) -> np.ndarray:
        """Extrait la colonne `col_name` sous forme de tableau NumPy en lecture seule.

        Args:
            col_name: Nom de la colonne ou alias reconnu.

        Returns:
            Tableau NumPy non modifiable contenant les valeurs de la colonne.

        Raises:
            KeyError: Si le nom de colonne est inconnu.
        """
        name = _COLUMN_ALIASES.get(col_name, col_name)
        cached = self._col_cache.get(name)
        if cached is None:
            try:
                extractor, kind = _COLUMNS[name]
            except KeyError:
                raise KeyError(f"unknown column {col_name!r}; available: {', '.join(_COLUMNS)}") from None
            cached = _freeze(self._build_column(extractor, kind))
            self._col_cache[name] = cached
        return _readonly_view(cached)

    def factorized_column(self, col_name: str) -> tuple[np.ndarray, tuple[str, ...]]:
        """Factorise une colonne catégorielle en `(codes_int32, uniques)` avec mise en cache."""
        name = _COLUMN_ALIASES.get(col_name, col_name)
        cached = self._factor_cache.get(name)
        if cached is not None:
            return _readonly_view(cached[0]), cached[1]
        import pandas as pd

        arr = self.column_array(name)
        codes, uniques = pd.factorize(arr, sort=False)
        codes_arr = _freeze(np.asarray(codes, dtype=np.int32))
        uniques_tup = tuple(str(u) for u in uniques.tolist())
        self._factor_cache[name] = (codes_arr, uniques_tup)
        return _readonly_view(codes_arr), uniques_tup

    def positive_claim_indices(self) -> np.ndarray:
        """Retourne les indices des polices ayant au moins un sinistre pour le péril actif.

        Returns:
            Tableau NumPy d'indices entiers en lecture seule.
        """
        return _readonly_view(self._get_positive_claim_indices())

    def degenerate_columns(self) -> frozenset[str]:
        """Identifie les variables explicatives dégénérées (nulles, manquantes ou constantes).

        Returns:
            Ensemble figé des noms de variables explicatives dégénérées.
        """
        if self._degenerate_cols is not None:
            return self._degenerate_cols
        if len(self._records) == 0:
            result = frozenset(_EXPLANATORY_FEATURES)
            self._degenerate_cols = result
            return result
        deg: set[str] = set()
        overridden = self._overridden_cols
        for col in _EXPLANATORY_FEATURES:
            arr = self.column_array(col)
            if arr.dtype.kind == "U":
                if col in overridden:
                    uniq = np.unique(arr)
                    tokens = {str(v).strip() for v in uniq.tolist()}
                    if tokens <= _DEGENERATE_STR_TOKEN_SET:
                        deg.add(col)
                elif bool(np.all(np.isin(arr, _DEGENERATE_STR_TOKENS))):
                    deg.add(col)
            else:
                f_arr = arr if arr.dtype == np.float64 else arr.astype(np.float64)
                nan_mask = np.isnan(f_arr)
                valid = f_arr[~nan_mask]
                if valid.size == 0 or bool(np.all(valid == 0.0)):
                    deg.add(col)
                elif (valid.size >= 2 or not nan_mask.any()) and float(np.ptp(valid)) == 0.0:
                    deg.add(col)
        result = frozenset(deg)
        self._degenerate_cols = result
        return result

    def _build_column(self, extractor: Callable[[PolicyRecord], Any], kind: _Kind) -> np.ndarray:
        """Construit le tableau NumPy d'une colonne à partir de son extracteur."""
        n = len(self._records)
        if kind == "str":
            return np.array([extractor(r) for r in self._records], dtype=np.str_)
        dtype = np.int64 if kind == "int" else np.float64
        return np.fromiter((extractor(r) for r in self._records), dtype=dtype, count=n)

    def _get_positive_claim_indices(self) -> np.ndarray:
        """Calcule et met en cache les indices des polices sinistrées du péril actif."""
        if self._positive_claim_indices is None:
            # NaN >= 1 vaut False, ce qui exclut automatiquement les polices sans sinistralité.
            counts = self.column_array("claim_number")
            self._positive_claim_indices = _freeze(np.flatnonzero(counts >= 1.0).astype(np.int64))
        return self._positive_claim_indices

    def _invalidate_caches(self) -> None:
        """Réinitialise l'ensemble des caches dérivés du jeu de données."""
        self._positive_claim_indices = None
        self._col_cache = {}
        self._factor_cache = {}
        self._overridden_cols = frozenset()
        self._degenerate_cols = None

    def __getstate__(self) -> tuple[list[PolicyRecord], dict[str, np.ndarray], frozenset[str], int]:
        """Sérialise uniquement les enregistrements et les colonnes non reconstructibles en cache."""
        keep_keys = set(_PROPAGATED_INDICATOR_COLUMNS) | set(self._overridden_cols)
        kept_cache = {col: arr for col, arr in self._col_cache.items() if col in keep_keys}
        return self._records, kept_cache, self._overridden_cols, self._mod_count

    def __setstate__(self, state: tuple[list[PolicyRecord], dict[str, np.ndarray], frozenset[str], int]) -> None:
        """Restaure l'état après désérialisation en figeant les tableaux en lecture seule."""
        records, kept_cache, overridden_cols, mod_count = state
        self._records = records
        self._id_set = {r.policy_id for r in records}
        self._positive_claim_indices = None
        self._col_cache = {col: _freeze(np.array(arr, copy=False)) for col, arr in kept_cache.items()}
        self._factor_cache = {}
        self._overridden_cols = overridden_cols
        self._degenerate_cols = None
        self._mod_count = mod_count

    def _rep_ok(self) -> bool:
        """Vérifie la cohérence interne du jeu de données et de ses caches."""
        n = len(self._records)
        if not all(isinstance(r, PolicyRecord) for r in self._records):
            return False
        if len(self._id_set) != n or self._id_set != {r.policy_id for r in self._records}:
            return False
        arr = self._positive_claim_indices
        if arr is not None and (arr.flags.writeable or (arr.size and (arr.min() < 0 or arr.max() >= n))):
            return False
        return all(not a.flags.writeable and len(a) == n for a in self._col_cache.values())
