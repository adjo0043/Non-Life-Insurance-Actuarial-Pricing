"""Collection de polices d'assurance (``PolicyDataset``)."""

from __future__ import annotations

import csv
import io
import math
import operator
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal, Optional, Union

import numpy as np

from .exceptions import DataQualityError, EmptyDatasetError
from .policy import EXPOSURE_UPPER_BOUND, REQUIRED_COLUMNS, PolicyRecord
from .primitives import DRIVER_AGE_CAPPING_BOUNDS, VEHICLE_AGE_CAP

__all__ = ["PolicyDataset"]

_NAN: Final = math.nan
_MIN_CAP_AGE, _MAX_CAP_AGE = DRIVER_AGE_CAPPING_BOUNDS
_Kind = Literal["int", "float", "str"]


def _opt(x: Optional[float]) -> float:
    return _NAN if x is None else float(x)


_Peril = Literal["md", "bi"]
_PERILS: Final[tuple[str, ...]] = ("md", "bi")
_OUTCOME_FIELD: Final[Mapping[str, str]] = {"md": "outcome", "bi": "outcome_bi"}


def _claim(attr: str, peril: _Peril = "md") -> Callable[[PolicyRecord], float]:
    field = _OUTCOME_FIELD[peril]

    def get(r: PolicyRecord) -> float:
        out = getattr(r, field)
        return _NAN if out is None else float(getattr(out, attr))

    return get


# Variables explicatives inspectées par PolicyDataset.degenerate_columns.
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
    # identifiant, échantillon et exposition
    "id": (lambda r: r.policy_id, "int"),
    "purpose": (lambda r: r.purpose, "str"),
    "admi_risk_year": (lambda r: r.admi_risk_year, "int"),
    "admi_risk_exposure": (lambda r: r.admi_risk_exposure, "float"),
    "cont_seniority": (lambda r: r.cont_seniority, "int"),
    # véhicule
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
    # conducteur
    "driv_m_age": (lambda r: r.driver.driv_m_age, "int"),
    "driv_y_age": (lambda r: _opt(r.driver.driv_y_age), "float"),
    "driv_y_add_flg": (lambda r: _opt(r.driver.driv_y_add_flg), "float"),  # 1.0 / 0.0 / NaN
    # indicateurs de plafonnement aux bornes (strictement hors de [18, 80] et de [0, 25])
    # et de valeurs manquantes
    "flg_driv_m_age": (
        lambda r: 1.0 if (r.driver.driv_m_age < _MIN_CAP_AGE or r.driver.driv_m_age > _MAX_CAP_AGE) else 0.0,
        "float",
    ),
    # 0.0 si aucun conducteur additionnel n'est renseigné (driv_y_age manquant)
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
    # géographie (zone postale à 2 chiffres)
    "geo_postcode_2digits": (lambda r: r.geo_postcode_2digits, "int"),
    # sinistres du péril actif (NaN si inconnu) : RC matérielle par défaut, RC corporelle dans
    # une vue ``for_peril("bi")``. Toute l'analyse et la modélisation lisent ces deux colonnes.
    "claim_number": (_claim("claim_number"), "float"),
    "claim_amount": (_claim("claim_amount"), "float"),
    # sinistres par péril, indépendants de la vue active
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


# Indicateurs d'origine (avant écrêtement / imputation) pouvant être mis en cache par les
# transformateurs (DriverAgeCapper, MissingValueImputer) et devant suivre tout découpage.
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
    idx_list: Sequence[int],
) -> None:
    """Recopie dans ``target`` toutes les colonnes déjà mises en cache de ``source`` selon ``idx_list``."""
    target._overridden_cols = source._overridden_cols
    if not source._col_cache:
        return
    idx_arr = np.asarray(idx_list, dtype=np.int64)
    for col, cached in source._col_cache.items():
        sliced = cached[idx_arr]
        if sliced.base is not None or sliced is cached:
            sliced = np.array(sliced, copy=True)
        sliced.flags.writeable = False
        target._col_cache[col] = sliced


def _readonly_view(a: np.ndarray) -> np.ndarray:
    view = a.view()
    view.flags.writeable = False
    return view


class PolicyDataset:
    """Collection ordonnée de polices d'assurance (``PolicyRecord``) avec identifiants uniques."""

    __slots__ = ("_records", "_id_set", "_positive_claim_indices", "_col_cache", "_overridden_cols", "_mod_count")

    _records: list[PolicyRecord]
    _id_set: set[int]
    _positive_claim_indices: Optional[np.ndarray]
    _col_cache: dict[str, np.ndarray]
    _overridden_cols: frozenset[str]
    _mod_count: int

    def __init__(self, records: Iterable[PolicyRecord] = ()) -> None:
        """Crée un jeu de données à partir d'une séquence de polices.

        Args:
            records: Polices à insérer dans l'ordre.

        Raises:
            TypeError: Si un élément n'est pas un PolicyRecord.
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
        """Recopie depuis ``source`` le cache des colonnes et indices non modifiés."""
        self._overridden_cols = source._overridden_cols - modified
        for col, cached in source._col_cache.items():
            if col not in modified:
                self._col_cache[col] = cached
        if "claim_number" not in modified and source._positive_claim_indices is not None:
            self._positive_claim_indices = source._positive_claim_indices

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
            delimiter: Caractère séparateur de colonnes (par défaut ``;``). Si l'en-tête ne le
                contient pas mais contient une virgule, la virgule est utilisée.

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
            # La base corrigée est séparée par des virgules ; l'ancienne par des points-virgules.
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
        reader = csv.DictReader(lines, delimiter=delimiter)
        if reader.fieldnames is not None:
            reader.fieldnames = [c.lstrip("\ufeff") for c in reader.fieldnames]
        header = reader.fieldnames
        if header is None:
            raise EmptyDatasetError(f"{source}: no header row")
        absent = [c for c in REQUIRED_COLUMNS if c not in header]
        if absent:
            raise DataQualityError(f"{source}: missing required columns {absent}")

        records: list[PolicyRecord] = []
        seen: dict[int, int] = {}
        for row in reader:
            line = reader.line_num
            if None in row or any(v is None for v in row.values()):
                raise DataQualityError(f"{source}:{line}: expected {len(header)} fields")
            try:
                rec = PolicyRecord.from_csv_row(row)
            except DataQualityError as exc:
                raise type(exc)(f"{source}:{line}: {exc}") from exc
            first = seen.setdefault(rec.policy_id, line)
            if first != line:
                raise DataQualityError(f"{source}:{line}: duplicate policy id {rec.policy_id} (first at line {first})")
            records.append(rec)
        if not records:
            raise EmptyDatasetError(f"{source}: no data rows")
        return cls._from_trusted(records)

    def add(self, record: PolicyRecord) -> None:
        """Ajoute une police à la fin du jeu de données.

        Args:
            record: Police à ajouter.

        Raises:
            TypeError: Si record n'est pas un PolicyRecord.
            DataQualityError: Si l'identifiant existe déjà.
        """
        self.extend((record,))

    def extend(self, records: Iterable[PolicyRecord]) -> None:
        """Ajoute plusieurs polices au jeu de données.

        Args:
            records: Polices à ajouter.

        Raises:
            TypeError: Si un élément n'est pas un PolicyRecord.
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
        """Renvoie une copie indépendante du jeu de données."""
        ds = PolicyDataset._from_trusted(list(self._records), id_set=self._id_set, check_rep=False)
        ds._positive_claim_indices = self._positive_claim_indices
        ds._col_cache = dict(self._col_cache)
        ds._overridden_cols = self._overridden_cols
        return ds

    def _with_col_overrides(self, overrides: Mapping[str, np.ndarray]) -> "PolicyDataset":
        """Copie légère remplaçant uniquement des colonnes en cache pour la prédiction par lots."""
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
        """Sépare le jeu de données en deux sous-ensembles ``(train, game)``."""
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
        """Renvoie une copie dont toutes les polices ont l'exposition ``value`` (par défaut 1 an).

        Sert à prédire la fréquence annuelle ``lambda(x_i)`` d'un modèle de fréquence. Les
        indicateurs d'origine mis en cache (``flg_*``) sont conservés.

        Args:
            value: Exposition commune, dans ``(0, EXPOSURE_UPPER_BOUND]``.

        Returns:
            Nouveau PolicyDataset.

        Raises:
            ValueError: Si ``value`` est hors de ``(0, EXPOSURE_UPPER_BOUND]``.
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
        """Renvoie une copie dont toutes les polices portent l'exercice ``year``.

        Sert à tarifer un portefeuille futur sur un exercice de référence. Les indicateurs
        d'origine mis en cache (``flg_*``) sont conservés.

        Args:
            year: Exercice commun.

        Returns:
            Nouveau PolicyDataset.

        Raises:
            ValueError: Si ``year`` n'est pas un entier compris entre 1900 et 2100.
        """
        if isinstance(year, bool) or not isinstance(year, int) or not (1900 <= year <= 2100):
            raise ValueError(f"year must be an int in [1900, 2100], got {year!r}")
        records = [r._clone_trusted(admi_risk_year=year) for r in self._records]
        result = PolicyDataset._from_trusted(records, id_set=self._id_set, check_rep=False)
        result._propagate_unchanged_from(self, _RISK_YEAR_MODIFIED)
        result._col_cache["admi_risk_year"] = _freeze(np.full(len(records), year, dtype=np.int64))
        return result

    def for_peril(self, peril: _Peril) -> "PolicyDataset":
        """Renvoie une vue dont ``claim_number`` et ``claim_amount`` portent sur le péril demandé.

        La vue partage les polices du jeu d'origine ; seules les deux colonnes de sinistres du
        péril actif sont remplacées. Les filtres (``filter_positive_claims``), découpages,
        transformateurs et analyses appliqués à la vue portent donc sur ce péril. Les colonnes
        ``claim_number_md`` / ``claim_number_bi`` (et montants) restent disponibles dans toute vue.
        La vue est perdue si le jeu est ensuite modifié par ``add`` ou ``extend``.

        Args:
            peril: ``"md"`` (RC dommages matériels) ou ``"bi"`` (RC dommages corporels).

        Returns:
            Nouveau PolicyDataset.

        Raises:
            ValueError: Si ``peril`` n'est ni ``"md"`` ni ``"bi"``.
        """
        if peril not in _PERILS:
            raise ValueError(f"peril must be one of {_PERILS}, got {peril!r}")
        overrides = {
            "claim_number": self.column_array(f"claim_number_{peril}"),
            "claim_amount": self.column_array(f"claim_amount_{peril}"),
        }
        ds = self._with_col_overrides(overrides)
        ds._positive_claim_indices = None  # recalculé sur le péril actif
        return ds

    def filter_positive_claims(self) -> "PolicyDataset":
        """Renvoie le sous-ensemble des polices ayant au moins un sinistre (nb_sinistres >= 1) du péril actif.

        Les indicateurs d'origine mis en cache (``flg_missing_ycf``, ``flg_driv_m_age``,
        ``flg_veh_age``) sont découpés et propagés vers le nouveau jeu de données.
        """
        idx = self._get_positive_claim_indices()
        idx_list = idx.tolist()
        ds = PolicyDataset._from_trusted([self._records[i] for i in idx_list], check_rep=False)
        _slice_cached_columns(self, ds, idx_list)
        return ds

    def subset_by_indices(self, indices: Sequence[int]) -> "PolicyDataset":
        """Extrait un sous-ensemble de polices selon les indices demandés.

        Args:
            indices: Séquence d'indices entiers uniques.

        Returns:
            Nouveau PolicyDataset contenant les polices sélectionnées.

        Raises:
            TypeError: Si les indices ne sont pas des entiers.
            IndexError: Si un indice est hors bornes.
            ValueError: Si des indices sont dupliqués.
        """
        if isinstance(indices, np.ndarray):
            if indices.dtype.kind not in "iu":
                raise TypeError(f"indices must be integers, got dtype {indices.dtype}")
            idx_list = indices.ravel().tolist()
        else:
            idx_list = []
            for i in indices:
                if isinstance(i, (bool, np.bool_)):
                    raise TypeError("boolean indices are not supported")
                idx_list.append(operator.index(i))
        n = len(self._records)
        bad = [i for i in idx_list if not 0 <= i < n]
        if bad:
            raise IndexError(f"indices out of range [0, {n}): {bad[:5]}")
        if len(set(idx_list)) != len(idx_list):
            raise ValueError("indices must be unique")
        ds = PolicyDataset._from_trusted([self._records[i] for i in idx_list], check_rep=False)
        _slice_cached_columns(self, ds, idx_list)
        return ds

    def size(self) -> int:
        """Renvoie le nombre de polices dans le jeu de données."""
        return len(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[PolicyRecord]:
        """Parcourt les polices dans l'ordre."""
        expected = self._mod_count
        for r in self._records:
            if self._mod_count != expected:
                raise RuntimeError("PolicyDataset mutated during iteration")
            yield r

    def __getitem__(self, index: int) -> PolicyRecord:
        """Renvoie la police située à la position ``index``."""
        return self._records[operator.index(index)]

    def __contains__(self, policy_id: object) -> bool:
        """Renvoie True si l'identifiant ``policy_id`` est présent dans le jeu de données."""
        return policy_id in self._id_set

    def __repr__(self) -> str:
        n_train = sum(1 for r in self._records if r.purpose == "train")
        return f"PolicyDataset(n={len(self)}, train={n_train}, game={len(self) - n_train})"

    @staticmethod
    def available_columns() -> tuple[str, ...]:
        """Renvoie les noms de colonnes disponibles pour ``column_array``."""
        return tuple(_COLUMNS)

    def column_array(self, col_name: str) -> np.ndarray:
        """Extrait la colonne ``col_name`` sous forme de tableau NumPy en lecture seule.

        Args:
            col_name: Nom de la colonne souhaitée.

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

    def positive_claim_indices(self) -> np.ndarray:
        """Renvoie les indices des polices ayant au moins un sinistre (nb_sinistres >= 1) du péril actif."""
        return _readonly_view(self._get_positive_claim_indices())

    def degenerate_columns(self) -> frozenset[str]:
        """Identifie les variables explicatives dégénérées (toutes à 0, NA ou constantes)."""
        if len(self._records) == 0:
            return frozenset(_EXPLANATORY_FEATURES)
        deg: set[str] = set()
        for col in _EXPLANATORY_FEATURES:
            arr = self.column_array(col)
            if arr.dtype.kind == "U":
                tokens = {str(v).strip() for v in arr.tolist()}
                if tokens <= {"", "NA", "0", "False"}:
                    deg.add(col)
            else:
                f_arr = arr.astype(np.float64)
                nan_mask = np.isnan(f_arr)
                valid = f_arr[~nan_mask]
                if valid.size == 0 or bool(np.all(valid == 0.0)):
                    deg.add(col)
                elif (valid.size >= 2 or not nan_mask.any()) and float(np.ptp(valid)) == 0.0:
                    deg.add(col)
        return frozenset(deg)

    def _build_column(self, extractor: Callable[[PolicyRecord], Any], kind: _Kind) -> np.ndarray:
        n = len(self._records)
        if kind == "str":
            return np.array([extractor(r) for r in self._records], dtype=np.str_)
        dtype = np.int64 if kind == "int" else np.float64
        return np.fromiter((extractor(r) for r in self._records), dtype=dtype, count=n)

    def _get_positive_claim_indices(self) -> np.ndarray:
        if self._positive_claim_indices is None:
            # Lu sur la colonne du péril actif (NaN >= 1 vaut False pour les polices game)
            counts = self.column_array("claim_number")
            self._positive_claim_indices = _freeze(np.flatnonzero(counts >= 1.0).astype(np.int64))
        return self._positive_claim_indices

    def _invalidate_caches(self) -> None:
        self._positive_claim_indices = None
        self._col_cache = {}
        self._overridden_cols = frozenset()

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
        self._overridden_cols = overridden_cols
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
