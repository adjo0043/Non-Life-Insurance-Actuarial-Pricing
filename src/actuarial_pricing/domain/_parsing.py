"""Fonctions utilitaires pour lire et nettoyer les valeurs brutes du fichier CSV.

Ce module gère les valeurs manquantes ("NA") et répare les nombres décimaux qui ont
été altérés par des points de séparation de milliers lors de l'export du fichier CSV
(par exemple "10.020.533.881" pour une exposition de 1.0020533881).
"""

from __future__ import annotations

import math
from typing import Optional

from .exceptions import DataQualityError

__all__ = [
    "NA_TOKENS",
    "is_na",
    "no_dots",
    "parse_exposure",
    "parse_float",
    "parse_int",
    "parse_latitude",
    "parse_longitude",
    "parse_optional_flag",
    "parse_optional_int",
    "parse_postcode_2digits",
    "parse_str",
    "reduce_to",
    "to_num",
]

NA_TOKENS: frozenset[str] = frozenset({"", "NA", "NaN", "NULL", "N/A", "nan", "null"})


def is_na(raw: Optional[str]) -> bool:
    """Renvoie True si la chaîne est None ou représente une valeur manquante."""
    return raw is None or raw.strip() in NA_TOKENS


def to_num(val: Optional[str]) -> Optional[float]:
    """Convertit une chaîne en nombre flottant ou renvoie None si elle est manquante ou invalide.

    Args:
        val: Chaîne de caractères brute lue dans le CSV.

    Returns:
        Le flottant correspondant, ou None si la chaîne vaut "", "NA", "NaN", "NULL"
        ou contient plusieurs points (ex. "444.860.264").
    """
    if val is None:
        return None
    token = val.strip()
    if token in ("", "NA", "NaN", "NULL") or token in NA_TOKENS:
        return None
    try:
        res = float(token)
    except ValueError:
        return None
    return res if math.isfinite(res) else None


def no_dots(val: Optional[str]) -> Optional[float]:
    """Supprime tous les points d'une chaîne puis la convertit en nombre flottant.

    Args:
        val: Chaîne de caractères brute.

    Returns:
        Le flottant obtenu après suppression des points, ou None si la conversion échoue.
    """
    if val is None:
        return None
    return to_num(val.replace(".", ""))


def reduce_to(val: Optional[str], limit: float) -> Optional[float]:
    """Ramène un nombre altéré par des points sous une borne supérieure plausible.

    Après suppression des points via ``no_dots``, divise la valeur par la plus petite
    puissance de 10 permettant d'obtenir un résultat inférieur ou égal à ``limit``.

    Args:
        val: Chaîne numérique brute (potentiellement corrompue par plusieurs points).
        limit: Valeur maximale plausible (ex. 2.0 pour l'exposition, 6.0 pour la longitude).

    Returns:
        Le nombre flottant corrigé, ou None si la chaîne ne contient pas de nombre valide.
    """
    y = no_dots(val)
    if y is None or y <= 0:
        return y
    exp = max(math.ceil(math.log10(y / limit)), 0)
    return y / (10**exp)


def parse_exposure(raw: Optional[str], field: str = "admi_risk_exposure") -> float:
    """Lit et répare la durée d'exposition ``admi_risk_exposure``.

    Tente d'abord une lecture directe avec ``to_num``. Si la chaîne contient plusieurs
    points de milliers (``to_num`` renvoie None), applique ``reduce_to(raw, limit=2.0)``.

    Args:
        raw: Valeur texte brute de l'exposition.
        field: Nom de la colonne pour les messages d'erreur.

    Returns:
        Durée d'exposition en années-police.

    Raises:
        DataQualityError: Si la valeur est manquante ou impossible à convertir.
    """
    if is_na(raw):
        raise DataQualityError(f"{field}: mandatory number is missing ({raw!r})")
    assert raw is not None
    exp_val = to_num(raw)
    if exp_val is None:
        exp_val = reduce_to(raw, limit=2.0)
    if exp_val is None or exp_val <= 0.0:
        raise DataQualityError(f"{field}: invalid exposure value ({raw!r})")
    return exp_val


def parse_longitude(raw: Optional[str]) -> Optional[float]:
    """Lit une longitude belge et la répare avec ``reduce_to(raw, 6.0)`` si nécessaire."""
    if is_na(raw):
        return None
    val = to_num(raw)
    return val if val is not None else reduce_to(raw, 6.0)


def parse_latitude(raw: Optional[str]) -> Optional[float]:
    """Lit une latitude belge et la répare avec ``reduce_to(raw, 52.0)`` si nécessaire."""
    if is_na(raw):
        return None
    val = to_num(raw)
    return val if val is not None else reduce_to(raw, 52.0)


def parse_int(raw: Optional[str], field: str) -> int:
    """Convertit une chaîne obligatoire en entier via ``to_num``.

    Args:
        raw: Valeur texte brute.
        field: Nom de la colonne pour le message d'erreur.

    Returns:
        L'entier lu.

    Raises:
        DataQualityError: Si la valeur est manquante ou ne représente pas un entier.
    """
    if is_na(raw):
        raise DataQualityError(f"{field}: mandatory integer is missing ({raw!r})")
    num = to_num(raw)
    if num is None or not num.is_integer():
        raise DataQualityError(f"{field}: not an integer ({raw!r})")
    return int(num)


def parse_optional_int(raw: Optional[str], field: str) -> Optional[int]:
    """Convertit une chaîne en entier ou renvoie None si la valeur est manquante."""
    return None if is_na(raw) else parse_int(raw, field)


def parse_optional_flag(raw: Optional[str], field: str) -> Optional[bool]:
    """Convertit un indicateur ("1", "0" ou "NA") en booléen ou None via ``to_num``."""
    if is_na(raw):
        return None
    num = to_num(raw)
    if num == 1.0:
        return True
    if num == 0.0:
        return False
    raise DataQualityError(f"{field}: expected '0', '1' or 'NA' ({raw!r})")


def parse_float(
    raw: Optional[str],
    field: str,
    *,
    limit: Optional[float] = None,
) -> float:
    """Convertit une chaîne obligatoire en flottant via ``to_num`` (et ``reduce_to`` si besoin).

    Args:
        raw: Valeur texte brute.
        field: Nom de la colonne.
        limit: Plafond optionnel utilisé par ``reduce_to`` si la chaîne contient plusieurs points.

    Returns:
        Nombre flottant validé.

    Raises:
        DataQualityError: Si la valeur est manquante ou invalide.
    """
    if is_na(raw):
        raise DataQualityError(f"{field}: mandatory number is missing ({raw!r})")
    val = to_num(raw)
    if val is None and limit is not None:
        val = reduce_to(raw, limit=limit)
    if val is None:
        raise DataQualityError(f"{field}: not a valid number ({raw!r})")
    return val


def parse_str(raw: Optional[str], field: str) -> str:
    """Lit une chaîne de caractères obligatoire en supprimant les espaces aux extrémités."""
    if raw is None or not raw.strip():
        raise DataQualityError(f"{field}: mandatory string is missing ({raw!r})")
    return raw.strip()


def parse_postcode_2digits(raw: Optional[str], field: str = "geo_postcode_2digits") -> int:
    """Lit un code postal belge et garde les 2 premiers chiffres s'il est >= 1000."""
    val = parse_int(raw, field)
    norm = val // 100 if val >= 1000 else val
    if not (10 <= norm <= 99):
        raise DataQualityError(f"{field}: normalised postcode {norm!r} (from {raw!r}) not in [10, 99]")
    return norm
