"""Fonctions utilitaires pour lire et nettoyer les valeurs brutes du fichier CSV.

Ce module gère les valeurs manquantes et répare les nombres décimaux altérés par des
points de séparation de milliers lors de l'export CSV (``to_num``, ``no_dots``,
``reduce_to`` et ``parse_amount``).
"""

from __future__ import annotations

import math
from typing import Final, Optional

from .exceptions import DataQualityError

__all__ = [
    "AMOUNT_EXPORT_DECIMALS",
    "NA_TOKENS",
    "is_na",
    "no_dots",
    "parse_amount",
    "parse_exposure",
    "parse_float",
    "parse_int",
    "parse_optional_flag",
    "parse_optional_int",
    "parse_postcode_2digits",
    "parse_str",
    "reduce_to",
    "to_num",
]

NA_TOKENS: Final[frozenset[str]] = frozenset({"", "NA", "NaN", "NULL", "N/A", "nan", "null"})

# Format d'export observé sur les 16 montants MD corrompus : la chaîne sans points
# compte exactement (chiffres de la partie entière + 12 décimales). Exemple :
# "6.803.009.999.999.990" -> 6803009999999990 / 10**12 = 6803.00999999999 -> 6803.01 €.
AMOUNT_EXPORT_DECIMALS: Final[int] = 12
_MAX_AMOUNT_INTEGER_DIGITS: Final[int] = 6


def is_na(raw: Optional[str]) -> bool:
    """Renvoie True si la chaîne est None ou représente une valeur manquante."""
    return raw is None or raw.strip() in NA_TOKENS


def to_num(val: Optional[str]) -> Optional[float]:
    """Convertit une chaîne en flottant (équivalent de ``as.numeric`` en R).

    Args:
        val: Chaîne de caractères brute lue dans le CSV.

    Returns:
        Le flottant correspondant, ou None si la chaîne est manquante, non numérique,
        non finie ou contient plusieurs points (ex. ``"444.860.264"``).
    """
    if is_na(val):
        return None
    assert val is not None
    try:
        res = float(val.strip())
    except ValueError:
        return None
    return res if math.isfinite(res) else None


def no_dots(val: Optional[str]) -> Optional[float]:
    """Supprime tous les points d'une chaîne puis la convertit en flottant.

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
    puissance de 10 permettant d'obtenir un résultat inférieur ou égal à ``limit``
    (transposition exacte de ``reduce_to`` du script R).

    Args:
        val: Chaîne numérique brute (potentiellement corrompue par plusieurs points).
        limit: Valeur maximale plausible (> 0), ex. 2.0 pour l'exposition.

    Returns:
        Le nombre ramené sous la borne (0.0 si la chaîne vaut zéro), ou None si la chaîne ne contient
        pas de nombre valide.

    Raises:
        ValueError: Si ``limit <= 0``.
        DataQualityError: Si la valeur lue est négative (R renverrait NaN).
    """
    if not (math.isfinite(limit) and limit > 0.0):
        raise ValueError(f"limit must be a finite float > 0, got {limit!r}")
    y = no_dots(val)
    if y is None:
        return None
    if y < 0.0:
        raise DataQualityError(f"reduce_to: negative value cannot be rescaled ({val!r})")
    if y == 0.0:
        return 0.0
    exp = max(math.ceil(math.log10(y / limit)), 0)
    return y / (10**exp)


def parse_exposure(raw: Optional[str], field: str = "admi_risk_exposure") -> float:
    """Lit et répare la durée d'exposition ``admi_risk_exposure``.

    Tente d'abord ``to_num`` ; si la chaîne contient plusieurs points, applique
    ``reduce_to(raw, limit=2.0)`` comme le script R.

    Args:
        raw: Valeur texte brute de l'exposition.
        field: Nom de la colonne pour les messages d'erreur.

    Returns:
        Durée d'exposition en années-police (> 0).

    Raises:
        DataQualityError: Si la valeur est manquante, impossible à convertir ou non positive.
    """
    if is_na(raw):
        raise DataQualityError(f"{field}: mandatory number is missing ({raw!r})")
    exp_val = to_num(raw)
    if exp_val is None:
        exp_val = reduce_to(raw, limit=2.0)
    if exp_val is None or exp_val <= 0.0:
        raise DataQualityError(f"{field}: invalid exposure value ({raw!r})")
    return exp_val


def parse_amount(
    raw: Optional[str],
    field: str,
    *,
    repair_export: bool = True,
) -> Optional[float]:
    """Lit un montant de sinistre et répare, si demandé, l'export à 12 décimales fixes.

    Args:
        raw: Valeur texte brute du montant.
        field: Nom de la colonne pour les messages d'erreur.
        repair_export: Si False, renvoie None lorsqu'une chaîne contient plusieurs points.

    Returns:
        Montant en euros (>= 0.0), ou None si la valeur est manquante.

    Raises:
        DataQualityError: Si la chaîne est négative, non numérique ou de format invalide.
    """
    if is_na(raw):
        return None
    assert raw is not None
    val = to_num(raw)
    if val is not None:
        if val < 0.0:
            raise DataQualityError(f"{field}: negative claim amount ({raw!r})")
        return val
    digits = raw.strip().replace(".", "")
    if not digits.isdigit():
        raise DataQualityError(f"{field}: not a valid amount ({raw!r})")
    if not repair_export:
        return None
    n_int = len(digits) - AMOUNT_EXPORT_DECIMALS
    if not (1 <= n_int <= _MAX_AMOUNT_INTEGER_DIGITS):
        raise DataQualityError(
            f"{field}: corrupted amount does not match the {AMOUNT_EXPORT_DECIMALS}-decimal "
            f"export format ({raw!r})"
        )
    return round(int(digits) / 10**AMOUNT_EXPORT_DECIMALS, 2)


def parse_int(raw: Optional[str], field: str) -> int:
    """Convertit une chaîne obligatoire en entier via ``to_num``.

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

    Ne pas utiliser pour les montants de sinistres : voir ``parse_amount``.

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
