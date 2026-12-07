"""Classes de base décrivant les sinistres, le véhicule et le profil conducteur."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import ClassVar, Optional

from .exceptions import DataQualityError

__all__ = [
    "ClaimOutcome",
    "DRIVER_AGE_CAPPING_BOUNDS",
    "DriverProfile",
    "POSTCODE_2DIGITS_RANGE",
    "VEHICLE_AGE_CAP",
    "VehicleSpec",
    "normalize_postcode_2digits",
]

# Zones postales belges valides à 2 chiffres.
POSTCODE_2DIGITS_RANGE: tuple[int, int] = (10, 99)
# La conduite accompagnée est autorisée dès 16 ans.
DRIVER_AGE_RANGE: tuple[int, int] = (16, 110)
# Bornes tarifaires d'écrêtement de l'âge du conducteur signalées par `flg_driv_m_age`.
DRIVER_AGE_CAPPING_BOUNDS: tuple[int, int] = (18, 80)
# Borne tarifaire supérieure de l'âge du véhicule signalée par `flg_veh_age`.
VEHICLE_AGE_CAP: int = 25

def _is_int(x: object) -> bool:
    """Vérifie que `x` est un entier et non un booléen."""
    return isinstance(x, int) and not isinstance(x, bool)

def _is_finite_real(x: object) -> bool:
    """Vérifie que `x` est un nombre réel fini et non un booléen."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

def _is_clean_str(x: object) -> bool:
    """Vérifie que `x` est une chaîne non vide sans espaces superflus aux extrémités."""
    return isinstance(x, str) and bool(x) and x == x.strip()

def normalize_postcode_2digits(val: int) -> int:
    """Normalise un code postal belge à 4 chiffres vers sa zone à 2 chiffres.

    Args:
        val: Code postal à 2 ou 4 chiffres.

    Returns:
        Zone postale à 2 chiffres comprise entre 10 et 99.

    Raises:
        DataQualityError: Si `val` n'est pas un entier ou sort de `[10, 99]`.
    """
    if not _is_int(val):
        raise DataQualityError(f"geo_postcode_2digits must be an int, got {val!r}")
    norm = val // 100 if val >= 1000 else val
    lo, hi = POSTCODE_2DIGITS_RANGE
    if not (lo <= norm <= hi):
        raise DataQualityError(f"geo_postcode_2digits={val!r} (normalised {norm}) outside [{lo}, {hi}]")
    return norm

class _ValidatedObject:
    """Classe de base vérifiant les invariants métier dès l'initialisation."""

    __slots__ = ()
    _rep_error: ClassVar[type[DataQualityError]] = DataQualityError

    def _rep_violations(self) -> list[str]:  # pragma: no cover - abstract
        """Retourne la liste des violations d'invariants de l'objet."""
        raise NotImplementedError

    def _rep_ok(self) -> bool:
        """Vérifie que toutes les règles de validation de l'objet sont respectées."""
        return not self._rep_violations()

    def __post_init__(self) -> None:
        """Valide les invariants de l'objet après construction."""
        if not self._rep_ok():
            raise self._rep_error(
                f"{type(self).__name__} validation failed: "
                + "; ".join(self._rep_violations())
            )

@dataclass(frozen=True, slots=True)
class ClaimOutcome(_ValidatedObject):
    """Sinistralité observée sur une police (nombre et coût total des sinistres).

    Args:
        claim_number: Nombre de sinistres observés (entier `>= 0`).
        claim_amount: Coût total des sinistres en euros (flottant `>= 0.0`, nul si `claim_number == 0`).
    """

    claim_number: int
    claim_amount: float

    def __post_init__(self) -> None:
        """Convertit un montant entier en flottant puis valide l'objet."""
        if _is_int(self.claim_amount):
            object.__setattr__(self, "claim_amount", float(self.claim_amount))
        _ValidatedObject.__post_init__(self)

    def _rep_violations(self) -> list[str]:
        """Retourne les violations d'invariants de la sinistralité."""
        v: list[str] = []
        nb_ok = _is_int(self.claim_number) and self.claim_number >= 0
        amt_ok = isinstance(self.claim_amount, float) and math.isfinite(self.claim_amount) and self.claim_amount >= 0.0
        if not nb_ok:
            v.append(f"claim_number={self.claim_number!r} is not an int >= 0")
        if not amt_ok:
            v.append(f"claim_amount={self.claim_amount!r} is not a finite float >= 0")
        if nb_ok and amt_ok and self.claim_number == 0 and self.claim_amount != 0.0:
            v.append(f"claim_number=0 but claim_amount={self.claim_amount!r} != 0")
        return v

    @property
    def has_claim(self) -> bool:
        """Indique si au moins un sinistre est survenu."""
        return self.claim_number > 0

    @property
    def average_severity(self) -> Optional[float]:
        """Coût moyen par sinistre, ou `None` en l'absence de sinistre."""
        return None if self.claim_number == 0 else self.claim_amount / self.claim_number

    def cap_and_floor(
        self,
        floor: float = 0.0,
        cap: float = math.inf,
    ) -> "ClaimOutcome":
        """Borne le coût moyen par sinistre dans l'intervalle `[floor, cap]`.

        Args:
            floor: Borne inférieure par sinistre (`>= 0`).
            cap: Plafond par sinistre (`>= floor`).

        Returns:
            Nouvelle instance de `ClaimOutcome` avec le montant écrêté.

        Raises:
            ValueError: Si les bornes fournies sont invalides.
        """
        for name, x in (("floor", floor), ("cap", cap)):
            if not isinstance(x, (int, float)) or isinstance(x, bool) or math.isnan(x):
                raise ValueError(f"{name} must be a real number, got {x!r}")
        if not (0.0 <= floor <= cap) or math.isinf(floor):
            raise ValueError(f"require 0 <= floor <= cap; got floor={floor}, cap={cap}")

        if self.claim_number == 0:
            new_amt = 0.0
        else:
            new_amt = self.claim_number * min(max(self.claim_amount / self.claim_number, float(floor)), float(cap))

        return ClaimOutcome(
            claim_number=self.claim_number,
            claim_amount=new_amt,
        )

@dataclass(frozen=True, slots=True)
class VehicleSpec(_ValidatedObject):
    """Caractéristiques techniques et d'usage du véhicule assuré.

    Args:
        veh_age: Âge du véhicule en années (`>= 0`).
        veh_power: Puissance du véhicule en kW (`>= 0`).
        veh_value: Valeur catalogue du véhicule en euros (`> 0`).
        veh_weight: Poids du véhicule en kg (`>= 0`).
        veh_seats: Nombre de places assises (`>= 1`).
        veh_fuel: Type de carburant.
        veh_make: Marque du véhicule.
        veh_type: Type de carrosserie.
        veh_use: Type d'usage (personnel, professionnel, etc.).
        veh_years_claim_free: Nombre d'années sans sinistre, ou `None` si manquant.
    """

    veh_age: int
    veh_power: float
    veh_value: float
    veh_weight: float
    veh_seats: int
    veh_fuel: str
    veh_make: str
    veh_type: str
    veh_use: str
    veh_years_claim_free: Optional[int] = None

    def __post_init__(self) -> None:
        """Convertit les attributs numériques entiers en flottants puis valide l'objet."""
        for name in ("veh_power", "veh_value", "veh_weight"):
            val = getattr(self, name)
            if _is_int(val):
                object.__setattr__(self, name, float(val))
        _ValidatedObject.__post_init__(self)

    def _rep_violations(self) -> list[str]:
        """Retourne les violations d'invariants des caractéristiques du véhicule."""
        v: list[str] = []
        if not (_is_int(self.veh_age) and self.veh_age >= 0):
            v.append(f"veh_age={self.veh_age!r} is not an int >= 0")
        for name in ("veh_power", "veh_weight"):
            x = getattr(self, name)
            if not (isinstance(x, float) and math.isfinite(x) and x >= 0.0):
                v.append(f"{name}={x!r} is not a finite float >= 0")
        if not (_is_int(self.veh_seats) and self.veh_seats >= 1):
            v.append(f"veh_seats={self.veh_seats!r} is not an int >= 1")
        if not (isinstance(self.veh_value, float) and math.isfinite(self.veh_value) and self.veh_value > 0):
            v.append(f"veh_value={self.veh_value!r} is not a finite float > 0")
        for name in ("veh_fuel", "veh_make", "veh_type", "veh_use"):
            if not _is_clean_str(getattr(self, name)):
                v.append(f"{name}={getattr(self, name)!r} is not a non-empty stripped str")
        ycf = self.veh_years_claim_free
        if ycf is not None and not (_is_int(ycf) and ycf >= 0):
            v.append(f"veh_years_claim_free={ycf!r} is neither None nor an int >= 0")
        return v

    @property
    def has_claim_free_history(self) -> bool:
        """Indique si le nombre d'années sans sinistre est renseigné."""
        return self.veh_years_claim_free is not None

@dataclass(frozen=True, slots=True)
class DriverProfile(_ValidatedObject):
    """Profil des conducteurs déclarés sur le contrat.

    Args:
        driv_m_age: Âge du conducteur principal.
        driv_y_age: Âge du jeune conducteur additionnel (`None` si aucun).
        driv_y_add_flg: Indicateur de présence d'un jeune conducteur (`True`, `False` ou `None`).
    """

    driv_m_age: int
    driv_y_age: Optional[int] = None
    driv_y_add_flg: Optional[bool] = None

    def _rep_violations(self) -> list[str]:
        """Retourne les violations d'invariants du profil conducteur."""
        v: list[str] = []
        lo, hi = DRIVER_AGE_RANGE
        if not (_is_int(self.driv_m_age) and lo <= self.driv_m_age <= hi):
            v.append(f"driv_m_age={self.driv_m_age!r} not an int in [{lo}, {hi}]")
        if self.driv_y_age is not None and not (_is_int(self.driv_y_age) and lo <= self.driv_y_age <= hi):
            v.append(f"driv_y_age={self.driv_y_age!r} neither None nor an int in [{lo}, {hi}]")
        if self.driv_y_add_flg is not None and not isinstance(self.driv_y_add_flg, bool):
            v.append(f"driv_y_add_flg={self.driv_y_add_flg!r} is neither None nor a bool")
        if (self.driv_y_age is not None) != (self.driv_y_add_flg is True):
            v.append(
                f"driv_y_age={self.driv_y_age!r} inconsistent with driv_y_add_flg={self.driv_y_add_flg!r}"
            )
        return v

    @property
    def youngest_age(self) -> int:
        """Âge du conducteur le plus jeune déclaré sur la police."""
        if self.driv_y_age is None:
            return self.driv_m_age
        return min(self.driv_m_age, self.driv_y_age)

    def with_capped_age(self, min_age: int = 18, max_age: int = 80) -> "DriverProfile":
        """Plafonne les âges déclarés dans l'intervalle `[min_age, max_age]`.

        Args:
            min_age: Âge minimum autorisé.
            max_age: Âge maximum autorisé.

        Returns:
            Nouvelle instance de `DriverProfile` avec les âges plafonnés.

        Raises:
            ValueError: Si les bornes ne sont pas des entiers vérifiant `min_age <= max_age`.
            DataQualityError: Si les bornes sortent de la plage globale autorisée.
        """
        if not (_is_int(min_age) and _is_int(max_age)) or min_age > max_age:
            raise ValueError(f"require int min_age <= max_age, got [{min_age!r}, {max_age!r}]")

        def clip(age: int) -> int:
            """Borne un âge dans l'intervalle `[min_age, max_age]`."""
            return min(max(age, min_age), max_age)

        return dataclasses.replace(
            self,
            driv_m_age=clip(self.driv_m_age),
            driv_y_age=None if self.driv_y_age is None else clip(self.driv_y_age),
        )
