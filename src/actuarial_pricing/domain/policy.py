"""Représentation d'une ligne de contrat issue de `Database.csv`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal, Optional, get_args

from ._parsing import (
    is_na,
    parse_amount,
    parse_exposure,
    parse_float,
    parse_int,
    parse_optional_flag,
    parse_optional_int,
    parse_postcode_2digits,
    parse_str,
)
from .exceptions import DataQualityError
from .primitives import (
    POSTCODE_2DIGITS_RANGE,
    ClaimOutcome,
    DriverProfile,
    VehicleSpec,
    _ValidatedObject,
    _is_finite_real,
    _is_int,
    normalize_postcode_2digits,
)

__all__ = [
    "EXPOSURE_UPPER_BOUND",
    "PolicyRecord",
    "Purpose",
    "REQUIRED_COLUMNS",
]

Purpose = Literal["train", "game"]
_PURPOSES: Final[tuple[str, ...]] = get_args(Purpose)

# Une année bissextile vaut 366 / 365.25 ~= 1.00205 années-police.
EXPOSURE_UPPER_BOUND: Final[float] = 1.01

# Blocs de sinistralité par péril : RC dommages matériels (MD) et RC dommages corporels (BI).
_CLAIM_COLUMNS: Final = ("claim_nb_tpl_md", "claim_amt_cut_tpl_md")
_CLAIM_COLUMNS_BI: Final = ("claim_nb_tpl_bi", "claim_amt_cut_tpl_bi")

# Colonnes lues par `PolicyRecord.from_csv_row` (les colonnes supplémentaires sont ignorées).
REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "id", "purpose", "admi_risk_year", "admi_risk_exposure", "cont_seniority",
    "veh_age", "veh_power", "veh_value", "veh_weight", "veh_seats",
    "veh_fuel", "veh_make", "veh_type", "veh_use", "veh_years_claim_free",
    "driv_m_age", "driv_y_age", "driv_y_add_flg",
    "geo_postcode_2digits",
    *_CLAIM_COLUMNS,
    *_CLAIM_COLUMNS_BI,
)  # fmt: skip

def _cell(row: Mapping[str, Optional[str]], column: str) -> Optional[str]:
    """Extrait la valeur d'une colonne obligatoire d'une ligne CSV."""
    try:
        return row[column]
    except KeyError:
        raise DataQualityError(f"missing column {column!r}") from None

@dataclass(frozen=True, slots=True)
class PolicyRecord(_ValidatedObject):
    """Enregistrement complet d'une police d'assurance sur une année de risque.

    Args:
        policy_id: Identifiant unique de la police (`> 0`).
        purpose: Échantillon d'appartenance (`"train"` ou `"game"`).
        admi_risk_year: Année de risque comprise entre 1900 et 2100.
        admi_risk_exposure: Durée d'exposition en années-police dans `(0, 1.01]`.
        cont_seniority: Ancienneté du contrat en années (`>= 0`).
        vehicle: Caractéristiques du véhicule assuré.
        driver: Profil des conducteurs déclarés.
        geo_postcode_2digits: Zone postale belge à 2 chiffres (entre 10 et 99).
        outcome: Sinistralité RC matérielle observée (`None` pour l'échantillon `"game"`).
        outcome_bi: Sinistralité RC corporelle observée (`None` pour l'échantillon `"game"`).
    """

    policy_id: int
    purpose: Purpose
    admi_risk_year: int
    admi_risk_exposure: float
    cont_seniority: int
    vehicle: VehicleSpec
    driver: DriverProfile
    geo_postcode_2digits: int
    outcome: Optional[ClaimOutcome] = None
    outcome_bi: Optional[ClaimOutcome] = None

    def __post_init__(self) -> None:
        """Normalise l'exposition et le code postal puis valide l'enregistrement."""
        if _is_int(self.admi_risk_exposure):
            object.__setattr__(self, "admi_risk_exposure", float(self.admi_risk_exposure))
        if _is_int(self.geo_postcode_2digits) and self.geo_postcode_2digits >= 1000:
            object.__setattr__(
                self,
                "geo_postcode_2digits",
                normalize_postcode_2digits(self.geo_postcode_2digits),
            )
        _ValidatedObject.__post_init__(self)

    def _rep_violations(self) -> list[str]:
        """Retourne les violations d'invariants de l'enregistrement de police."""
        v: list[str] = []
        if not (_is_int(self.policy_id) and self.policy_id > 0):
            v.append(f"policy_id={self.policy_id!r} is not an int > 0")
        if self.purpose not in _PURPOSES:
            v.append(f"purpose={self.purpose!r} not in {_PURPOSES}")
        if not (_is_int(self.admi_risk_year) and 1900 <= self.admi_risk_year <= 2100):
            v.append(f"admi_risk_year={self.admi_risk_year!r} not an int in [1900, 2100]")
        e = self.admi_risk_exposure
        if not (isinstance(e, float) and _is_finite_real(e) and 0.0 < e <= EXPOSURE_UPPER_BOUND):
            v.append(f"admi_risk_exposure={e!r} not a float in (0, {EXPOSURE_UPPER_BOUND}]")
        if not (_is_int(self.cont_seniority) and self.cont_seniority >= 0):
            v.append(f"cont_seniority={self.cont_seniority!r} is not an int >= 0")
        for name, typ in (("vehicle", VehicleSpec), ("driver", DriverProfile)):
            if not isinstance(getattr(self, name), typ):
                v.append(f"{name} is not a {typ.__name__}")
        plo, phi = POSTCODE_2DIGITS_RANGE
        if not (_is_int(self.geo_postcode_2digits) and plo <= self.geo_postcode_2digits <= phi):
            v.append(f"geo_postcode_2digits={self.geo_postcode_2digits!r} not an int in [{plo}, {phi}]")
        for name in ("outcome", "outcome_bi"):
            out = getattr(self, name)
            if out is not None and not isinstance(out, ClaimOutcome):
                v.append(f"{name} is neither None nor a ClaimOutcome")
            if self.purpose != "train" and out is not None:
                v.append(f"purpose={self.purpose!r} must not carry {name}")
        return v

    @classmethod
    def from_csv_row(cls, row: Mapping[str, Optional[str]]) -> "PolicyRecord":
        """Construit un `PolicyRecord` à partir d'une ligne brute lue par `csv.DictReader`.

        Args:
            row: Dictionnaire associant chaque nom de colonne à sa valeur texte brute.

        Returns:
            Instance validée de `PolicyRecord`.

        Raises:
            DataQualityError: En cas de colonne manquante ou de valeur invalide.
        """
        raw_id = row.get("id", "?")
        try:
            purpose = parse_str(_cell(row, "purpose"), "purpose")
            vehicle = VehicleSpec(
                veh_age=parse_int(_cell(row, "veh_age"), "veh_age"),
                veh_power=parse_float(_cell(row, "veh_power"), "veh_power", limit=1e6),
                veh_value=parse_float(_cell(row, "veh_value"), "veh_value", limit=1e8),
                veh_weight=parse_float(_cell(row, "veh_weight"), "veh_weight", limit=1e6),
                veh_seats=parse_int(_cell(row, "veh_seats"), "veh_seats"),
                veh_fuel=parse_str(_cell(row, "veh_fuel"), "veh_fuel"),
                veh_make=parse_str(_cell(row, "veh_make"), "veh_make"),
                veh_type=parse_str(_cell(row, "veh_type"), "veh_type"),
                veh_use=parse_str(_cell(row, "veh_use"), "veh_use"),
                veh_years_claim_free=parse_optional_int(
                    _cell(row, "veh_years_claim_free"), "veh_years_claim_free"
                ),
            )
            driver = DriverProfile(
                driv_m_age=parse_int(_cell(row, "driv_m_age"), "driv_m_age"),
                driv_y_age=parse_optional_int(_cell(row, "driv_y_age"), "driv_y_age"),
                driv_y_add_flg=parse_optional_flag(_cell(row, "driv_y_add_flg"), "driv_y_add_flg"),
            )
            geo_postcode_2digits = parse_postcode_2digits(_cell(row, "geo_postcode_2digits"))
            return cls(
                policy_id=parse_int(_cell(row, "id"), "id"),
                purpose=purpose,  # type: ignore[arg-type]  # validé par _rep_ok
                admi_risk_year=parse_int(_cell(row, "admi_risk_year"), "admi_risk_year"),
                admi_risk_exposure=parse_exposure(_cell(row, "admi_risk_exposure"), "admi_risk_exposure"),
                cont_seniority=parse_int(_cell(row, "cont_seniority"), "cont_seniority"),
                vehicle=vehicle,
                driver=driver,
                geo_postcode_2digits=geo_postcode_2digits,
                outcome=cls._parse_outcome(row, purpose, _CLAIM_COLUMNS),
                outcome_bi=cls._parse_outcome(row, purpose, _CLAIM_COLUMNS_BI),
            )
        except DataQualityError as exc:
            raise type(exc)(f"policy id={raw_id}: {exc}") from exc

    @staticmethod
    def _parse_outcome(
        row: Mapping[str, Optional[str]],
        purpose: str,
        columns: tuple[str, str],
    ) -> Optional[ClaimOutcome]:
        """Lit et valide le bloc de sinistralité `(nombre, montant)` d'un péril."""
        if purpose != "train":
            return None  # Sinistralité masquée sur l'échantillon game
        nb_col, amt_col = columns
        nb_raw, amt_raw = (_cell(row, c) for c in columns)
        missing = [is_na(x) for x in (nb_raw, amt_raw)]
        if all(missing):
            return None
        if any(missing):
            raise DataQualityError(
                "partially missing claim block: "
                + ", ".join(c for c, m in zip(columns, missing) if m)
            )
        return ClaimOutcome(
            claim_number=parse_int(nb_raw, nb_col),
            claim_amount=parse_amount(amt_raw, amt_col),  # type: ignore[arg-type]  # non NA ici
        )

    @property
    def has_outcome(self) -> bool:
        """Indique si la sinistralité de la police est connue."""
        return self.outcome is not None

    def claim_to_vehicle_value_ratio(self) -> Optional[float]:
        """Calcule le ratio entre le coût des sinistres et la valeur du véhicule.

        Returns:
            Le ratio `claim_amount / veh_value`, ou `None` si la sinistralité est inconnue.
        """
        if self.outcome is None:
            return None
        ratio = self.outcome.claim_amount / self.vehicle.veh_value
        assert math.isfinite(ratio)
        return ratio

    def _clone_trusted(
        self,
        *,
        admi_risk_year: Optional[int] = None,
        admi_risk_exposure: Optional[float] = None,
        vehicle: Optional[VehicleSpec] = None,
        driver: Optional[DriverProfile] = None,
    ) -> "PolicyRecord":
        """Duplique une police déjà validée en remplaçant uniquement des champs sûrs."""
        obj = object.__new__(PolicyRecord)
        object.__setattr__(obj, "policy_id", self.policy_id)
        object.__setattr__(obj, "purpose", self.purpose)
        object.__setattr__(
            obj, "admi_risk_year", self.admi_risk_year if admi_risk_year is None else admi_risk_year
        )
        object.__setattr__(
            obj,
            "admi_risk_exposure",
            self.admi_risk_exposure if admi_risk_exposure is None else admi_risk_exposure,
        )
        object.__setattr__(obj, "cont_seniority", self.cont_seniority)
        object.__setattr__(obj, "vehicle", self.vehicle if vehicle is None else vehicle)
        object.__setattr__(obj, "driver", self.driver if driver is None else driver)
        object.__setattr__(obj, "geo_postcode_2digits", self.geo_postcode_2digits)
        object.__setattr__(obj, "outcome", self.outcome)
        object.__setattr__(obj, "outcome_bi", self.outcome_bi)
        return obj
