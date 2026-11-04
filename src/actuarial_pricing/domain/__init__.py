"""Structures de données métier pour la tarification en assurance auto RC belge."""

from ._parsing import no_dots, reduce_to, to_num
from .dataset import PolicyDataset
from .exceptions import (
    CollinearityWarningError,
    DataQualityError,
    EmptyDatasetError,
    ModelingPhase,
    UnfittedModelError,
)
from .policy import (
    DEFAULT_CORRUPTED_AMOUNT_CAP,
    EXPOSURE_UPPER_BOUND,
    REQUIRED_COLUMNS,
    PolicyRecord,
    Purpose,
)
from .primitives import (
    DRIVER_AGE_CAPPING_BOUNDS,
    POSTCODE_2DIGITS_RANGE,
    VEHICLE_AGE_CAP,
    ClaimOutcome,
    DriverProfile,
    VehicleSpec,
    normalize_postcode_2digits,
)

__all__ = [
    # exceptions
    "CollinearityWarningError",
    "DataQualityError",
    "EmptyDatasetError",
    "UnfittedModelError",
    # phases de modélisation
    "ModelingPhase",
    # structures de données d'une police
    "ClaimOutcome",
    "DriverProfile",
    "PolicyRecord",
    "VehicleSpec",
    # jeu de données
    "PolicyDataset",
    # constantes et utilitaires de nettoyage
    "DEFAULT_CORRUPTED_AMOUNT_CAP",
    "DRIVER_AGE_CAPPING_BOUNDS",
    "EXPOSURE_UPPER_BOUND",
    "POSTCODE_2DIGITS_RANGE",
    "Purpose",
    "REQUIRED_COLUMNS",
    "VEHICLE_AGE_CAP",
    "no_dots",
    "normalize_postcode_2digits",
    "reduce_to",
    "to_num",
]
