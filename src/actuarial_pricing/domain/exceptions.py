"""Exceptions personnalisées et énumérations partagées du projet."""

from __future__ import annotations

from enum import Enum

__all__ = [
    "CollinearityWarningError",
    "DataQualityError",
    "EmptyDatasetError",
    "ModelingPhase",
    "UnfittedModelError",
]


class DataQualityError(Exception):
    """Erreur levée lorsqu'une donnée brute est invalide ou incohérente."""


class UnfittedModelError(Exception):
    """Erreur levée lorsqu'on utilise un modèle ou transformateur avant son entraînement."""


class CollinearityWarningError(Exception):
    """Erreur levée lorsque la matrice de régression présente une forte colinéarité."""


class EmptyDatasetError(RuntimeError):
    """Erreur levée lorsqu'une opération reçoit un jeu de données vide."""


class ModelingPhase(Enum):
    """Phases successives de construction du tarif actuariel."""

    PHASE_1_DRIVER_VEHICLE = 1
    PHASE_2_CONTRACT_HISTORY = 2
    PHASE_3_GEOGRAPHIC = 3
