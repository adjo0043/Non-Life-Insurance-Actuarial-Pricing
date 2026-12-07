"""Fixtures partagées pour charger et préparer le portefeuille de test."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
for _p in (_ROOT / "src", _ROOT / "scripts" / "frequency"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402

DATA = _ROOT / "Data" / "sample_auto_ulb.csv"

@pytest.fixture(scope="session")
def portfolio() -> tuple[PolicyDataset, PolicyDataset]:
    """Charge le portefeuille complet et le sépare en échantillons train et game.

    Returns:
        Couple `(train, game)` issu du fichier CSV de référence.
    """
    if not DATA.exists():
        pytest.skip(f"{DATA} introuvable")
    return PolicyDataset.from_csv_file(str(DATA)).split_by_purpose()

@pytest.fixture(scope="session")
def standard_transformers():
    """Renvoie la fabrique de la chaîne de prétraitement standard de fréquence.

    Returns:
        Fonction retournant une nouvelle liste de transformateurs configurés.
    """
    from _common import _transformers

    return _transformers

@pytest.fixture(scope="session")
def prepared_md(portfolio, standard_transformers):
    """Prépare les jeux train et game avec la chaîne standard ajustée sur train.

    Args:
        portfolio: Couple `(train, game)` brut issu de la fixture `portfolio`.
        standard_transformers: Fabrique de transformateurs issue de `standard_transformers`.

    Returns:
        Couple `(train, game)` transformé sans fuite de données.
    """
    from _common import apply_transformers

    return apply_transformers(standard_transformers(), portfolio[0], portfolio[1])
