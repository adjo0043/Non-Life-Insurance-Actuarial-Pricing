"""Données partagées par les tests : portefeuille train préparé par la chaîne standard."""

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
    """Échantillons train et game du portefeuille complet."""
    if not DATA.exists():
        pytest.skip(f"{DATA} introuvable")
    return PolicyDataset.from_csv_file(str(DATA)).split_by_purpose()


@pytest.fixture(scope="session")
def standard_transformers():
    """Fabrique de la chaîne de prétraitement standard des scripts de fréquence."""
    from _common import _transformers

    return _transformers


@pytest.fixture(scope="session")
def prepared_md(portfolio, standard_transformers):
    """Train et game MD préparés par la chaîne standard ajustée sur train."""
    from _common import apply_transformers

    return apply_transformers(standard_transformers(), portfolio[0], portfolio[1])
