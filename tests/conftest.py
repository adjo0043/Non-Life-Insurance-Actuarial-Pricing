"""Rend le dossier ``src`` importable lors de l'exécution de ``pytest`` depuis la racine du projet."""

import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from actuarial_pricing.domain import PolicyDataset  # noqa: E402

_DATA_PATH = Path(__file__).resolve().parents[1] / "Data" / "sample_auto_ulb.csv"


@pytest.fixture(scope="session")
def full_dataset() -> PolicyDataset:
    """Charge la base complète une seule fois par session de tests."""
    if not _DATA_PATH.exists():
        pytest.skip("Data/sample_auto_ulb.csv non disponible")
    return PolicyDataset.from_csv_file(_DATA_PATH)
