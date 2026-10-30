"""Rend le dossier ``src`` importable lors de l'exécution de ``pytest`` depuis la racine du projet."""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
