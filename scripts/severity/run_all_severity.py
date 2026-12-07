"""Exécute la chaîne complète de modélisation de la sévérité (EVT, GLM, GAM et comparaison) sur MD et BI."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PERILS: tuple[str, ...] = ("md", "bi")
SCRIPTS_DIR = Path(__file__).resolve().parent

def _run_step(script_name: str, args: list[str]) -> None:
    """Lance un script d'étape dans un sous-processus et affiche sa durée d'exécution."""
    cmd = [sys.executable, str(SCRIPTS_DIR / script_name), *args]
    print(f"\n{'=' * 78}\n[LANCEMENT] {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[OK] {script_name} terminé en {time.time() - t0:.1f} s.", flush=True)

def main() -> None:
    """Analyse les arguments CLI et orchestre l'exécution séquentielle des étapes de sévérité."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs", help="Dossier racine des sorties")
    parser.add_argument("--perils", nargs="+", choices=PERILS, default=list(PERILS))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    root = Path(args.outdir)
    root.mkdir(parents=True, exist_ok=True)
    plot_flag = ["--no-plots"] if args.no_plots else []

    _run_step("run_severity_threshold.py", ["-i", args.input, "-o", str(root / "severite_seuil"), "--perils", *args.perils])
    _run_step("run_severity_glm.py", ["-i", args.input, "-o", str(root / "severite_glm"), "--perils", *args.perils, *plot_flag])
    _run_step("run_severity_gam.py", ["-i", args.input, "-o", str(root / "severite_gam"), "--perils", *args.perils, *plot_flag])
    _run_step("compare_severity_models.py", ["-i", args.input, "-o", str(root / "severite_comparaison"), "--perils", *args.perils, *plot_flag])
    print(f"\n[TERMINÉ] Pipeline complet de sévérité écrit sous {root}")

if __name__ == "__main__":
    main()
