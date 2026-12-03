"""Exécute l'ensemble des scripts de modélisation de la fréquence dans l'ordre des dépendances.

Usage :
    python scripts/frequency/run_all_frequency.py -i Data/sample_auto_ulb.csv -o outputs [--jobs 2]

Sorties : l'ensemble des sous-dossiers de fréquence dans le dossier de sortie indiqué.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

FREQ_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FREQ_DIR.parents[1]

# (script, sous-dossier de sortie, accepte --jobs). Le GLM passe en premier : les autres modèles
# relisent sa spécification et s'y comparent ; le GAM et le GLM boosté partent de cette spécification.
PIPELINE: tuple[tuple[str, str, bool], ...] = (
    ("run_frequency_glm.py", "frequence_glm", False),
    ("run_frequency_gam.py", "frequence_gam", False),
    ("run_frequency_boosted_glm.py", "frequence_boosted_glm", True),
    ("run_frequency_rf.py", "frequence_rf", False),
    ("run_frequency_gbm.py", "frequence_gbm", True),
    ("run_frequency_nn.py", "frequence_nn", True),
    ("compare_frequency_models.py", "frequence_comparaison", False),
)


def main() -> None:
    """Lance séquentiellement chaque script de fréquence avec l'interpréteur Python actif."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv", help="chemin du fichier CSV d'entrée")
    parser.add_argument("--outputs", "-o", default="outputs", help="dossier racine des sorties")
    parser.add_argument("--jobs", type=int, default=2, help="nombre de processus parallèles pour les grilles CV")
    parser.add_argument("--skip-comparison", action="store_true", help="saute l'étape finale compare_frequency_models.py")
    parser.add_argument("--continue-on-error", action="store_true", help="continue même si un script échoue")
    args = parser.parse_args()

    outputs_dir = Path(args.outputs)
    if not outputs_dir.is_absolute():
        outputs_dir = PROJECT_ROOT / outputs_dir
    outputs_dir.mkdir(parents=True, exist_ok=True)
    total_start = time.time()
    failed: list[str] = []

    active_pipeline = tuple(
        item for item in PIPELINE if not (args.skip_comparison and item[0] == "compare_frequency_models.py")
    )

    for idx, (script_name, subdir, takes_jobs) in enumerate(active_pipeline, start=1):
        script_path = FREQ_DIR / script_name
        outdir = str(outputs_dir / subdir)
        cmd = [sys.executable, str(script_path), "-i", args.input, "-o", outdir]
        if takes_jobs:
            cmd.extend(["--jobs", str(args.jobs)])

        step_label = script_name
        print(f"\n[{idx}/{len(active_pipeline)}] Exécution de {step_label} -> {outdir}", flush=True)
        step_start = time.time()
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
        elapsed = time.time() - step_start
        if result.returncode != 0:
            print(f"[ERREUR] {step_label} a échoué (code {result.returncode}) après {elapsed:.1f} s", flush=True)
            failed.append(step_label)
            if not args.continue_on_error:
                sys.exit(result.returncode)
        else:
            print(f"[OK] {step_label} terminé en {elapsed:.1f} s", flush=True)

    total_elapsed = time.time() - total_start
    if failed:
        print(f"\n[TERMINÉ AVEC ERREURS] {len(failed)} script(s) en échec ({', '.join(failed)}) en {total_elapsed:.1f} s")
        sys.exit(1)
    print(f"\n[TERMINÉ] Tous les scripts de fréquence ont réussi en {total_elapsed:.1f} s")


if __name__ == "__main__":
    main()
