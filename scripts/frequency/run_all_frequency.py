"""Exécute l'ensemble des scripts de modélisation de la fréquence dans l'ordre des dépendances.

Lance séquentiellement le GLM, le GAM, le GLM boosté, la forêt aléatoire, le GBM, le réseau de
neurones puis la comparaison finale, en écrivant chaque famille dans son sous-dossier de sortie.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

FREQ_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FREQ_DIR.parents[1]
for _p in (PROJECT_ROOT / "src", FREQ_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Tuple (script, sous-dossier, option --jobs) : le GLM passe en premier car les autres modèles relisent sa spécification.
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
    """Lance séquentiellement chaque script de fréquence (en mémoire par défaut ou en sous-processus)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv", help="chemin du fichier CSV d'entrée")
    parser.add_argument("--outputs", "-o", default="outputs", help="dossier racine des sorties")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 2, 4), help="nombre de tâches parallèles pour les grilles CV")
    parser.add_argument("--skip-comparison", action="store_true", help="saute l'étape finale compare_frequency_models.py")
    parser.add_argument("--continue-on-error", action="store_true", help="continue même si un script échoue")
    parser.add_argument("--subprocess", action="store_true", help="exécute chaque étape dans un sous-processus séparé")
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

    peril_data = None
    if not args.subprocess:
        from _common import PERILS, load_perils

        t_load = time.time()
        print(f"[0/{len(active_pipeline)}] Chargement partagé des données ({args.input})...", flush=True)
        peril_data = load_perils(args.input, PERILS)
        print(f"[OK] Données chargées et plis préparés en {time.time() - t_load:.1f} s", flush=True)

    for idx, (script_name, subdir, takes_jobs) in enumerate(active_pipeline, start=1):
        script_path = FREQ_DIR / script_name
        outdir = str(outputs_dir / subdir)
        cli_args = ["-i", args.input, "-o", outdir]
        if takes_jobs:
            cli_args.extend(["--jobs", str(args.jobs)])

        step_label = script_name
        print(f"\n[{idx}/{len(active_pipeline)}] Exécution de {step_label} -> {outdir}", flush=True)
        step_start = time.time()
        if args.subprocess:
            cmd = [sys.executable, str(script_path), *cli_args]
            result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
            elapsed = time.time() - step_start
            if result.returncode != 0:
                print(f"[ERREUR] {step_label} a échoué (code {result.returncode}) après {elapsed:.1f} s", flush=True)
                failed.append(step_label)
                if not args.continue_on_error:
                    sys.exit(result.returncode)
            else:
                print(f"[OK] {step_label} terminé en {elapsed:.1f} s", flush=True)
        else:
            import matplotlib.pyplot as plt

            mod_name = script_path.stem
            try:
                mod = importlib.import_module(mod_name)
                mod.main(cli_args, peril_data=peril_data)
            except BaseException as exc:
                if isinstance(exc, SystemExit) and exc.code in (None, 0):
                    elapsed = time.time() - step_start
                    print(f"[OK] {step_label} terminé en {elapsed:.1f} s", flush=True)
                else:
                    elapsed = time.time() - step_start
                    print(f"[ERREUR] {step_label} a échoué ({exc}) après {elapsed:.1f} s", flush=True)
                    failed.append(step_label)
                    if not args.continue_on_error:
                        sys.exit(1)
            else:
                elapsed = time.time() - step_start
                print(f"[OK] {step_label} terminé en {elapsed:.1f} s", flush=True)
            finally:
                plt.close("all")
                gc.collect()

    total_elapsed = time.time() - total_start
    if failed:
        print(f"\n[TERMINÉ AVEC ERREURS] {len(failed)} script(s) en échec ({', '.join(failed)}) en {total_elapsed:.1f} s")
        sys.exit(1)
    print(f"\n[TERMINÉ] Tous les scripts de fréquence ont réussi en {total_elapsed:.1f} s")

if __name__ == "__main__":
    main()
