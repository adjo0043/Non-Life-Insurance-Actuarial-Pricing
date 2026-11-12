"""Prédit la fréquence des polices de game avec le modèle retenu et contrôle ces prédictions.

Usage :
    python scripts/frequency/run_game_audit.py -i Data/sample_auto_ulb.csv -o outputs/game_audit [--model Forêt]

Sorties : predictions_game_frequence.csv, audit_game.csv et audit_game_groupes.csv.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from run_frequency_temporal import _apply, _models  # noqa: E402

EXPECTED_GAME_SIZE = 42573
LEVEL_TOLERANCE = 0.05
QUANTILES = (0.01, 0.25, 0.50, 0.75, 0.99)
CATEGORICAL = ("veh_fuel", "veh_make", "veh_type", "veh_use", "geo_postcode_2digits")
NUMERIC = ("driv_m_age", "veh_age", "veh_power", "veh_value", "veh_weight", "cont_seniority")
# Colonne des prédictions hors pli de chaque modèle : (fichier, colonne).
OOF_COLUMNS = {
    "GLM": ("frequence_lift/predictions_frequence.csv", "hors_pli__GLM"), "GAM_final": ("frequence_lift/predictions_frequence.csv", "hors_pli__GAM"),
    "Forêt": ("frequence_lift/predictions_frequence.csv", "hors_pli__Forêt"), "GBM": ("frequence_lift/predictions_frequence.csv", "hors_pli__GBM"),
    "Réseau": ("frequence_lift/predictions_frequence.csv", "hors_pli__Réseau"), "GAM_2": ("frequence_cann/predictions_hors_pli_cann_gam2.csv", "hors_pli__GAM_2"),
    "CANN": ("frequence_cann/predictions_hors_pli_cann_gam2.csv", "hors_pli__CANN"),
}


def _out_of_fold(train: PolicyDataset, name: str, outputs: str) -> np.ndarray | None:
    """Prédictions hors pli du modèle sur train, dans l'ordre des polices, ou None si le fichier manque."""
    file, column = OOF_COLUMNS[name]
    path = os.path.join(outputs, file)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, sep=";", encoding="utf-8").set_index("id").loc[[r.policy_id for r in train], column].to_numpy()


def _row(check: str, value: object, expected: object, ok: bool) -> dict:
    """Une ligne du tableau de contrôle."""
    return {"controle": check, "valeur": value, "attendu": expected, "statut": "conforme" if ok else "à regarder"}


def audit_table(train: PolicyDataset, game: PolicyDataset, mu: np.ndarray, oof: np.ndarray | None) -> pd.DataFrame:
    """Construit le tableau des contrôles des prédictions sur game.

    Args:
        train: Polices de train brutes.
        game: Polices de game brutes.
        mu: Nombre de sinistres prédit pour chaque police de game.
        oof: Prédictions hors pli sur train du même modèle, ou None.

    Returns:
        Tableau controle, valeur, attendu, statut.
    """
    ids = np.array([r.policy_id for r in game])
    e_game, e_train = game.column_array("admi_risk_exposure"), train.column_array("admi_risk_exposure")
    observed = float(train.column_array("claim_number").sum() / e_train.sum())
    predicted = float(mu.sum() / e_game.sum())
    rows = [
        _row("nombre de polices de game", int(ids.size), EXPECTED_GAME_SIZE, ids.size == EXPECTED_GAME_SIZE),
        _row("identifiants en double", int(ids.size - np.unique(ids).size), 0, np.unique(ids).size == ids.size),
        _row("prédictions manquantes ou non finies", int(np.sum(~np.isfinite(mu))), 0, bool(np.all(np.isfinite(mu)))),
        _row("prédictions négatives ou nulles", int(np.sum(mu <= 0.0)), 0, bool(np.all(mu > 0.0))),
        _row("fréquence annuelle prédite sur game", round(predicted, 6), f"{observed:.6f} sur train, à {LEVEL_TOLERANCE:.0%} près", abs(predicted / observed - 1.0) <= LEVEL_TOLERANCE),
        _row("exposition moyenne de game", round(float(e_game.mean()), 4), f"{e_train.mean():.4f} sur train", abs(e_game.mean() / e_train.mean() - 1.0) <= LEVEL_TOLERANCE),
    ]
    if oof is not None:
        q_game, q_train = np.quantile(mu / e_game, QUANTILES), np.quantile(oof / e_train, QUANTILES)
        for q, a, b in zip(QUANTILES, q_game, q_train):
            rows.append(_row(f"quantile {q:.0%} de la fréquence annuelle prédite", round(float(a), 5), f"{b:.5f} hors pli sur train", abs(a / b - 1.0) <= 2 * LEVEL_TOLERANCE))
    for column in CATEGORICAL:
        unseen = set(game.column_array(column).tolist()) - set(train.column_array(column).tolist())
        n = int(np.isin(game.column_array(column), list(unseen)).sum()) if unseen else 0
        rows.append(_row(f"polices de game avec une modalité de {column} absente de train", n, 0, n == 0))
    for column in NUMERIC:
        values, ref = game.column_array(column).astype(float), train.column_array(column).astype(float)
        n = int(np.sum((values < np.nanmin(ref)) | (values > np.nanmax(ref))))
        rows.append(_row(f"polices de game avec {column} hors de l'étendue de train", n, 0, n == 0))
    return pd.DataFrame(rows)


def group_table(train: PolicyDataset, game: PolicyDataset, mu: np.ndarray, oof: np.ndarray | None) -> pd.DataFrame:
    """Compare, par exercice et par type de véhicule, la fréquence prédite sur game à celles de train.

    Args:
        train: Polices de train brutes.
        game: Polices de game brutes.
        mu: Nombre de sinistres prédit pour chaque police de game.
        oof: Prédictions hors pli sur train du même modèle, ou None.

    Returns:
        Une ligne par groupe : part de l'exposition et fréquences annuelles.
    """
    e_game, e_train, y = game.column_array("admi_risk_exposure"), train.column_array("admi_risk_exposure"), train.column_array("claim_number")
    rows = []
    for column in ("admi_risk_year", "veh_type"):
        g_game, g_train = game.column_array(column), train.column_array(column)
        for level in sorted(set(g_train.tolist()) | set(g_game.tolist())):
            a, b = g_game == level, g_train == level
            rows.append({
                "variable": column, "groupe": int(level) if column == "admi_risk_year" else level,
                "part_exposition_game": e_game[a].sum() / e_game.sum(), "part_exposition_train": e_train[b].sum() / e_train.sum(),
                "frequence_predite_game": mu[a].sum() / e_game[a].sum(), "frequence_hors_pli_train": np.nan if oof is None else oof[b].sum() / e_train[b].sum(),
                "frequence_observee_train": y[b].sum() / e_train[b].sum(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    """Ajuste le modèle retenu sur train, prédit game et écrit les contrôles."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/game_audit")
    parser.add_argument("--outputs", default="outputs", help="dossier des sorties des autres scripts")
    parser.add_argument("--model", default="Forêt", choices=sorted(OOF_COLUMNS), help="modèle de fréquence retenu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train, game = PolicyDataset.from_csv_file(args.input).split_by_purpose()
    model, transformers = _models(args.seed, args.outputs)[args.model]
    fit_part, game_part = _apply(transformers, train, game)
    assert [r.policy_id for r in game_part] == [r.policy_id for r in game], "le prétraitement doit garder l'ordre des polices"
    mu = np.asarray(model.fit(fit_part).predict(game_part), dtype=float)
    exposure = game.column_array("admi_risk_exposure")
    pd.DataFrame({"id": [r.policy_id for r in game], "exposition": exposure, "sinistres_predits": mu, "frequence_annuelle_predite": mu / exposure}).to_csv(
        os.path.join(args.outdir, "predictions_game_frequence.csv"), sep=";", index=False, encoding="utf-8")
    oof = _out_of_fold(train, args.model, args.outputs)
    audit = audit_table(train, game, mu, oof)
    groups = group_table(train, game, mu, oof)
    audit.to_csv(os.path.join(args.outdir, "audit_game.csv"), sep=";", index=False, encoding="utf-8")
    groups.to_csv(os.path.join(args.outdir, "audit_game_groupes.csv"), sep=";", index=False, encoding="utf-8")
    print(f"Modèle : {args.model}")
    print(audit.assign(valeur=audit["valeur"].map(lambda v: f"{v:g}")).to_string(index=False))
    print(groups.round(5).to_string(index=False))
    stats = {"moyenne": mu.mean(), "écart-type": mu.std(ddof=1), "min": mu.min(), "Q25": np.quantile(mu, 0.25), "médiane": np.median(mu), "Q95": np.quantile(mu, 0.95)}
    print("Sinistres prédits par police sur sa période d'exposition : " + ", ".join(f"{k} = {v:.5f}" for k, v in stats.items()))
    print(f"{int((audit['statut'] != 'conforme').sum())} contrôle(s) à regarder sur {len(audit)}")
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
