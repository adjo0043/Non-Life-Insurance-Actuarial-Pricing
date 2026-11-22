"""Prédit la fréquence des polices de game avec le modèle retenu et contrôle ces prédictions.

Usage :
    python scripts/frequency/run_game_audit.py -i Data/sample_auto_ulb.csv -o outputs/game_audit [--model Forêt] [--peril md|bi]

Sorties : predictions_game_frequence[_bi].csv, audit_game[_bi].csv et audit_game_groupes[_bi].csv.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from actuarial_pricing.domain.dataset import PolicyDataset  # noqa: E402
from actuarial_pricing.modeling.oof_cache import build_cv_signature, load_cached_oof_cv  # noqa: E402
from run_frequency_bi import build_bi_models  # noqa: E402
from run_frequency_gam2_checks import GAM_2_FINAL, GAM_FINAL  # noqa: E402
from run_frequency_gbm import _gbm  # noqa: E402
from run_frequency_nn import _nn  # noqa: E402
from run_frequency_rf import _rf, _transformers  # noqa: E402

EXPECTED_GAME_SIZE = 42573
LEVEL_TOLERANCE = 0.05
QUANTILES = (0.01, 0.25, 0.50, 0.75, 0.99)
CATEGORICAL = ("veh_fuel", "veh_make", "veh_type", "veh_use", "geo_postcode_2digits")
NUMERIC = ("driv_m_age", "veh_age", "veh_power", "veh_value", "veh_weight", "cont_seniority")
# Clés de cache OOF (.cache_oof) associées aux modèles de fréquence conservés.
OOF_CACHE_KEYS: dict[str, tuple[str, frozenset[str]]] = {
    "GLM": ("M_final", frozenset()),
    "GAM_final": ("GAM_final", frozenset()),
    "GAM_2": ("GAM_2", frozenset()),
    "Forêt": ("RF", frozenset({"compute_oob"})),
    "GBM": ("GBM", frozenset()),
    "Réseau": ("NN", frozenset()),
}


def _best(path: str, keys: tuple[str, ...], score: str, defaults: dict[str, object]) -> dict[str, object]:
    """Ligne de plus faible déviance dans une grille écrite par un autre script, ou réglages par défaut."""
    if not os.path.exists(path):
        return dict(defaults)
    grid = pd.read_csv(path, sep=";", encoding="utf-8")
    best = grid.loc[grid[score].idxmin()]
    print(f"{os.path.basename(path)} : {', '.join(f'{k}={best[k]}' for k in keys)}", flush=True)
    return {k: best[k] for k in keys}


def _models(seed: int, outputs: str) -> dict:
    """Modèles de fréquence conservés, chacun avec sa chaîne de prétraitement."""
    rf_top5 = os.path.join(outputs, "frequence_rf", "grille_rf_cv_top5.csv")
    if os.path.exists(rf_top5):
        rf = _best(rf_top5, ("mtry", "nodesize"), "dev_cv", {"mtry": 3, "nodesize": 100})
    else:
        rf = _best(
            os.path.join(outputs, "frequence_rf", "grille_rf_oob.csv"),
            ("mtry", "nodesize"),
            "dev_oob",
            {"mtry": 3, "nodesize": 100},
        )
    gbm = _best(
        os.path.join(outputs, "frequence_gbm", "grille_gbm_cv.csv"),
        ("interaction_depth", "min_leaf"),
        "dev_cv",
        {"interaction_depth": 4, "min_leaf": 500},
    )
    nn = _best(
        os.path.join(outputs, "frequence_nn", "grille_nn_cv.csv"),
        ("architecture", "l2", "epoques"),
        "dev_cv",
        {"architecture": "20-10", "l2": 1e-4, "epoques": 40},
    )
    layers = lambda s: tuple(int(h) for h in str(s).split("-"))  # noqa: E731
    return {
        "GLM": (GAM_FINAL.glm(), _transformers()),
        "GAM_final": (GAM_FINAL.gam(), _transformers()),
        "GAM_2": (GAM_2_FINAL.spec.gam(), GAM_2_FINAL.transformers()),
        "Forêt": (_rf(int(rf["mtry"]), int(rf["nodesize"]), 500, seed, oob=False), _transformers()),
        "GBM": (_gbm(int(gbm["interaction_depth"]), int(gbm["min_leaf"]), seed), _transformers()),
        "Réseau": (_nn(layers(nn["architecture"]), float(nn["l2"]), int(nn["epoques"]), seed), _transformers()),
    }


def _apply(transformers: list, fit_part: PolicyDataset, test_part: PolicyDataset) -> tuple[PolicyDataset, PolicyDataset]:
    """Ajuste la chaîne sur fit_part et l'applique aux deux échantillons."""
    for tr in transformers:
        fitted = tr.fit(fit_part)
        fit_part, test_part = fitted.transform_dataset(fit_part), fitted.transform_dataset(test_part)
    return fit_part, test_part


def _load_oof_for_model(
    train: PolicyDataset,
    model,
    transformers: list,
    outputs: str,
    model_keys: Sequence[str],
    *,
    ignore_hyperparams: frozenset[str] = frozenset(),
) -> np.ndarray | None:
    """Lit les prédictions hors pli depuis ``.cache_oof`` pour la première clé trouvée."""
    cache_dir = Path(outputs).resolve() / ".cache_oof"
    if not cache_dir.exists():
        return None
    sig = build_cv_signature(
        train.copy(),
        model,
        transformers,
        n_splits=5,
        strategy="stratified_kfold",
        random_state=42,
        ignore_hyperparams=ignore_hyperparams,
    )
    for key in model_keys:
        hit = load_cached_oof_cv(cache_dir, key, sig, expected_size=train.size(), require_oof=True)
        if hit is not None:
            return hit[1]
    return None


def _out_of_fold(
    train: PolicyDataset,
    name: str,
    outputs: str,
    *,
    model=None,
    transformers: list | None = None,
    seed: int = 42,
) -> np.ndarray | None:
    """Prédictions hors pli du modèle sur train depuis le cache CV, ou None si absentes."""
    if model is None or transformers is None:
        model, transformers = _models(seed, outputs)[name]
    model_key, ignore_hp = OOF_CACHE_KEYS[name]
    return _load_oof_for_model(train, model, transformers, outputs, (model_key,), ignore_hyperparams=ignore_hp)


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


def _resolve_bi_champion(outputs: str, seed: int) -> tuple[str, object, list]:
    """Identifie le champion BI dans ``comparaison_bi.csv`` (repli BI_0) et renvoie sa configuration."""
    bi_dir = os.path.join(outputs, "frequence_bi")
    comp_path = os.path.join(bi_dir, "comparaison_bi.csv")
    specs = build_bi_models(seed, outdir=bi_dir)
    if os.path.exists(comp_path):
        comp = pd.read_csv(comp_path, sep=";", encoding="utf-8")
        if "retenu" in comp.columns:
            chosen = comp.loc[comp["retenu"].astype(str).str.strip().str.lower().isin(("true", "1"))]
            champion_name = (
                str(chosen.iloc[0]["modele"])
                if not chosen.empty
                else str(comp.loc[comp["dev_cv"].idxmin(), "modele"])
            )
        else:
            champion_name = str(comp.loc[comp["dev_cv"].idxmin(), "modele"])
        if champion_name not in specs:
            raise KeyError(f"Modèle BI inconnu dans {comp_path} : {champion_name!r}")
        print(f"comparaison_bi.csv : champion BI retenu = {champion_name}", flush=True)
    else:
        champion_name = "BI_0"
        print(f"Avertissement : {comp_path} introuvable ; repli sur {champion_name}.", flush=True)
    return champion_name, specs[champion_name], _transformers()


def main() -> None:
    """Ajuste le modèle retenu sur train, prédit game et écrit les contrôles."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", "-i", default="Data/sample_auto_ulb.csv")
    parser.add_argument("--outdir", "-o", default="outputs/game_audit")
    parser.add_argument("--outputs", default="outputs", help="dossier des sorties des autres scripts")
    parser.add_argument("--peril", default="md", choices=("md", "bi"), help="péril audité (md ou bi)")
    parser.add_argument("--model", default="Forêt", choices=sorted(OOF_CACHE_KEYS), help="modèle de fréquence retenu (péril md)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    train_raw, game_raw = PolicyDataset.from_csv_file(args.input).split_by_purpose()

    if args.peril == "bi":
        train = train_raw.for_peril("bi")
        game = game_raw.for_peril("bi")
        model_label, model, transformers = _resolve_bi_champion(args.outputs, args.seed)
        ignore_hp = frozenset({"compute_oob"}) if model_label == "RF_bi" else frozenset()
        oof = _load_oof_for_model(
            train,
            model,
            transformers,
            args.outputs,
            ("BI_champion", model_label),
            ignore_hyperparams=ignore_hp,
        )
        suffix = "_bi"
    else:
        train, game = train_raw, game_raw
        model_label = args.model
        model, transformers = _models(args.seed, args.outputs)[args.model]
        oof = _out_of_fold(train, args.model, args.outputs, model=model, transformers=transformers, seed=args.seed)
        suffix = ""

    fit_part, game_part = _apply(transformers, train, game)
    assert [r.policy_id for r in game_part] == [r.policy_id for r in game], "le prétraitement doit garder l'ordre des polices"
    mu = np.asarray(model.fit(fit_part).predict(game_part), dtype=float)
    exposure = game.column_array("admi_risk_exposure")
    pd.DataFrame(
        {"id": [r.policy_id for r in game], "exposition": exposure, "sinistres_predits": mu, "frequence_annuelle_predite": mu / exposure}
    ).to_csv(os.path.join(args.outdir, f"predictions_game_frequence{suffix}.csv"), sep=";", index=False, encoding="utf-8")

    audit = audit_table(train, game, mu, oof)
    groups = group_table(train, game, mu, oof)
    audit.to_csv(os.path.join(args.outdir, f"audit_game{suffix}.csv"), sep=";", index=False, encoding="utf-8")
    groups.to_csv(os.path.join(args.outdir, f"audit_game_groupes{suffix}.csv"), sep=";", index=False, encoding="utf-8")
    print(f"Péril : {args.peril.upper()} | Modèle : {model_label}")
    print(audit.assign(valeur=audit["valeur"].map(lambda v: f"{v:g}")).to_string(index=False))
    print(groups.round(5).to_string(index=False))
    stats = {"moyenne": mu.mean(), "écart-type": mu.std(ddof=1), "min": mu.min(), "Q25": np.quantile(mu, 0.25), "médiane": np.median(mu), "Q95": np.quantile(mu, 0.95)}
    print("Sinistres prédits par police sur sa période d'exposition : " + ", ".join(f"{k} = {v:.5f}" for k, v in stats.items()))
    print(f"{int((audit['statut'] != 'conforme').sum())} contrôle(s) à regarder sur {len(audit)}")
    print(f"[TERMINÉ] sorties dans {args.outdir}")


if __name__ == "__main__":
    main()
