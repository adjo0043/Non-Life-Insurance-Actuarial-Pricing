# Tarification Actuarielle en Assurance Automobile Non-Vie

Bienvenue sur le dépôt du projet de tarification en assurance automobile ! Ce projet met en place une architecture complète en Python pour nettoyer les données du portefeuille, modéliser séparément la fréquence et la sévérité des sinistres en binôme, et calculer la prime pure.

---

## 1. Présentation du Projet

L'objectif du projet est de prédire la **fréquence** (nombre attendu de sinistres) et le **coût moyen** (sévérité) des sinistres automobiles afin de calculer la **prime pure** (`prime_pure = frequence * severite`) sur les **42 573 contrats** du jeu d'évaluation (`purpose == "game"`), à partir des **127 745 contrats** d'entraînement (`purpose == "train"`) observés entre **2021 et 2024** (soit **170 318 polices** au total dans `Data/sample_auto_ulb.csv`). Le jeu de données couvre deux périls en responsabilité civile automobile : les dommages matériels (**MD** : `claim_nb_tpl_md`, `claim_amt_cut_tpl_md`) et les dommages corporels (**BI** : `claim_nb_tpl_bi`, `claim_amt_cut_tpl_bi`), accessibles via `PolicyDataset.for_peril("md" | "bi")`.

Le pipeline prend en charge :
- le chargement et le nettoyage automatique du CSV : détection automatique du séparateur (`;` ou `,`), réparation des nombres corrompus (`to_num`, `no_dots`, `reduce_to`), réparation des montants de sinistres à 12 décimales (`parse_amount`), normalisation des codes postaux sur 2 chiffres (`6000 -> 60`) et protection du jeu d'évaluation (`outcome = None` et `outcome_bi = None` sur `purpose == "game"`) ;
- le prétraitement sans fuite de données (`DriverAgeCapper`, `UpperBoundCapper`, `QuantileClipper`, `CategoryHarmonizer`, `MissingValueImputer`) avec conservation des indicateurs de plafonnement et de valeurs manquantes (`flg_driv_m_age`, `flg_driv_y_age`, `flg_veh_age`, `flg_missing_ycf`), ainsi que l'analyse exploratoire (corrélations de Pearson et Spearman, V de Cramér, ACP pondérée par l'exposition, audit d'âge par année, proportionnalité à l'exposition, excès moyen, indice de Hill, ajustement GPD et seuils de grands sinistres) ;
- l'ensemble des modèles de fréquence **MD** et **BI** (`BaselineExposureFrequencyModel`, `PoissonGLMFrequencyModel`, `PoissonGAMFrequencyModel`, `BoostedGLMFrequencyModel`, `PoissonRandomForestFrequencyModel`, `GBMFrequencyModel`, `PoissonNeuralNetworkFrequencyModel`) ainsi que la mise à jour a posteriori Poisson-Gamma (`modeling/frequency/a_posteriori.py`), les modèles de sévérité (`BaselineMeanSeverityModel`, `GammaGLMSeverityModel`, `GAMSeverityModel`, `CompositeSplicedSeverityModel`), la validation croisée (`modeling/validation.py`), le cache disque hors pli (`modeling/oof_cache.py`, `.cache_oof/`) et les moteurs de tarification (`TechnicalTariffEngine`, `MultiPerilTariffEngine`).

---

## 2. Arborescence du Dépôt

```text
.
├── Data/
│   └── sample_auto_ulb.csv          # Base de données (170 318 contrats : 127 745 train, 42 573 game)
├── docs/
│   └── Architecture.md              # Documentation technique détaillée du pipeline
├── outputs/                         # Sorties générées (tableaux CSV, figures par étape et cache .cache_oof/)
├── scripts/
│   ├── eda/
│   │   ├── generate_eda_figures.py  # Point d'entrée CLI EDA (10 figures, 13 tableaux CSV)
│   │   ├── _eda_style.py            # Charte graphique Okabe-Ito et export CSV/PNG
│   │   ├── _eda_audits.py           # Chargement via PolicyDataset, audits train/game et tables
│   │   ├── _eda_plots_portfolio.py  # Figures 1 à 4 (qualité, structure, âge, corrélations/ACP)
│   │   ├── _eda_plots_claims.py     # Figures 5 à 8b et 10 (sévérité, spatial, exposition, one-way, BI)
│   │   └── inspect_target_claims.py # Audit comparatif des 4 variables cibles (MD vs BI)
│   ├── frequency/
│   │   ├── _common.py                       # Constantes, transformateurs, plis préparés et synthèse appariée au GLM
│   │   ├── run_all_frequency.py             # Exécute séquentiellement tous les scripts de fréquence (MD & BI)
│   │   ├── run_frequency_glm.py             # Sélection GLM par phases (blocs parent-enfant, réentrée, interactions 1 ddl)
│   │   ├── run_frequency_gam.py             # GAM emboîtant le GLM (UBRE, nœuds hybrides, interactions ti sous règle 1-ET)
│   │   ├── run_frequency_boosted_glm.py     # GLM boosté (GLM en offset + GBM) : trajectoire 5-CV avec 0 arbre, règle 1-ET
│   │   ├── run_frequency_rf.py              # Grille hors sac (mtry = 1 compris), CV top-5, feuilles x 0,8 en CV, règle 1-ET
│   │   ├── run_frequency_gbm.py             # Trajectoire 5-CV, règle 1-ET et effets du GBM
│   │   ├── run_frequency_nn.py              # Grille CV (checkpoints d'époques) et effets du réseau de neurones
│   │   └── compare_frequency_models.py      # Comparaison uniformisée (GLM, GAM, GLM+GBM, RF, GBM, NN) par péril
│   ├── pricing/
│   │   ├── run_game_tariff.py               # Assemblage multi-périls MD + BI, calibration OOF et export game
│   │   └── run_a_posteriori.py              # Tarification a posteriori Poisson-Gamma (estimation de a et facteurs)
│   ├── severity/
│   │   ├── _common.py                       # Constantes, plis partagés et évaluation hors pli de la sévérité
│   │   ├── run_all_severity.py              # Exécute séquentiellement tous les scripts de sévérité (MD & BI)
│   │   ├── run_severity_threshold.py        # Seuil d'excédent TPL_MD par loi de Pareto généralisée (GPD)
│   │   ├── run_severity_glm.py              # Sélection GLM Gamma / LogNormal de sévérité (MD & BI)
│   │   ├── run_severity_gam.py              # GAM Gamma de sévérité et effets lissés (MD & BI)
│   │   └── compare_severity_models.py       # Comparaison 5-CV (Baseline, GLM, GLM LogNormal, GAM, Composite GPD)
│   └── verify_architecture.py               # Script de vérification rapide de bout en bout
├── src/
│   └── actuarial_pricing/
│       ├── domain/                  # Lecture CSV, nettoyage (_parsing.py) et objets métier
│       ├── preprocessing/           # Écrêtement, quantiles, catégories rares/inconnues, imputation et flg_*
│       ├── analytics/               # Exposition, corrélations, ACP, audits et valeurs extrêmes
│       ├── modeling/
│       │   ├── base.py              # Classes mères ActuarialModel, FrequencyModel, SeverityModel et phases
│       │   ├── validation.py        # Validation croisée étanche, OOF, comparaison appariée, OOT et équilibre d'exposition
│       │   ├── oof_cache.py         # Cache disque SHA-256 des scores CV et prédictions hors pli
│       │   ├── frequency/           # Dossier Étudiant 1 (modèles de fréquence + tarification a posteriori Poisson-Gamma)
│       │   ├── severity/            # Dossier Étudiant 2 (modèles de sévérité : Baseline, GLM, GAM, Composite GPD)
│       │   └── families.py          # Façade ré-exportant les familles de modèles
│       └── pricing/
│           └── tariff.py            # Assemblage final (TechnicalTariffEngine et MultiPerilTariffEngine)
├── tests/                           # Suite de tests unitaires pytest (8 modules, 56 tests)
├── pyproject.toml                   # Définition du package Python et configuration pytest
└── requirements.txt                 # Dépendances Python du projet
```

---

## 3. Installation Rapide (Windows / Mac / Linux)

### Étape 1 : Créer et activer l'environnement virtuel `.venv`

**Sous Windows (PowerShell) :**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Sous Mac / Linux (Bash / Zsh) :**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Étape 2 : Installer les dépendances

```bash
pip install -r requirements.txt
pip install -e .
```

### Étape 3 : Placer les données

Assurez-vous que le fichier CSV du portefeuille est bien présent dans le dossier `Data/` à la racine du projet (`Data/sample_auto_ulb.csv`).

---

## 4. Répartition du Travail en Binôme (Zéro Conflit Git)

Le dossier `src/actuarial_pricing/modeling/` est séparé en deux sous-dossiers indépendants pour permettre à chaque membre du binôme de coder ses modèles sur sa propre branche sans jamais modifier les mêmes fichiers :

### Étudiant 1 - Modélisation de la Fréquence (`src/actuarial_pricing/modeling/frequency/`)
Tous les modèles héritent de `FrequencyModel` (ajustement sur toutes les polices d'entraînement avec `offset = log(exposition)` et compatibilité multi-péril MD/BI via `for_peril()`, appuyés par `_tree_features.py`) :
- `baseline.py` : `BaselineExposureFrequencyModel` *(fonctionnel)*
- `glm.py` : `PoissonGLMFrequencyModel`, `GLMSpec`, `GLMTerm`, `PhasedGLMSelection` (inférence sandwich HC0, fusion apprise par pli via `fuse_level`) *(fonctionnel)*
- `gam.py` : `PoissonGAMFrequencyModel` / `GAMFrequencyModel` *(fonctionnel)*
- `boosted_glm.py` : `BoostedGLMFrequencyModel` (GLM réestimé à chaque ajustement, en offset d'un GBM) *(fonctionnel)*
- `random_forest.py` : `PoissonRandomForestFrequencyModel` / `RandomForestFrequencyModel` *(fonctionnel)*
- `gbm.py` : `GBMFrequencyModel` *(fonctionnel)*
- `neural_network.py` : `PoissonNeuralNetworkFrequencyModel` / `NeuralNetworkFrequencyModel` / `NeuralNetFrequencyModel` *(fonctionnel)*
- `a_posteriori.py` : tarification a posteriori Poisson-Gamma (`estimate_a`, `exposure_recalibration`, `loglik_a`, `posterior_factor`) *(fonctionnel)*

### Étudiant 2 - Modélisation de la Sévérité (`src/actuarial_pricing/modeling/severity/`)
Tous les modèles héritent de `SeverityModel` (filtrage automatique sur les polices sinistrées `claim_number >= 1` et pondération par `claim_number`, appuyés par `_design.py`) :
- `baseline.py` : `BaselineMeanSeverityModel` *(fonctionnel)*
- `glm.py` : `GammaGLMSeverityModel` (Gamma / LogNormal, ElasticNet, ratio `S / veh_value`, winsorisation) *(fonctionnel)*
- `gam.py` : `GAMSeverityModel` *(fonctionnel)*
- `composite.py` : `CompositeSplicedSeverityModel` (attritionnel + propension logistique + queue GPD) *(fonctionnel)*
- `random_forest.py` : `RandomForestSeverityModel` *(squelette)*
- `gbm.py` : `GBMSeverityModel` *(squelette)*
- `neural_net.py` : `NeuralNetSeverityModel` *(squelette)*

### Comment implémenter un modèle ?
La validation des données, le filtrage des colonnes dégénérées, le filtrage `claim_number >= 1` pour la sévérité et la vérification des hyperparamètres sont déjà gérés par les classes mères.
Pour coder un modèle, il suffit d'ouvrir le fichier correspondant et de remplacer les `NotImplementedError` dans les deux méthodes :
1. `_fit_impl(self, prepared_dataset: PolicyDataset)` : ajuste le modèle sur `prepared_dataset` et renvoie une instance marquée comme entraînée via `self._fitted_copy(prepared_dataset, ...)`.
2. `_predict_impl(self, dataset: PolicyDataset)` : calcule et renvoie le tableau NumPy 1D des prédictions strictement positives pour chaque contrat de `dataset`.

---

## 5. Commandes Utiles et Documentation

Lancer l'ensemble des tests unitaires (56 tests) :
```bash
pytest -v
```

Exécuter le script de vérification de bout en bout du pipeline :
```bash
python scripts/verify_architecture.py
```

Générer les figures d'analyse exploratoire, auditer les cibles MD/BI et analyser le seuil de sévérité GPD :
```bash
python scripts/eda/generate_eda_figures.py -i Data/sample_auto_ulb.csv -o outputs/figures_eda
python scripts/eda/inspect_target_claims.py -i Data/sample_auto_ulb.csv -o outputs/figures_targets_inspect
python scripts/severity/run_severity_threshold.py -i Data/sample_auto_ulb.csv -o outputs/severite_seuil
```

Exécuter tous les scripts de fréquence dans l'ordre du pipeline (options utiles : `--skip-comparison` pour ignorer la comparaison finale, `--continue-on-error` pour poursuivre en cas d'échec) :
```bash
python scripts/frequency/run_all_frequency.py -i Data/sample_auto_ulb.csv -o outputs --jobs 2
```

Commandes individuelles de la fréquence (dans l'ordre du pipeline ; le GLM passe en premier, les autres modèles relisent sa spécification) :
```bash
python scripts/frequency/run_frequency_glm.py -i Data/sample_auto_ulb.csv -o outputs/frequence_glm
python scripts/frequency/run_frequency_gam.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gam
python scripts/frequency/run_frequency_boosted_glm.py -i Data/sample_auto_ulb.csv -o outputs/frequence_boosted_glm --jobs 2 --backend lightgbm
python scripts/frequency/run_frequency_rf.py -i Data/sample_auto_ulb.csv -o outputs/frequence_rf
python scripts/frequency/run_frequency_gbm.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gbm --jobs 2 --backend lightgbm
python scripts/frequency/run_frequency_nn.py -i Data/sample_auto_ulb.csv -o outputs/frequence_nn --jobs 2
python scripts/frequency/compare_frequency_models.py -i Data/sample_auto_ulb.csv -o outputs/frequence_comparaison
```

Exécuter les scripts de sévérité, d'assemblage tarifaire `game` et de tarification a posteriori :
```bash
python scripts/severity/run_all_severity.py -i Data/sample_auto_ulb.csv -o outputs
python scripts/pricing/run_game_tariff.py -i Data/sample_auto_ulb.csv -o outputs/tarif_game
python scripts/pricing/run_a_posteriori.py -i Data/sample_auto_ulb.csv -o outputs/a_posteriori
```

Pour tous les détails sur les classes du projet, le nettoyage CSV, les phases de variables (`ModelingPhase`), le cache hors pli (`oof_cache.py`) et le moteur de tarification (`TechnicalTariffEngine`), consultez la documentation technique dans [`docs/Architecture.md`](docs/Architecture.md).
