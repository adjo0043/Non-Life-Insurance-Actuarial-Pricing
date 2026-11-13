# Tarification Actuarielle en Assurance Automobile Non-Vie

Bienvenue sur le dépôt du projet de tarification en assurance automobile ! Ce projet met en place une architecture complète en Python pour nettoyer les données du portefeuille, modéliser séparément la fréquence et la sévérité des sinistres en binôme, et calculer la prime pure.

---

## 1. Présentation du Projet

L'objectif du projet est de prédire la **fréquence** (nombre attendu de sinistres) et le **coût moyen** (sévérité) des sinistres automobiles afin de calculer la **prime pure** (`prime_pure = frequence * severite`) sur les **42 573 contrats** du jeu d'évaluation (`purpose == "game"`), à partir des **127 745 contrats** d'entraînement (`purpose == "train"`) observés entre **2021 et 2024** (soit 170 318 polices au total dans `Data/sample_auto_ulb.csv`).

Le pipeline prend déjà en charge :
- le nettoyage automatique du fichier CSV (`to_num`, `no_dots`, `reduce_to`), la normalisation des codes postaux sur 2 chiffres (`6000 -> 60`) et la protection du jeu d'évaluation (`outcome = None` sur `game`) ;
- le prétraitement sans fuite de données (`DriverAgeCapper`, `UpperBoundCapper`, `QuantileClipper`, `CategoryHarmonizer`, `MissingValueImputer`) et l'analyse exploratoire (corrélations de Pearson et Spearman, V de Cramér, ACP, audit d'âge par année, excès moyen, indice de Hill, ajustement GPD et seuils de grands sinistres) ;
- l'ensemble des modèles de fréquence (`BaselineExposureFrequencyModel`, `PoissonGLMFrequencyModel`, `PoissonGAMFrequencyModel`, `PoissonRandomForestFrequencyModel`, `GBMFrequencyModel`, `PoissonNeuralNetworkFrequencyModel`, `CANNFrequencyModel`), le modèle de référence de sévérité (`BaselineMeanSeverityModel`), les mesures de lift (`modeling/lift.py`), la validation croisée / temporelle et le moteur de tarification (`TechnicalTariffEngine`).

---

## 2. Arborescence du Dépôt

```text
.
├── Data/
│   └── sample_auto_ulb.csv          # Base de données (170 318 contrats : 127 745 train, 42 573 game)
├── docs/
│   └── Architecture.md              # Documentation technique détaillée du pipeline
├── outputs/                         # Sorties (tableaux CSV et figures par étape)
├── scripts/
│   ├── eda/
│   │   ├── generate_eda_figures.py  # Figures et tableaux d'analyse exploratoire (EDA)
│   │   └── inspect_target_claims.py # Audit statistique des 4 variables cibles (MD et BI)
│   ├── frequency/
│   │   ├── run_all_frequency.py             # Exécute l'ensemble des scripts de fréquence dans l'ordre
│   │   ├── run_frequency_glm_phases.py      # Spécifications GLM par phases, tests emboîtés et VIF
│   │   ├── run_frequency_glm_diagnostics.py # Sélection séquentielle et diagnostics du GLM
│   │   ├── Run_frequency_gam.py             # Comparaison GLM M_final vs GAM et effets lissés
│   │   ├── run_frequency_cann.py            # Modèle combiné GAM + réseau (CANN) et sélection de GAM_2
│   │   ├── run_frequency_gam2_checks.py     # Sélection pas à pas de la spécification GAM_2
│   │   ├── run_frequency_rf.py              # Calibration hors sac et validation croisée de la RF
│   │   ├── run_frequency_gbm.py             # Calibration et validation croisée du gradient boosting
│   │   ├── run_frequency_nn.py              # Calibration et validation croisée du réseau de neurones
│   │   ├── run_frequency_ycf_check.py       # Comparaison RF, GBM et réseau avec/sans années sans sinistre
│   │   ├── run_frequency_lift.py            # Mesures de lift, courbes de Lorenz et comparaison à 7 modèles
│   │   ├── run_frequency_interpretation.py  # Dépendances partielles, importance par permutation et réel/attendu
│   │   ├── run_frequency_temporal.py        # Validation temporelle (2021-2023 -> 2024) et stabilité par exercice
│   │   └── run_game_audit.py                # Prédiction de la fréquence sur game et contrôles de cohérence
│   ├── severity/
│   │   └── run_severity_threshold.py # Seuil d'excédent par loi de Pareto généralisée (GPD)
│   └── verify_architecture.py       # Script de vérification rapide de bout en bout
├── src/
│   └── actuarial_pricing/
│       ├── domain/                  # Lecture CSV, nettoyage (reduce_to) et objets métier
│       ├── preprocessing/           # Écrêtement, quantiles, catégories rares/inconnues et imputation
│       ├── analytics/               # Exposition, corrélations, ACP, audits et valeurs extrêmes
│       ├── modeling/
│       │   ├── base.py              # Classes mères FrequencyModel, SeverityModel et phases
│       │   ├── validation.py        # Validation croisée, prédictions hors pli et stabilité temporelle
│       │   ├── lift.py              # Courbes de concentration/Lorenz, ICC, ABC et Gini (ordonné)
│       │   ├── frequency/           # Dossier Étudiant 1 (modèles de fréquence)
│       │   ├── severity/            # Dossier Étudiant 2 (modèles de sévérité)
│       │   └── families.py          # Façade ré-exportant les modèles
│       └── pricing/
│           └── tariff.py            # Assemblage final (TechnicalTariffEngine)
├── tests/                           # Suite complète de tests unitaires pytest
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
```

### Étape 3 : Placer les données

Assurez-vous que le fichier CSV du portefeuille est bien présent dans le dossier `Data/` à la racine du projet (`Data/sample_auto_ulb.csv`).

---

## 4. Répartition du Travail en Binôme (Zéro Conflit Git)

Le dossier `src/actuarial_pricing/modeling/` est séparé en deux sous-dossiers indépendants pour permettre à chaque membre du binôme de coder ses modèles sur sa propre branche sans jamais modifier les mêmes fichiers :

### Étudiant 1 - Modélisation de la Fréquence (`src/actuarial_pricing/modeling/frequency/`)
Tous les modèles héritent de `FrequencyModel` (ajustement sur toutes les polices d'entraînement avec `offset = log(exposition)`) :
- `baseline.py` : `BaselineExposureFrequencyModel` *(fonctionnel)*
- `glm.py` : `PoissonGLMFrequencyModel` *(implémenté et fonctionnel)*
- `gam.py` : `PoissonGAMFrequencyModel` / `GAMFrequencyModel` *(implémenté et fonctionnel)*
- `random_forest.py` : `PoissonRandomForestFrequencyModel` / `RandomForestFrequencyModel` *(implémenté et fonctionnel)*
- `gbm.py` : `GBMFrequencyModel` *(implémenté et fonctionnel)*
- `neural_network.py` : `PoissonNeuralNetworkFrequencyModel` / `NeuralNetFrequencyModel` *(implémenté et fonctionnel)*
- `cann.py` : `CANNFrequencyModel` *(implémenté et fonctionnel)*

### Étudiant 2 - Modélisation de la Sévérité (`src/actuarial_pricing/modeling/severity/`)
Tous les modèles héritent de `SeverityModel` (filtrage automatique sur les polices sinistrées `claim_number >= 1` et pondération par `claim_number`) :
- `baseline.py` : `BaselineMeanSeverityModel` *(fonctionnel)*
- `glm.py` : `GammaGLMSeverityModel` *(à compléter)*
- `gam.py` : `GAMSeverityModel` *(à compléter)*
- `random_forest.py` : `RandomForestSeverityModel` *(à compléter)*
- `gbm.py` : `GBMSeverityModel` *(à compléter)*
- `neural_net.py` : `NeuralNetSeverityModel` *(à compléter)*

### Comment implémenter un modèle ?
La validation des données, le filtrage des colonnes dégénérées, le filtrage `claim_number >= 1` pour la sévérité et la vérification des hyperparamètres sont déjà gérés par les classes mères.
Pour coder un modèle, il suffit d'ouvrir le fichier correspondant et de remplacer les `NotImplementedError` dans les deux méthodes :
1. `_fit_impl(self, prepared_dataset: PolicyDataset)` : ajuste le modèle sur `prepared_dataset` et renvoie une instance marquée comme entraînée via `self._fitted_copy(prepared_dataset, ...)`.
2. `_predict_impl(self, dataset: PolicyDataset)` : calcule et renvoie le tableau NumPy 1D des prédictions strictement positives pour chaque contrat de `dataset`.

---

## 5. Commandes Utiles et Documentation

Lancer l'ensemble des tests unitaires :
```bash
pytest -v
```

Exécuter le script de vérification de bout en bout du pipeline :
```bash
python scripts/verify_architecture.py
```

Générer les figures d'analyse exploratoire et analyser le seuil de sévérité GPD :
```bash
python scripts/eda/generate_eda_figures.py -i Data/sample_auto_ulb.csv -o outputs/eda_figures
python scripts/severity/run_severity_threshold.py -i Data/sample_auto_ulb.csv -o outputs/severite_seuil
```

Exécuter tous les scripts de fréquence à la fois (ou individuellement) :
```bash
python scripts/frequency/run_all_frequency.py -i Data/sample_auto_ulb.csv -o outputs --jobs 2
```

Commandes individuelles de modélisation, de comparaison et d'audit de la fréquence :
```bash
python scripts/frequency/run_frequency_glm_phases.py -i Data/sample_auto_ulb.csv -o outputs/frequence_glm
python scripts/frequency/Run_frequency_gam.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gam
python scripts/frequency/run_frequency_cann.py -i Data/sample_auto_ulb.csv -o outputs/frequence_cann
python scripts/frequency/run_frequency_gam2_checks.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gam2
python scripts/frequency/run_frequency_rf.py -i Data/sample_auto_ulb.csv -o outputs/frequence_rf
python scripts/frequency/run_frequency_gbm.py -i Data/sample_auto_ulb.csv -o outputs/frequence_gbm
python scripts/frequency/run_frequency_nn.py -i Data/sample_auto_ulb.csv -o outputs/frequence_nn
python scripts/frequency/run_frequency_lift.py -i Data/sample_auto_ulb.csv -o outputs/frequence_lift
python scripts/frequency/run_frequency_interpretation.py -i Data/sample_auto_ulb.csv -o outputs/frequence_interpretation
python scripts/frequency/run_frequency_temporal.py -i Data/sample_auto_ulb.csv -o outputs/frequence_temporelle
python scripts/frequency/run_game_audit.py -i Data/sample_auto_ulb.csv -o outputs/game_audit
```

Pour tous les détails sur les classes du projet, le nettoyage CSV, les phases de variables (`ModelingPhase`) et le moteur de tarification (`TechnicalTariffEngine`), consultez la documentation technique dans [`docs/Architecture.md`](docs/Architecture.md).

