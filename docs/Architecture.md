# Architecture du Projet de Tarification Non-Vie

Ce document décrit l'architecture du package `actuarial_pricing` et l'organisation du pipeline de tarification automobile, depuis la lecture et le nettoyage de `Data/Database.csv` jusqu'à la prédiction de la prime pure finale.

---

## 1. Vue d'Ensemble du Pipeline

Le pipeline de tarification suit cinq étapes successives :

1. **Chargement et nettoyage du CSV (`domain/_parsing.py`, `domain/policy.py`, `domain/dataset.py`)** :
   - Lecture des 170 318 polices de `Data/Database.csv` (127 745 contrats d'entraînement `train` observés entre 2021 et 2024 et 42 573 contrats d'évaluation `game`).
   - Réparation automatique des nombres décimaux altérés par des points de séparation de milliers grâce aux fonctions `to_num`, `no_dots` et `reduce_to` (notamment `admi_risk_exposure` avec `limit=2.0`).
   - Normalisation du code postal `geo_postcode_2digits` sur 2 chiffres (`6000 -> 60`).
   - Forçage systématique de `outcome = None` pour toutes les lignes où `purpose == "game"`.
2. **Séparation et inspection du portefeuille (`PolicyDataset`)** :
   - Découpage en deux sous-ensembles `train_ds` et `game_ds` via `split_by_purpose()`.
   - Identification automatique des variables explicatives constantes ou entièrement manquantes via `degenerate_columns()`.
3. **Prétraitement et analyse exploratoire (`preprocessing/` et `analytics/`)** :
   - Plafonnement de l'âge des conducteurs dans `[18, 80]` (`DriverAgeCapper`), regroupement des modalités catégorielles jamais vues à l'entraînement (`CategoryHarmonizer`) et imputation médiane des valeurs manquantes (`MissingValueImputer`) tout en conservant les indicateurs `flg_driv_m_age`, `flg_veh_age` et `flg_missing_ycf`.
   - Étude des dépendances entre variables (corrélation de Spearman, V de Cramér, ACP) et choix du seuil d'écrêtement des grands sinistres (`select_extreme_claim_threshold`).
4. **Modélisation séparée en binôme (`modeling/frequency/` et `modeling/severity/`)** :
   - **Étudiant 1 (Fréquence)** : modélise le nombre de sinistres sur l'ensemble des contrats d'entraînement en intégrant la durée d'exposition via `offset = log(exposition)`.
   - **Étudiant 2 (Sévérité)** : modélise le coût moyen par sinistre sur le sous-ensemble des contrats sinistrés (`claim_number >= 1`) en pondérant chaque observation par `claim_number`.
   - Évaluation hors échantillon par validation croisée (`cross_validate_model`), courbes de concentration et de Lorenz (`compute_lift_metrics`, `compute_ordered_lorenz_curve`) et stabilité temporelle (`evaluate_temporal_stability`).
5. **Calcul de la prime pure et de la prime technique (`pricing/tariff.py`)** :
   - Assemblage des prédictions de fréquence et de sévérité dans `TechnicalTariffEngine` selon la formule `prime_pure = frequence * severite` (avec prise en charge optionnelle d'une couche de grands sinistres et d'un facteur de calibration global).

```text
src/actuarial_pricing/
├── __init__.py
├── domain/                  # Structures de données et nettoyage CSV
│   ├── __init__.py
│   ├── _parsing.py          # Fonctions de nettoyage (to_num, no_dots, reduce_to)
│   ├── exceptions.py        # Exceptions personnalisées et ModelingPhase
│   ├── primitives.py        # ClaimOutcome, VehicleSpec, DriverProfile
│   ├── policy.py            # PolicyRecord (contrat d'assurance individuel)
│   └── dataset.py           # PolicyDataset (collection de polices et vues NumPy)
├── preprocessing/           # Transformateurs de variables explicatives
│   ├── __init__.py
│   └── transformers.py      # DriverAgeCapper, CategoryHarmonizer, MissingValueImputer
├── analytics/               # Analyse exploratoire et valeurs extrêmes
│   ├── __init__.py
│   ├── correlation.py       # Spearman, V de Cramér et ACP
│   └── extremes.py          # Seuil de grand sinistre (excès moyen, indice de Hill)
├── modeling/                # Modélisation de la fréquence et de la sévérité
│   ├── __init__.py
│   ├── base.py              # ActuarialModel, FrequencyModel, SeverityModel, phases
│   ├── validation.py        # Validation croisée, courbes de Lorenz et stabilité
│   ├── frequency/           # Dossier Étudiant 1 : Modèles de fréquence
│   │   ├── __init__.py
│   │   ├── baseline.py      # BaselineExposureFrequencyModel (fonctionnel)
│   │   ├── glm.py           # PoissonGLMFrequencyModel (squelette à compléter)
│   │   ├── gam.py           # GAMFrequencyModel (squelette à compléter)
│   │   ├── random_forest.py # RandomForestFrequencyModel (squelette à compléter)
│   │   ├── gbm.py           # GBMFrequencyModel (squelette à compléter)
│   │   └── neural_net.py    # NeuralNetFrequencyModel (squelette à compléter)
│   ├── severity/            # Dossier Étudiant 2 : Modèles de sévérité
│   │   ├── __init__.py
│   │   ├── baseline.py      # BaselineMeanSeverityModel (fonctionnel)
│   │   ├── glm.py           # GammaGLMSeverityModel (squelette à compléter)
│   │   ├── gam.py           # GAMSeverityModel (squelette à compléter)
│   │   ├── random_forest.py # RandomForestSeverityModel (squelette à compléter)
│   │   ├── gbm.py           # GBMSeverityModel (squelette à compléter)
│   │   └── neural_net.py    # NeuralNetSeverityModel (squelette à compléter)
│   └── families.py          # Façade ré-exportant les 12 classes de modèles
└── pricing/                 # Assemblage du tarif technique
    ├── __init__.py
    └── tariff.py            # TechnicalTariffEngine
```

---

## 2. Structure des Données (`domain/`)

### 2.1 Nettoyage CSV (`_parsing.py`)

Certaines valeurs décimales de `Data/Database.csv` contiennent plusieurs points de séparation de milliers (par exemple `"10.020.533.881"` pour une exposition de `1.0020533881` ou `"444.860.264"` pour une longitude de `4.44860264`). Le module `_parsing.py` répare ces valeurs à l'aide de trois fonctions :

- `to_num(val)` : convertit une chaîne en flottant ou renvoie `None` si la chaîne vaut `""`, `"NA"`, `"NaN"`, `"NULL"` ou comporte plusieurs points.
- `no_dots(val)` : supprime tous les points de la chaîne puis appelle `to_num`.
- `reduce_to(val, limit)` : récupère l'entier `y = no_dots(val)`, calcule la plus petite puissance de 10 permettant de ramener la valeur sous le plafond `limit` (`exp = max(math.ceil(math.log10(y / limit)), 0)`), et renvoie `y / (10 ** exp)`.

Règles appliquées lors de la lecture d'une ligne CSV :
- **`admi_risk_exposure`** : `parse_exposure` tente d'abord `to_num(raw)`, puis appelle `reduce_to(raw, limit=2.0)` si la chaîne contient plusieurs points.
- **`geo_postcode_2digits`** : converti en entier via `to_num`, puis ramené sur 2 chiffres par division entière `val // 100` lorsque le code postal comporte 4 chiffres (`6000 -> 60`, compris dans `[10, 99]`).
- **Contrat d'évaluation (`purpose == "game"`)** : l'attribut `outcome` est systématiquement forcé à `None`.

### 2.2 Objets Métier (`primitives.py` et `policy.py`)

Toutes les structures de données sont des dataclasses immuables (`frozen=True`) qui valident leurs attributs dès l'initialisation via `_rep_ok()` :

- **`ClaimOutcome`** : regroupe la sinistralité observée sur la garantie étudiée :
  - `claim_number: int` (`>= 0`) : nombre de sinistres (`claim_nb_tpl_md`).
  - `claim_amount: float` (`>= 0.0`, nul lorsque `claim_number == 0`) : coût total des sinistres en euros (`claim_amt_cut_tpl_md`).
  - `average_severity` : renvoie le coût moyen par sinistre `claim_amount / claim_number` si `claim_number >= 1`, et `None` sinon.
  - `cap_and_floor(floor, cap)` : renvoie un nouveau `ClaimOutcome` dont le coût par sinistre est borné dans `[floor, cap]`.
- **`VehicleSpec`** et **`DriverProfile`** : contiennent les caractéristiques techniques et d'usage du véhicule (`veh_age`, `veh_power`, `veh_value`, `veh_weight`, `veh_seats`, `veh_fuel`, `veh_make`, `veh_type`, `veh_use`, `veh_years_claim_free`) ainsi que le profil des conducteurs (`driv_m_age`, `driv_y_age`, `driv_y_add_flg`).
- **`PolicyRecord`** : représente un contrat annuel complet identifié par `policy_id`, avec son échantillon (`purpose` égal à `"train"` ou `"game"`), son année de souscription (`admi_risk_year`), sa durée d'exposition (`admi_risk_exposure`), l'ancienneté du contrat (`cont_seniority`), le véhicule, le conducteur, la zone postale à 2 chiffres (`geo_postcode_2digits`) et le résultat de sinistralité (`outcome`).

### 2.3 Portefeuille de Polices (`PolicyDataset`)

La classe `PolicyDataset` stocke une collection ordonnée de `PolicyRecord` sans doublon d'identifiant `policy_id` :

- **Vues NumPy en lecture seule** : `column_array(col_name)` extrait n'importe quelle variable ou cible sous forme d'un tableau NumPy 1D mis en cache et verrouillé en lecture seule (`writeable = False`) afin d'empêcher toute modification accidentelle des données.
- **Découpage et filtrage** :
  - `split_by_purpose()` sépare le portefeuille en `(train_ds, game_ds)`.
  - `filter_positive_claims()` renvoie un nouveau `PolicyDataset` restreint aux polices ayant subi au moins un sinistre (`claim_number >= 1`).
  - `subset_by_indices(indices)` extrait un sous-échantillon selon une liste d'indices (utilisé notamment par la validation croisée).
- **Détection des colonnes dégénérées** : `degenerate_columns()` inspecte les variables explicatives et renvoie l'ensemble (`frozenset[str]`) des colonnes constantes, nulles ou intégralement manquantes sur le sous-échantillon courant (par exemple `veh_years_claim_free`, `driv_y_age` et `driv_y_add_flg` sur les premières tranches de l'année 2021).

---

## 3. Prétraitement et Exploration (`preprocessing/` et `analytics/`)

### 3.1 Prétraitement sans Fuite de Données (`preprocessing/transformers.py`)

Les transformateurs héritent de `FeatureTransformer`. Ils s'ajustent uniquement sur les données d'entraînement via `fit(train_ds)` et produisent un nouveau `PolicyDataset` via `transform_dataset(dataset)` :

- **`DriverAgeCapper(min_age=18, max_age=80)`** : ramène l'âge du conducteur principal (`driv_m_age`) et du jeune conducteur éventuel (`driv_y_age`) dans l'intervalle `[18, 80]`.
- **`CategoryHarmonizer()`** : enregistre l'ensemble des modalités observées à l'entraînement pour `veh_make`, `veh_fuel`, `veh_type` et `veh_use`. Lors de la transformation d'un nouveau jeu (`game` ou pli de validation), toute modalité inconnue est remplacée par `"_OTHER_OR_UNSEEN_"`.
- **`MissingValueImputer()`** : calcule sur l'échantillon d'entraînement la médiane des années sans sinistre (`veh_years_claim_free`) et de l'âge du jeune conducteur (`driv_y_age`), puis remplace les valeurs manquantes tout en conservant intact l'indicateur `flg_missing_ycf` calculé avant imputation.
- **Indicateurs de plafonnement et de valeurs manquantes** : les fonctions `extract_flg_driv_m_age`, `extract_flg_veh_age`, `extract_flg_missing_ycf` et `extract_capping_and_missingness_indicators` fournissent les variables indicatrices binaires `0.0 / 1.0` associées aux valeurs extrêmes ou manquantes.

### 3.2 Analyse Exploratoire et Seuils Extrêmes (`analytics/`)

- **Corrélations et colinéarité (`analytics/correlation.py`)** :
  - `compute_spearman_matrix(dataset, numerical_cols)` calcule la matrice de corrélation des rangs de Spearman entre variables numériques.
  - `compute_cramers_v_matrix(dataset, categorical_cols, n_bins=5)` calcule la matrice d'association du V de Cramér dans `[0, 1]` entre variables catégorielles et variables numériques discrétisées par quantiles.
  - `run_pca_diagnostics(dataset, numerical_cols, n_components)` effectue une Analyse en Composantes Principales sur les variables numériques centrées-réduites et renvoie les valeurs propres, parts de variance expliquée, contributions (`loadings`) et indices de conditionnement.
- **Seuil d'écrêtement des grands sinistres (`analytics/extremes.py`)** :
  - `select_extreme_claim_threshold(dataset, candidate_thresholds)` calcule l'excès moyen empirique et l'estimateur de Hill sur une grille croissante de seuils en euros et renvoie dans `ExtremeThresholdDiagnostics` le seuil présentant la meilleure stabilité de queue.

---

## 4. Organisation de la Modélisation en Binôme (`modeling/frequency/` et `modeling/severity/`)

### 4.1 Classes Mères `FrequencyModel` et `SeverityModel` (`modeling/base.py`)

Tous les modèles héritent de la classe abstraite immuable `ActuarialModel`, qui vérifie les données d'entrée, retire automatiquement les colonnes dégénérées (`dataset.degenerate_columns()`) avant d'appeler `_fit_impl`, et contrôle que les prédictions retournées par `_predict_impl` sont finies et strictement positives :

- **`FrequencyModel`** (classe mère de tous les modèles de l'Étudiant 1) :
  - `_prepare_training_subset(dataset)` conserve **toutes les polices** d'entraînement (avec ou sans sinistre).
  - Fournit `_exposure(dataset)`, `_log_exposure_offset(dataset)` et `_total_log_offset(dataset)` pour intégrer `offset = log(exposition)` dans l'estimation et la prédiction du nombre attendu de sinistres `frequence_annuelle * exposition`.
- **`SeverityModel`** (classe mère de tous les modèles de l'Étudiant 2) :
  - `_prepare_training_subset(dataset)` filtre automatiquement le jeu d'entraînement via `dataset.filter_positive_claims()` afin de ne conserver que les polices vérifiant `claim_number >= 1`.
  - Fournit `_observed_average_severity(dataset)` (`claim_amount / claim_number`) et `_severity_weights(dataset)` pour pondérer chaque police sinistrée par son nombre de sinistres `claim_number`.
  - Propose l'option `model_value_ratio=True` permettant de modéliser le ratio `severite / veh_value` puis de remultiplier par `veh_value` en prédiction.

### 4.2 Les 3 Phases de Variables (`ModelingPhase`)

L'énumération `ModelingPhase` organise la construction progressive du tarif en trois blocs de variables cumulables via `cumulative_phase_features(phase)` :

1. **`ModelingPhase.PHASE_1_DRIVER_VEHICLE`** : caractéristiques a priori du conducteur et du véhicule (`driv_m_age`, `driv_y_age`, `driv_y_add_flg`, `veh_age`, `veh_power`, `veh_value`, `veh_weight`, `veh_seats`, `veh_fuel`, `veh_make`, `veh_type`, `veh_use`).
2. **`ModelingPhase.PHASE_2_CONTRACT_HISTORY`** : ajout de l'historique contractuel (`cont_seniority`, `veh_years_claim_free`).
3. **`ModelingPhase.PHASE_3_GEOGRAPHIC`** : ajout de la zone géographique (`geo_postcode_2digits`).

Les modèles peuvent également recevoir un `base_model` entraîné lors d'une phase précédente afin d'utiliser ses prédictions en offset logarithmique séquentiel, ainsi que les variables de contrôle `admi_risk_year`, `flg_driv_m_age`, `flg_veh_age` et `flg_missing_ycf`.

### 4.3 Répartition des Fichiers entre les Deux Étudiants

Les sous-packages `modeling/frequency/` et `modeling/severity/` sont totalement indépendants pour éviter tout conflit Git. Les deux modèles de référence (`baseline.py`) sont déjà implémentés et fonctionnels ; les 10 autres fichiers sont des squelettes propres (`< 120` lignes) où il suffit de compléter `_fit_impl` et `_predict_impl` :

| Famille de modèle | Étudiant 1 : `modeling/frequency/` | Étudiant 2 : `modeling/severity/` | État actuel |
| :--- | :--- | :--- | :--- |
| **Modèle de référence** | `baseline.py` (`BaselineExposureFrequencyModel`) | `baseline.py` (`BaselineMeanSeverityModel`) | Fonctionnel |
| **GLM** | `glm.py` (`PoissonGLMFrequencyModel`) | `glm.py` (`GammaGLMSeverityModel`) | Squelette à compléter |
| **GAM** | `gam.py` (`GAMFrequencyModel`) | `gam.py` (`GAMSeverityModel`) | Squelette à compléter |
| **Forêt aléatoire** | `random_forest.py` (`RandomForestFrequencyModel`) | `random_forest.py` (`RandomForestSeverityModel`) | Squelette à compléter |
| **Gradient Boosting** | `gbm.py` (`GBMFrequencyModel`) | `gbm.py` (`GBMSeverityModel`) | Squelette à compléter |
| **Réseau de neurones** | `neural_net.py` (`NeuralNetFrequencyModel`) | `neural_net.py` (`NeuralNetSeverityModel`) | Squelette à compléter |

Le fichier `modeling/families.py` est une simple façade de ré-export regroupant ces 12 classes.

---

## 5. Moteur de Tarification (`pricing/tariff.py`)

La classe immuable `TechnicalTariffEngine` combine un modèle de fréquence entraîné (`freq_model: FrequencyModel`) et un modèle de sévérité entraîné (`sev_model: SeverityModel`) pour produire les prédictions tarifaires sur n'importe quel `PolicyDataset` non vide :

- **Mode standard (sans couche de grands sinistres)** :
  - `predict_frequency(dataset)` renvoie le nombre attendu de sinistres `frequence = freq_model.predict(dataset)`.
  - `predict_severity(dataset)` renvoie le coût moyen attendu `severite = sev_model.predict(dataset)`.
  - `predict_technical_premium(dataset)` calcule `prime_technique = calibration_factor * frequence * severite` (où `prime_pure = frequence * severite` lorsque `calibration_factor == 1.0`).
- **Mode avec couche de grands sinistres (`propensity_model` et `excess_sev_model` fournis)** :
  - Lorsque les sinistres ont été écrêtés à un seuil lors de l'entraînement de `sev_model`, on peut fournir conjointement un modèle de propension à dépasser le seuil (`propensity_model`) et un modèle de sévérité d'excès (`excess_sev_model`).
  - `predict_severity(dataset)` renvoie alors `severite_totale = severite_base + propension * severite_exces`.
  - `predict_technical_premium(dataset)` calcule `prime_technique = calibration_factor * frequence * (severite_base + propension * severite_exces)`.
- **Recalibration** :
  - `with_recalibrated_factor(new_factor)` renvoie une nouvelle instance de `TechnicalTariffEngine` avec un facteur multiplicatif d'équilibre global mis à jour (`new_factor > 0.0`).
