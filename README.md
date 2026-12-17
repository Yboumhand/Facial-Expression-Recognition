# Facial Emotion Recognition with CNNs

Three CNN experiments compare facial-expression recognition techniques across CK+, JAFFE, and RAF-DB.

## Overview

The notebooks explore a shared CNN architecture with data augmentation, class weighting, alternative loss functions, and hyperparameter search. The CK+ notebook includes saved experiment outputs; no training rerun is needed to review the results below.

## CK+ results

The chart uses saved validation outputs from [`notebooks/CK+_FER_CNN.ipynb`](notebooks/CK%2B_FER_CNN.ipynb).

![Saved CK+ baseline and loss-function comparison](image.png)

| Experiment | Recorded validation accuracy |
|---|---:|
| Cross-entropy baseline | 89.67% |
| Label smoothing | 92.39% |
| Combined loss with alpha/beta search | 96.74% |

These are exploratory notebook results, not an independent benchmark: the notebook reuses its 20% test split as validation data during early stopping and hyperparameter search. A separate untouched test set is needed for an unbiased final score.

## Notebooks and data

- [`notebooks/CK+_FER_CNN.ipynb`](notebooks/CK%2B_FER_CNN.ipynb) — CK+ loss-function and optimization experiments.
- [`notebooks/JAFFE_FER_CNN.ipynb`](notebooks/JAFFE_FER_CNN.ipynb) — JAFFE experiments.
- [`notebooks/RAFDB_FER_CNN.ipynb`](notebooks/RAFDB_FER_CNN.ipynb) — RAF-DB experiments.
- `datasets/` — dataset files and folders used by the notebooks.

## Quick start

Use Python 3.9 or later, install the dependencies, and launch the notebook you want to explore:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Update dataset paths in a notebook if your local layout differs. Check each dataset's original access and redistribution terms before sharing or reusing its files.

## Limitations

The notebooks are independent experiments with dataset-specific results. The CK+ notebook's split reuse limits the strength of its reported scores; its saved outputs should be treated as exploratory.

## Tech stack

Python · TensorFlow/Keras · NumPy · pandas · scikit-learn · Jupyter

<details>
<summary>Original detailed guide</summary>

# Facial Emotion Recognition (FER) avec CNN

Projet de reconnaissance des émotions faciales utilisant des réseaux de neurones convolutifs (CNN), comparant différentes **fonctions de perte** et techniques d'optimisation sur trois datasets publics.

---

## 📁 Structure du projet

```
projet_FER/
├── notebooks/
│   ├── CK__FER_CNN.ipynb        # Expériences sur le dataset CK+
│   ├── JAFFE_FER_CNN.ipynb      # Expériences sur le dataset JAFFE
│   └── RAFDB_FER_CNN.ipynb      # Expériences sur le dataset RAF-DB
├── datasets/
│   ├── ckextended.csv                 
│   ├── jaffe/                   # Images .tiff organisées par émotion
│   └── RAF-DB DATASET/          # Dossiers train/ et test/ + labels CSV
├── requirements.txt
└── README.md
```

---

## 📊 Datasets utilisés

| Dataset | Type | Classes | Description |
|---------|------|---------|-------------|
| **CK+** (Extended Cohn-Kanade) | CSV (pixels) | 8 émotions | Images 48×48 en niveaux de gris, pixels stockés en chaîne de caractères dans `ckextended.csv` |
| **JAFFE** (Japanese Female Facial Expression) | Images `.tiff` | 7 émotions | 213 images de visages féminins japonais, organisées en dossiers par émotion |
| **RAF-DB** (Real-world Affective Faces Database) | Images + CSV | 7 émotions | Dossiers `train/` et `test/` avec `train_labels.csv` et `test_labels.csv` |

---

## 🧠 Modèle CNN

Architecture commune aux trois notebooks :
- **3 blocs convolutifs** : Conv2D → BatchNormalization → MaxPooling2D → Dropout
- **Tête de classification** : Flatten → Dense(256) → Dropout(0.5) → Dense(num_classes, softmax)
- **Entrée** : images 48×48×1 (niveaux de gris, normalisées entre 0 et 1)
- **Optimiseur** : Adam

---

## ⚖️ Fonctions de perte comparées

| # | Nom | Type | Description |
|---|-----|------|-------------|
| 1 | `SparseCategoricalCrossentropy` | Hard | Loss standard — référence |
| 2 | `LabelSmoothingLoss` (ε=0.1) | Soft | Pénalise l'overconfidence |
| 3 | `FocalLoss` (γ=2) | Hard | Focus sur les classes difficiles/rares |
| 4 | `CenterLoss` (λ=0.003) | Alignment | Resserre les clusters intra-classe |
| 5 | `KLSoftLoss` (T=3) | Soft | Distillation par température |

---

## ⚙️ Techniques utilisées

- **Data Augmentation** : rotation, zoom, flip horizontal, décalage
- **Class Weights** : correction du déséquilibre des classes
- **Callbacks** : `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`
- **Optimisation d'hyperparamètres** 

---

## 🚀 Installation et exécution

### 1. Cloner / décompresser le projet

```bash
unzip projet_FER.zip
cd projet_FER
```

### 2. Créer un environnement virtuel (recommandé)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Préparer les datasets

> ⚠️ Mettre à jour les chemins dans chaque notebook si nécessaire (`ckextended.csv`, `JAFFE_DIR`, etc.)

### 5. Lancer Jupyter

```bash
jupyter notebook
```

Ouvrir le notebook souhaité dans le dossier `notebooks/`.

---


## 📌 Remarques

- Les notebooks sont **indépendants** : chacun peut être exécuté séparément.
- Le notebook **JAFFE** installe automatiquement `optuna` si absent (`subprocess`).
- L'entraînement complet peut prendre plusieurs minutes selon la machine (GPU recommandé).

</details>
