# Apprentissage par Renforcement pour le Trading Algorithmique

## 📋 Vue d'ensemble du projet

Ce projet combine le **Deep Learning** et le **Reinforcement Learning** pour développer des agents de trading algorithmique intelligents. L'objectif est de créer des modèles capables de prendre des décisions d'achat/vente optimales sur les données boursières de la **Bourse de Casablanca (CSE)**, en particulier l'action **ATW.MA (Attijariwafa Bank)**.

Le projet implémente et compare plusieurs algorithmes de Reinforcement Learning (PPO, A2C, DQN) combinés à des architectures Deep Learning modernes (CNN, LSTM, Transformer) pour la représentation des états financiers.

---

## 📊 Structure du projet

```
DL + RL/
├── README.md                          # Ce fichier
├── ADH.ipynb                          # Analyse et développement avec PPO/A2C/DQN
├── ATW.ipynb                          # Analyse statistique et EDA des données ATW.MA
├── IAM.ipynb                          # Modèles Deep Learning avancés (LSTM, Transformer)
├── MNG.ipynb                          # Gestion de portefeuille et backtesting
└── Etat de Art/                       # Dossier des références et état de l'art
    ├── etat-de-art-dl-ppo.ipynb      # État de l'art : DL + PPO
    └── state_of_art_code.ipynb        # Codes de référence
```

### 📝 Description des notebooks

#### **1. ATW.ipynb** - Analyse Exploratoire et Prétraitement
- **Objectif** : Réaliser une analyse exploratoire complète (EDA) des données historiques
- **Contenu** :
  - Chargement et nettoyage des données depuis Investing.com (2018-2025)
  - Harmonisation des formats (séparateurs décimaux, volumes en K/M/B)
  - Calcul des variables financières (rendements, volatilité roulante)
  - Normalisation Min-Max Scaler
  - Analyse statistique (moyenne, volatilité, skewness, kurtosis, test ADF)
  - Visualisations : évolution des prix, moyennes mobiles (MA20, MA50)
  - Découpage temporel (apprentissage avant 2023, test après)

#### **2. ADH.ipynb** - Agents de Reinforcement Learning
- **Objectif** : Implémentation et comparaison d'agents RL
- **Contenu** :
  - Implémentation d'environnement de trading personnalisé (Gymnasium)
  - Entraînement de trois agents : **PPO**, **A2C**, **DQN**
  - Utilisation de Stable-Baselines3
  - Comparaison des performances
  - Backtesting sur données de test
  - Métriques : ROI, Sharpe Ratio, Maximum Drawdown (MDD)
  - Généralisation : fonctionne avec n'importe quelle action CSE

#### **3. IAM.ipynb** - Modèles Deep Learning
- **Objectif** : Développer des extracteurs de caractéristiques avancés
- **Contenu** :
  - Modèles LSTM (Long Short-Term Memory) pour séries temporelles
  - Architecture Transformer pour capture des dépendances long-terme
  - Réseaux de neurones convolutifs (CNN) pour patterns spatiaux
  - Entraînement et évaluation sur données financières
  - Intégration avec l'environnement de trading

#### **4. MNG.ipynb** - Gestion de Portefeuille
- **Objectif** : Optimisation et backtesting de stratégies de trading
- **Contenu** :
  - Allocation dynamique du portefeuille
  - Métriques de performance avancées
  - Analyse de la courbe d'équité
  - Comparaison avec des benchmarks (buy-and-hold, etc.)
  - Visualisations des résultats

---

## 💾 Données

Les données sont stockées dans le dossier Google Drive suivant :
[https://drive.google.com/drive/folders/1ZAmJjZha3yidXPyUAj0dR7t26xZTUV0u?usp=sharing](https://drive.google.com/drive/folders/1ZAmJjZha3yidXPyUAj0dR7t26xZTUV0u?usp=sharing)

### 📥 Format des données
- **Source** : Investing.com (version française)
- **Fréquence** : Quotidienne (daily)
- **Période** : 2018-2025
- **Devise** : Dirham marocain (MAD)
- **Variables** : Open, High, Low, Close, Volume
- **Actions disponibles** : Toutes les actions cotées à la CSE

### ⚙️ Préparation des données
1. Télécharger les fichiers CSV depuis Google Drive
2. Placer les fichiers dans un dossier `data/` du projet
3. Le notebook ATW.ipynb traite automatiquement :
   - Séparateurs décimaux européens
   - Volumes en notation K/M/B
   - Format de dates non-standard
   - Tri chronologique

---

## 🔧 Installation et Configuration

### Prérequis
- Python 3.8+
- Jupyter Notebook ou JupyterLab
- Accès à Google Drive

### Packages requis
```bash
pip install numpy pandas torch tensorflow
pip install gymnasium stable-baselines3
pip install scikit-learn matplotlib seaborn
pip install scipy statsmodels
```

### Ou installation depuis requirements.txt
```bash
pip install -r requirements.txt
```

---

## 🚀 Utilisation

### Exécution des notebooks
1. Ouvrir Jupyter Notebook/Lab dans le répertoire du projet
2. Exécuter les notebooks dans cet ordre recommandé :
   - **ATW.ipynb** (EDA et prétraitement)
   - **IAM.ipynb** (modèles Deep Learning)
   - **ADH.ipynb** (agents RL)
   - **MNG.ipynb** (gestion et backtesting)

### Généralisation à d'autres actions CSE
Le code est généralisé pour fonctionner avec n'importe quelle action :
1. Télécharger le CSV correspondant depuis Google Drive
2. Modifier le nom du fichier dans le notebook
3. Les données seront automatiquement prétraitées

---

## 📈 Architecture générale complète

### Pipeline de traitement

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    PIPELINE COMPLET DE TRADING ALGO                      │
└─────────────────────────────────────────────────────────────────────────┘

                            DATA MANAGEMENT
                           ─────────────────
                    (Mapping, Nettoyage, Feature Eng., Normalisation)
                                    ↓
┌──────────────────────────────────────────────────────────────────────────┐
│                                                                           │
│  1️⃣ DATA MANAGEMENT              2️⃣ DEEP LEARNING   3️⃣ EMBEDDING         │
│     ────────────────              ──────────────────   ──────────────     │
│  • Mapping (CSV → DF)             • LSTM             • Feature Extraction │
│  • Nettoyage des données          • CNN              • Dimensionality     │
│  • Feature Engineering            • Transformer      • Reduction          │
│  • Normalisation Min-Max          • Dense Layers     • State Representation│
│                                                                           │
└──────────────────────────────────────────────────────────────────────────┘
                            ↓
┌──────────────────────────────────────────────────────────────────────────┐
│                                                                           │
│  4️⃣ REINFORCEMENT LEARNING       5️⃣ ACTION              6️⃣ DÉCISION       │
│     ──────────────────────        ──────────           ──────────        │
│  • PPO (Policy Optimization)      • Position           🔷 ACHAT         │
│  • A2C (Actor-Critic)             • Quantity           🔷 VENTE         │
│  • DQN (Q-Learning)               • Order Type         🔷 ATTENTE       │
│  • Policy Learning                • Risk Management    (Hold)           │
│                                                                           │
└──────────────────────────────────────────────────────────────────────────┘
```

### Phase 1️⃣ : Data Management (Notebooks ATW.ipynb)
**Préparation rigoureuse des données pour l'apprentissage**

| Étape | Opération | Détails |
|-------|-----------|---------|
| **Mapping** | Harmonisation des colonnes | Open, High, Low, Close, Volume |
| **Nettoyage** | Traitement des données brutes | Séparateurs décimaux, volumes (K/M/B), dates |
| **Feature Engineering** | Création de variables financières | Returns, Volatilité, Moyennes mobiles, RSI, MACD |
| **Normalisation** | Mise à l'échelle Min-Max | Intervalle [0,1] pour stabilité numérique |

**Résultat** : Données propres et normalisées prêtes pour l'apprentissage

---

### Phase 2️⃣ : Deep Learning (Notebook IAM.ipynb)
**Extraction des caractéristiques haute-dimensionnelles**

| Architecture | Rôle | Avantages |
|-------------|------|----------|
| **LSTM** | Capture les dépendances séquentielles | Mémoire long-terme pour séries temporelles |
| **CNN** | Détecte les patterns spatiaux | Extraction efficace de features locales |
| **Transformer** | Apprentissage des dépendances long-distance | Mécanismes d'attention global |
| **Dense Layers** | Compression finale des features | Représentation dense et compacte |

**Entrée** : Séquence de prix/volumes normalisés  
**Sortie** : Vecteur de features haute-dimensionnelles

---

### Phase 3️⃣ : Embedding (EMB)
**Réduction dimensionnelle de l'espace de représentation**

- Diminue la dimensionalité des features
- Améliore la convergence de l'agent RL
- Crée une représentation de l'état plus robuste
- Réduit le bruit et les artefacts

**Résultat** : État compact pour le Reinforcement Learning

---

### Phase 4️⃣ : Reinforcement Learning (Notebook ADH.ipynb)
**Apprentissage d'une politique de trading optimale**

#### Algorithmes comparés :

| Agent | Approche | Caractéristiques |
|-------|----------|-----------------|
| **PPO** | Policy Gradient | Proximal Policy Optimization - Stable et robuste |
| **A2C** | Actor-Critic | Avantage temporel - Rapide à entraîner |
| **DQN** | Q-Learning | Apprentissage par valeur - Exploite l'expérience |

**Entrée** : État (features du jour + historique)  
**Sortie** : Q-values ou logits de politique  
**Entraînement** : Maximisation du rendement cumulatif

---

### Phase 5️⃣ : Action
**Génération des signaux de trading**

```
Policy RL → Logits/Q-values → Sélection Action
                                    ↓
                    ┌───────────────┼───────────────┐
                    ↓               ↓               ↓
                 ACHAT            VENTE          ATTENTE
                (Buy)            (Sell)          (Hold)
```

**Actions possibles** :
- **ACHAT (0)** : Ouvrir position longue
- **VENTE (1)** : Fermer position ou shorter
- **ATTENTE (2)** : Conserver position ou attendre

**Paramétrisation** :
- Taille de position (% du portefeuille)
- Type d'ordre (marché, limite, etc.)
- Niveaux de stop-loss et take-profit

---

### Phase 6️⃣ : Décisions de Trading
**Exécution et évaluation de la stratégie**

```
         Action
           ↓
      ┌────┴────┐
      ↓         ↓
    VENTE    ACHAT      Les décisions du RL sont appliquées
      ↓         ↓       directement au marché simulé
      └────┬────┘       (backtesting) ou réel
           ↓
      ✅ Exécution
           ↓
      📊 Métriques (ROI, Sharpe, MDD, etc.)
           ↓
      🔄 Feedback vers l'agent RL
```

**Evaluation** :
- Rendement réalisé
- Risque (drawdown)
- Coût de transaction
- Reward pour l'entraînement RL

---

### Flux global complet

```
Données historiques (CSV)
       ↓
├─ MAPPING → Harmonisation colonnes
├─ NETTOYAGE → Suppression erreurs
├─ FEATURES → Calcul variables financières
└─ NORMALISATION → Min-Max [0,1]
       ↓
    DL MODEL
  (LSTM/CNN/TF)
    Feature Extraction (Embedding)
       ↓
    RL AGENT
   (PPO/A2C/DQN)
   Policy Learning
       ↓
  ACTION SELECTION
   (Buy/Sell/Hold)
       ↓
  MARKET EXECUTION
   Backtesting/Live
       ↓
  PERFORMANCE METRICS
 (ROI, Sharpe, MDD, etc.)
       ↓
   📈 RESULTATS FINAUX
```

---

### Architecture détaillée par notebook

**[ATW.ipynb]** → Data Management + Normalisation
↓
**[IAM.ipynb]** → Deep Learning + Embedding
↓
**[ADH.ipynb]** → RL Agent (PPO/A2C/DQN)
↓
**[MNG.ipynb]** → Backtesting + Métriques

---

### Points clés de l'architecture

✅ **Séparation claire des responsabilités** : Chaque phase est bien définie  
✅ **Modularité** : Les composants peuvent être swappés indépendamment  
✅ **Validation temporelle** : Pas de lookahead bias, test pur  
✅ **Normalisation rigoureuse** : Stabilité numérique garantie  
✅ **Comparaison équitable** : Trois RL algo testés dans les mêmes conditions

---

## 🎯 Objectifs et méthodologie

### Objectifs principaux
1. **Prédire** les mouvements futurs des prix avec Deep Learning
2. **Optimiser** les décisions de trading avec Reinforcement Learning
3. **Évaluer** la robustesse des stratégies en backtesting
4. **Comparer** différents algorithmes (PPO, A2C, DQN)

### Méthodologie
- **Validation temporelle** : Test sur données futures (après 2023)
- **Pas de lookahead bias** : Aucune information future utilisée
- **Normalisation rigoureuse** : Min-Max Scaler pour stabilité numérique
- **Métriques robustes** : ROI, Sharpe Ratio, Maximum Drawdown

---

## 📊 Métriques de performance

Les agents sont évalués selon les indicateurs clés :

| Métrique | Description |
|----------|-------------|
| **ROI** | Rendement sur investissement (%) |
| **Sharpe Ratio** | Rendement ajusté au risque |
| **MDD** | Maximum Drawdown (plus grande perte) |
| **Win Rate** | Pourcentage de transactions gagnantes |
| **Profit Factor** | Gains totaux / Pertes totales |

---

## 🔬 Technologies utilisées

### Deep Learning
- **TensorFlow/Keras** : Construction de modèles
- **LSTM** : Capture des dépendances séquentielles
- **Transformer** : Mécanismes d'attention pour long-terme
- **CNN** : Détection de patterns visuels

### Reinforcement Learning
- **Gymnasium** : Environnement de trading
- **Stable-Baselines3** : Implémentations d'algorithmes
  - **PPO** (Proximal Policy Optimization)
  - **A2C** (Advantage Actor-Critic)
  - **DQN** (Deep Q-Network)

### Analyse financière
- **Pandas** : Manipulation de séries temporelles
- **Numpy** : Calculs numériques
- **Scikit-learn** : Normalisation et métriques
- **Matplotlib/Seaborn** : Visualisations

---

## 📚 Références

Pour plus de détails sur la méthodologie et les résultats, voir le rapport accompagnant ce projet (en anglais et français).

### Concepts clés
- **PPO** : Algorithme de policy gradient proximal pour RL
- **A2C** : Combinaison actor-critic avec advantage
- **DQN** : Apprentissage par valeur pour Q-learning profond
- **LSTM** : Réseaux de mémoire long-court terme
- **Transformer** : Architecture basée sur l'attention

---

## 🤝 Contribution

Pour ajouter de nouvelles fonctionnalités ou améliorer le code :
1. Créer une branche pour votre contribution
2. Implémenter vos changements
3. Tester sur les données fournies
4. Créer une pull request

---

## 📝 Notes importantes

- **Données historiques** : Télécharger depuis le Google Drive fourni
- **Seed aléatoire** : Défini à 42 pour reproductibilité
- **Normalisation** : Min-Max Scaler de 0 à 1 (crucial pour stabilité)
- **Backtesting** : Respecte la validation temporelle stricte
- **Pas de surapprentissage** : Données de test totalement hors-échantillon

---

## 📧 Support et questions

Pour toute question sur le projet, consultez :
- Les commentaires détaillés dans chaque notebook
- Le rapport accompagnant
- La documentation de Stable-Baselines3 et Gymnasium

---

**Dernière mise à jour** : Janvier 2026  
**Projet** : Deep Learning + Reinforcement Learning pour Trading Algorithmique  
**Données** : Bourse de Casablanca (CSE), 2018-2025
