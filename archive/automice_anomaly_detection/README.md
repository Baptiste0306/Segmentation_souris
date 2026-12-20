# Archive AutoMICE et K-Means

Depuis ce dossier, utiliser notebooks/anomaly_detection.ipynb. Les distances aux centroïdes sont sensibles au scanner, au champ couvert et au fond. Le quantile sain ne valide aucune spécificité tumorale.

# Détection d'anomalies sur micro-CT de souris avec AutoMICE

Ouvrir [anomaly_detection.ipynb](notebooks/anomaly_detection.ipynb) dans Colab avec un GPU.
Les dix étapes appellent les fonctions de `src/`. Le dépôt cloné doit contenir cette version.
Les paramètres se trouvent dans [default.yaml](configs/default.yaml), section `anomaly`.

### Données et crops

- **Test** — placer les NIfTI dans `MyDrive/Segmentation_souris/Data/nifti`.
  Les fichiers retenus commencent par 23 et finissent par `_ct.nii` ou `_ct.nii.gz`.
  Les 16 CT locaux de 8 souris mesurent 300 × 300 × 729 voxels à 0,153896 mm.
  Après inspection des projections et de 12 tranches épaisses par CT, le crop XYZ
  est `[28:276, 48:280, 0:729]`. Il conserve les extrémités et une partie du support
  au contact des tissus. Vérifier tout nouveau positionnement.
- **Référence** — [NACT de Rosenhain](https://springernature.figshare.com/ndownloader/files/12981293),
  ZIP de 4,5 Go et conversions Analyze vers NIfTI dans `/content/rosenhain` uniquement.
  Le premier dossier par ordre lexical avec une paire CT140 complète est retenu par souris.
  Mélange avec graine 42, 15 souris pour K-Means et 5 pour la calibration.
  Les dimensions varient. Les marges gauche/droite par axe sont (24,22), (18,22), (0,0)
  voxels, estimées sur le premier CT140. Contrôler les cadres orange des 20 souris
  à l'étape 2 avant de lancer les calculs.

### Calcul et reprise

1. Après le preprocessing AutoMICE, le Swin gelé extrait les cinq sorties brutes
   (36 à 576 canaux, pas de 2 à 32 voxels). Comparer 25 % et 50 % sur le même CT
   puis choisir le recouvrement à l'étape 4. Le temps inclut la fusion CPU et les
   transferts, hors lecture, preprocessing et écriture. Le pic CUDA mesure la mémoire
   allouée par PyTorch. Les mesures déjà enregistrées sont réutilisées.
2. Les fenêtres de 128³ sont complétées à droite par des zéros. Les tokens communs
   sont moyennés en FP32, fond compris. Les grilles XYZC FP16 et leurs affines centrées
   sont dans `MyDrive/Segmentation_souris/anomalies/grids`. Prévoir plusieurs Go libres.
   Relancer les cellules reprend au premier CT incomplet. Les étapes terminées sont
   réutilisées avec les mêmes paramètres et fichiers.
3. Chaque niveau utilise un quota égal par souris, plafonné par la plus petite grille.
   Les cinq K utilisent les mêmes tokens sans normalisation. L'inertie est la somme
   des distances au carré sur tout cet échantillon après les passes de `partial_fit`.
   Les centroïdes, la répartition des souris et les courbes restent dans `kmeans/`.
   Choisir le niveau et K à l'étape 7. Les valeurs 144 et 64 sont des exemples.
4. Sur tous les tokens de validation, le quantile 0,99 des distances euclidiennes
   est calculé par cluster. Sous 100 tokens ou si le quantile local est nul, le
   quantile global prend le relais. Le score est la distance divisée par ce seuil.
   Les cartes continues sont interpolées sur le CT initial, avec zéro hors crop.
   Le curseur affiche les scores strictement supérieurs à 1 par défaut.

**Interprétation** — une anomalie indique un écart aux références. Le support, le protocole d'acquisition et la couverture anatomique peuvent modifier les scores.
