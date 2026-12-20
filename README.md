# DINOv3 sur micro-CT de souris

**Question** — À organe égal, les embeddings varient-ils davantage entre Rosenhain et 23S qu'entre deux animaux du même scanner ? L'étude est descriptive. Aucun apprentissage ni score tumoral.

## Exécution Colab

1. Rendre cette version accessible au clone dans [le notebook unique](notebooks/dinov3.ipynb). Activer un GPU. Demander l'accès aux [poids DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) et autoriser le secret Colab `HF_TOKEN` en lecture. Python 3.13, dépendances dans [requirements.txt](requirements.txt).
2. Monter Drive avec la première cellule. Adapter [dino.yaml](configs/dino.yaml) puis recharger la configuration. Les options de segmentation restent dans [default.yaml](configs/default.yaml). Déposer les CT dans `MyDrive/Segmentation_souris/Data/nifti`. Sélection par numéro de souris puis premier chemin FDG de forme `23S1_20231106_FDG_ct.nii.gz` ou `.nii`. La valeur de `count` s'applique à chaque cohorte, par défaut cinq.
3. Étape 2 — Télécharger [NACT Rosenhain](https://springernature.figshare.com/ndownloader/files/12981293) dans /content/rosenhain, conserver le premier CT140 par identifiant et ses fichiers Bed et Organ1. Prévoir au moins 10 Go temporaires. Aucun scanner Rosenhain sur Drive. [AutoMICE](https://github.com/namijiang/AutoMICE) segmente les 23S dans leur orientation native avec son preprocessing à 0,2 mm et sa fenêtre fixe. Ses masques sont conservés sur Drive. Voir [licence et attribution](LICENSE-AutoMICE).
4. Étape 3 — Parcourir les souris, les trois masques et les trois plans. Vérifier le support, le centrage, les limites des organes et les petits volumes. Suspendre l'exécution si la projection est incorrecte.
5. Étapes 4 et 5 — Le benchmark traite la première souris et conserve le résultat. Temps synchronisé des trois vues, transferts inclus, hors chargement du modèle et écriture. Pic GPU alloué en Mio. Une relance avec cache affiche le temps enregistré. Les fichiers NPZ terminés sont réutilisés par souris.
6. Étape 6 — Choisir dans `cfg.analysis` la vue, les deux souris, le masque PCA et les limites. **Pour réanalyser, exécuter uniquement 1 et 6** après extraction complète. Les CSV des effectifs et ratios et les réglages sont écrits par vue dans le répertoire affiché sous `MyDrive/Segmentation_souris/dinov3`. Une nouvelle analyse de la même vue remplace ses tableaux.

Le cache distingue les paramètres de préparation et d'extraction, hors taille du batch. Si les fichiers source changent sous le même nom, changer les répertoires de travail et de sortie pour éviter un cache périmé.

## De la souris au patch

- [Préparation du rapport](src/domain_shift.py) réutilisée sur tout le corps. Grille RAS isotrope à 0,2 mm, interpolation linéaire du CT et plus proche voisin des labels. Exclusion du support via Bed ou structures fixes sur plus de 85 % de Z, ouverture à 1,2 mm, composante principale et remplissage axial. **Une boîte englobante par souris**, contrôlée contre les [dix bornes du rapport](configs/body_crops.json) en indices XYZ après rééchantillonnage, fin exclue. Les organes ne déterminent jamais le crop. L'extérieur du corps prend la borne basse de la fenêtre.
- [Masques](src/anatomy.py) harmonisés par nom dans Organ1.cls, car la numérotation varie. Ordre AutoMICE de 1 à 7 — vessie, poumons, cœur, foie, intestin, reins, rate. Autres classes à zéro. Ouverture sphérique 3D de 0,4 mm, suppression des composantes à six voisins sous les seuils en mm³, érosion de 0,6 mm. Contour interne = ouvert moins érodé. Les seuils sont des valeurs de départ à contrôler.
- [Extraction](src/dino.py) sur une grille centrée de pas 6 voxels (1,2 mm). Coupes complètes, padding symétrique à un multiple de 16, aucun étirement. Fenêtre fixe [−300, 500] du rapport, gris répliqué et standardisation RGB ImageNet. Aucune mise à l'échelle individuelle. ViT-S/16 gelé en mode évaluation, calcul mixte GPU. Chaque coupe utile est calculée une fois. Lecture du patch contenant le point après padding, sans CLS ni registres. Un patch couvre 3,2 × 3,2 mm et plusieurs points peuvent le partager.
- Chaque NPZ contient les vues FP16 `axial`, `sagittal`, `coronal` (384 chacune), `multi` dans cet ordre (1 152), identifiant, scanner, XYZ recadrés, affine, coordonnées physiques en mm et trois colonnes de labels `opened`, `eroded`, `border`. Même index de ligne pour tous les tableaux. Les mm sont propres au scanner de la souris, sans recalage interindividuel.

## Comment interpréter les comparaisons

[Statistiques](src/statistics.py) dans toutes les dimensions de la vue choisie. Pour deux groupes A et B de moyennes arithmétiques cA et cB, le rapport vaut

**R = d(cA, cB) / ((moyenne d(A, cA) + moyenne d(B, cB)) / 2)**.

Une dispersion nulle produit NaN. Distances euclidienne, 1 − cosinus et euclidienne divisant chaque différence de coordonnée par son écart-type sur l'échantillon équilibré du masque étudié (dimensions constantes neutralisées). Échelle commune aux paires d'une analyse, recalculée par type de masque.

- Tirage reproductible sans remise, même nombre par couple souris-organe admissible pour un masque, limité par la plus petite strate et `samples`. Les strates sous `minimum` figurent avec zéro utilisé dans les effectifs. Les comparaisons entre organes restent internes à une souris. À organe identique, distinguer les paires intra-scanner et inter-scanners.
- `body` compare le corps entier, y compris les points sans organe, à effectif égal par souris. `organs` regroupe à poids égal les organes ouverts présents chez toutes les souris. Comparer les contours et intérieurs sur les mêmes paires disponibles. Les points ouverts incluent les deux.
- [Graphiques](src/plots.py) interactifs. PCA commune aux groupes sélectionnés avant limitation à 500 points par souris et organe. Variance expliquée sur les axes. Ellipsoïdes à un écart-type dans la projection, sans interprétation en intervalle de confiance. Cartes de chaleur et boîtes à moustaches calculées avant PCA. Choisir `same_mouse` pour la matrice entre organes.
- Une hausse systématique de R inter-scanners face aux deux groupes intra-scanner, y compris dans les intérieurs, fragiliserait le transfert. Un écart limité aux contours suggérerait de contrôler les annotations et la résolution. Un écart global disparu sur les organes communs suggérerait un effet du champ couvert. Examiner les deux scanners séparément dans les CSV et confronter les vues avant de conclure.

**Limites** — Cinq animaux par cohorte, paires dépendantes, différences de posture, de champ, de bruit et de protocole. Les orientations Analyze sont inférées. Le masque corporel peut perdre du tissu fin. Les annotations Rosenhain et les prédictions AutoMICE peuvent avoir des biais différents. Un point intérieur peut encore voir une frontière. Une faible séparation des barycentres ne prouve ni équivalence des distributions ni sensibilité tumorale.

## Vérification et historique

Lancer `python -m pytest -q` après installation de `requirements-dev.txt`. Les tests couvrent notamment la géométrie des vues, les masques, la reprise de l'analyse et les graphiques. [Archive AutoMICE et K-Means](archive/automice_anomaly_detection/README.md). Les sorties locales de reports/ sont ignorées par Git.
