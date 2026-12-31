# Segmentation non supervisée sur micro-CT de souris

Le [notebook Colab](notebooks/segmentation_benchmark.ipynb) compare ResNet18 et DINOv3 gelés sur deux souris. Toute la logique se trouve dans `src/`.

## Exécution

Utiliser un GPU Colab et rendre cette version du dépôt accessible au clone. Les dépendances sont dans [requirements.txt](requirements.txt), compatibles Python 3.13. Pour DINOv3, obtenir l’accès aux [poids ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) et autoriser le secret Colab `HF_TOKEN`.

Les paramètres sont centralisés dans [segmentation_benchmark.yaml](configs/segmentation_benchmark.yaml). Les réglages propres à AutoMICE restent dans [default.yaml](configs/default.yaml).

La configuration contient trois blocs nommés. `common` regroupe les données, le crop et l’extraction des embeddings. `clustering` contient les réglages de segmentation non supervisée K-Means et Potts. `anatomical_analysis` contient le nettoyage des masques d’organes et les réglages du drift anatomique. Le chargement rassemble ces blocs sans modifier les valeurs ni les caches d’embeddings.

| Partie | Contenu |
|---|---|
| 1 | Installation, montage de Drive et configuration |
| 2 | Préparation commune et contrôle des crops |
| 3 | Extraction des embeddings et mesures GPU |
| 4–6 | K-Means, Potts et comparaison interactive |
| 7–8 | AutoMICE et analyse du drift par organe, optionnels |

La référence saine indiquée par l’utilisateur est **25SSC15**. Une seconde souris distincte est tirée avec une graine fixe parmi les CT des identifiants 25SSC uniquement. Le tirage n’implique aucune connaissance de son état. Une acquisition convertie `*_ct.nii(.gz)` est retenue par souris. Les CT sont lus dans `MyDrive/Segmentation_souris/Data/nifti`.

## Préparation et extraction communes

Les CT 25SSC sont rééchantillonnés en RAS à 0,2 mm par interpolation linéaire. Le crop commun est défini en indices XYZ, fin exclue, après ce rééchantillonnage.

```python
CROP = (slice(65, 165), slice(40, 140), slice(50, 350))
```

Il conserve 100 × 100 × 300 voxels, soit 20 × 20 × 60 mm. Ces bornes ont été choisies par inspection des sept CT locaux 25SSC15 et 25SSC21 à 25SSC26. Le crop cible le corps central pour écarter le berceau latéral et supérieur, les grandes bandes noires et les accessoires proches de la tête. Il exclut des régions périphériques et une partie de la tête. Il ne prétend pas conserver le corps entier ni supprimer tout accessoire interne. Les bornes sont dans `common.crop` et ne sont pas validées pour les 23S. Aucun padding n'est ajouté, et des bornes hors volume provoquent une erreur. L'affine conserve les coordonnées d'origine. Vérifier les trois plans en cellule 2 avant extraction. Aucun masque corporel ou seuil d'intensité ne sélectionne les points.

La grille d’embeddings a un pas configurable de 6 voxels, soit 1,2 mm. Les coupes utiles des trois orientations sont calculées une fois par modèle et souris, par batch. Fenêtre fixe [-300, 500], gris en trois canaux, standardisation ImageNet, padding sans étirement anatomique. Aucune normalisation individuelle des CT ou supplémentaire des embeddings.

Tous les points de la grille du crop sont conservés, y compris les régions sombres. Le clustering peut regrouper le fond dans un ou plusieurs clusters, sans identification automatique ni garantie de séparation des tissus. Un reste de support participe également au clustering. Cette version utilise un nouveau cache pour éviter de réutiliser les embeddings précédemment masqués.

- DINOv3 utilise les patches 16 × 16, avec 384 dimensions par vue.
- ResNet18 utilise layer4 avant pooling, avec un stride de 32 et 512 dimensions par vue.
- Chaque point lit la cellule correspondante de la carte spatiale. Les champs récepteurs des modèles diffèrent et plusieurs points voisins peuvent partager un embedding.
- Les trois vues et leur concaténation sont sauvegardées en FP16 avec XYZ, coordonnées physiques et affine. Les temps synchronisés et pics mémoire GPU sont inclus dans chaque NPZ.

## Segmentation non supervisée — K-Means et Potts

Clustering indépendant pour chaque souris et modèle, uniquement sur la concaténation des trois vues (`multi`). MiniBatchKMeans utilise K = [10, 20, 50] et tous les embeddings du crop, fond inclus. Chaque passage mélange les points puis les parcourt une fois par petits lots avec `partial_fit`, en conservant les mêmes centroïdes. `kmeans_batch` règle la taille des lots et `kmeans_iterations` le nombre de passages complets, fixé à 20 actuellement. Le dernier lot est fusionné avec le précédent s'il contient moins de K points. Une affectation finale donne les labels de tous les points. Centroïdes et labels initiaux sont sauvegardés. Les anciens résultats ajustés sur un sous-échantillon utilisent un cache distinct, et les embeddings existants restent réutilisables.

Potts conserve les centroïdes et minimise approximativement par ICM rouge-noir l’énergie suivante.

**E = somme des distances euclidiennes au carré / s + λ × nombre d’arêtes discordantes**

L’échelle s est la médiane des distances au centroïde le plus proche. Les λ par défaut sont [0, 0.1, 0.5, 1, 2]. Les six voisins sont ceux de la grille à 1,2 mm. Aucun lien ne traverse un point exclu. Il s’agit d’un minimum local, dépendant de l’initialisation. L’énergie par passe et les durées sont enregistrées.

L’affichage présente deux lignes et trois plans, initialement au centre du crop. Six sliders déplacent indépendamment les points de coupe. L’opacité permet de voir le CT seul. Les couleurs restent fixes par identifiant de cluster, sans correspondance anatomique garantie entre souris ou méthodes. Les NIfTI sur la grille CT utilisent le plus proche voisin sur tout le crop.

Pour K-Means, l’affichage masque par défaut les composantes 3D à six voisins plus petites que `nombre de voxels du crop / K × display_min_cluster_fraction`. La fraction vaut 0,05, soit 1/20 de la taille moyenne d’un cluster. Avec le crop actuel et K=50, le seuil est 3000 voxels du CT (24 mm³). Chaque composante de chaque label est filtrée séparément, sans ouverture morphologique ni réaffectation des voxels masqués. La case « Filtrer K-Means » permet de voir les labels bruts. Le filtre reste propre à l’affichage, conserve les couleurs et ne modifie aucun résultat sauvegardé. Potts reste affiché brut. Le volume filtré est conservé en mémoire pour éviter de refaire le traitement à chaque mouvement de slider.

## Analyse anatomique — Drift par organe

AutoMICE segmente les deux CT natifs avec son preprocessing historique. Les labels sont projetés sur les CT communs au plus proche voisin. Les masques ouverts, érodés et contours sont contrôlables dans les trois plans. Les seuils morphologiques et volumes minimaux par organe sont configurables. Voir [licence et attribution AutoMICE](LICENSE-AutoMICE).

L’analyse réutilise les embeddings sauvegardés. Elle équilibre les strates souris-organe admissibles et compare les rapports séparation/dispersion dans l’espace complet avec les distances euclidienne, cosinus et euclidienne standardisée. La séparation est la distance entre moyennes. La dispersion est la moyenne des distances des points à leur moyenne, moyennée entre les deux groupes. Une dispersion nulle produit NaN. La standardisation utilise l’écart-type commun de l’échantillon équilibré du masque étudié.

Les PCA interactives sont communes aux groupes comparés, avec variance expliquée et limite de 500 points par organe et souris. Les ellipsoïdes représentent un écart-type dans la projection. Heatmaps et boxplots utilisent les distances avant PCA. Ces comparaisons entre deux animaux sont descriptives et ne constituent pas une estimation populationnelle du décalage entre scanners.

## Reprise et organisation

Avec les sorties Drive, exécuter 1 puis 4–6 pour reprendre le benchmark, sans charger AutoMICE ni les encodeurs. Les paramètres du clustering n’invalident pas les embeddings. Les fichiers d’inférence interrompus sont temporaires. Changer `output` si les CT sources ou le code d’extraction changent. La préparation détecte un changement de taille/date du CT.

- `src/preprocessing/` et `benchmark_data.py` préparent les données et leur géométrie.
- `dino.py` et `benchmark_features.py` extraient les embeddings.
- `clustering.py` et `benchmark_viewer.py` exécutent et affichent le benchmark.
- `benchmark_drift.py`, `anatomy.py`, `statistics.py` et `plots.py` gèrent le parcours anatomique.
- `model.py`, `inference.py` et `visualization.py` conservent AutoMICE comme outil de segmentation.

Lancer `python -m pytest -q` après installation de `requirements-dev.txt`. Les tests couvrent notamment la géométrie, le crop commun, les voisins Potts, l’énergie et la reprise.

L’[ancienne méthode AutoMICE et K-Means](archive/automice_anomaly_detection/README.md) reste archivée. Les données, poids, caches et rapports locaux sont exclus du versionnement.

Le viewer démarre en mode Contours, avec des frontières colorées soulignées de noir sur le CT. Le mode Superposition ajoute le remplissage coloré, et CT seul masque les clusters pour comparer avec l’anatomie.
