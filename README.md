# Segmentation non supervisée sur micro-CT de souris

Le [notebook Colab](notebooks/segmentation_benchmark.ipynb) compare ResNet18 et DINOv3 gelés sur deux souris. Toute la logique se trouve dans `src/`.

## Recalage rigide des cinq souris

Le [notebook de recalage](notebooks/rigid_registration.ipynb) fonctionne indépendamment du benchmark des embeddings. Dans Colab GPU, utiliser une version du dépôt contenant ces fichiers. Vérifier les chemins dans [rigid_registration.yaml](configs/rigid_registration.yaml), lancer les étapes 1–3 et contrôler les sept organes AutoMICE. La référence est **25SSC15**. Les quatre mobiles sont 25SSC21, 25SSC23, 23S1 et 23S3 (CT des acquisitions FDG pour les deux dernières).

Les étapes 4–7 ajustent une transformation par souris, affichent les Dice et ouvrent la comparaison interactive. Modifier `weights` puis reprendre en 4 pour changer les poids. Après redémarrage, relancer 1, 2 et 4–7. Sur Drive, `automice/` conserve les masques natifs par CT et configuration du modèle. Les JSON de `transforms/` contiennent les paramètres, la matrice 4×4 mobile → référence en coordonnées RAS (mm) et les scores. Changer les poids réutilise les segmentations. Une modification de la cohorte nécessite de reprendre en 1.

Les masques sont placés au plus proche voisin sur la grille RAS de référence à 0,2 mm. Le Dice initial utilise les coordonnées physiques NIfTI sans ajustement anatomique. La recherche démarre avec la meilleure des deux positions, identité ou alignement des barycentres pondérés des organes. Elle teste successivement les deux sens de chaque translation et rotation, par pas décroissants. Les rotations XYZ sont appliquées autour du barycentre mobile avant translation. Seuls les masques interviennent, sans changement d’échelle ni déformation.

Le score est la moyenne des Dice binaires pondérée par `weights` (poumons et vessie à parts égales par défaut). Le déplacement conserve dans le dénominateur les voxels sortis du champ. Un organe requis absent bloque le recalage. Un organe de contrôle absent est indiqué N/D et exclu de la moyenne de contrôle. Le cœur, le foie, les reins, l’intestin et la rate permettent d’évaluer la généralisation anatomique. Les Dice dépendent des erreurs d’AutoMICE, de la posture et du remplissage de la vessie. La recherche locale ne garantit pas l’optimum global.

Les coupes axiale, sagittale et coronale sont synchronisées avant et après. Le mode rouge/vert montre les deux CT avec la même fenêtre. Le jaune indique des intensités similaires et élevées. Le mode contours superpose les organes choisis au CT fixe. Le curseur d’opacité agit en mode fusion. Le centrage utilise le barycentre de l’organe fixe.

Après AutoMICE, l’étape 2 applique le masque corporel du K-Means sur les cinq souris. Elle reprend `common.spacing_mm` et `common.body_mask` de [segmentation_benchmark.yaml](configs/segmentation_benchmark.yaml), sans appliquer le crop propre aux 25SSC. Le masque du corps est reprojeté au plus proche voisin sur le CT natif. Tout label extérieur passe à zéro. L’étape 3 permet de comparer la version brute et la version filtrée, notamment pour vérifier que les poumons sont conservés. Le recalage et les Dice utilisent uniquement la version filtrée. Modifier le filtre puis reprendre à l’étape 2 réutilise les prédictions brutes.

## Exécution du benchmark des embeddings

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

Les CT 25SSC sont rééchantillonnés en RAS à 0,2 mm par interpolation linéaire. Le masque corporel est calculé sur le champ complet avant le crop. Les réglages sont dans `common.body_mask`.

1. Le seuil -400 initialise les tissus candidats. Les positions XY présentes sur plus de 85 % de Z sont retirées comme support fixe.
2. Six érosions à six voisins séparent les structures fines. Seule la plus grande composante érodée sert de germe. Aucun filtrage par volume minimal n’est appliqué avant cette érosion.
3. La reconstruction ajoute les voxels candidats ayant au moins **deux voisins directs déjà inclus**, parmi les six voisins 3D. Les ajouts sont simultanés et répétés jusqu’à stabilité. Il n’y a ni dilatation classique ni watershed.
4. Les trous sont remplis dans chaque coupe axiale pour réintégrer les zones sombres enfermées dans le corps. Ce remplissage ne garantit pas de récupérer les cavités ouvertes vers l'extérieur.
5. Le crop commun, défini par `common.crop` en indices XYZ après rééchantillonnage, englobe les masques inspectés avec une petite marge. Il ne crée aucun padding. Une erreur signale si les bornes coupent le masque d'un nouveau CT.

**Validation visuelle avant extraction** — La cellule 2 superpose le masque au CT dans les trois plans. Contrôler le support, la tête, les extrémités et les zones sombres internes. La méthode est heuristique et peut perdre du tissu fin ou conserver des fragments de support. Le CT sauvegardé garde ses intensités. L'affine et le masque restent sur la même grille.

La grille d’embeddings a un pas configurable de 6 voxels, soit 1,2 mm. Les coupes utiles des trois orientations sont calculées une fois par modèle et souris, par batch. Fenêtre fixe [-300, 500], gris en trois canaux, standardisation ImageNet, padding sans étirement anatomique. Aucune normalisation individuelle des CT ou supplémentaire des embeddings.

Seuls les points de grille inclus dans le masque corporel sont extraits et clusterisés. Les zones sombres internes sont conservées lorsqu'elles appartiennent au masque. Le support hors masque prend la valeur d'air -1000 dans les coupes d'entrée pour ne pas influencer le contexte des embeddings. Les masques corporels sont sauvegardés avec les CT. Le nouveau cache distingue ce preprocessing des anciens crops rectangulaires.

- DINOv3 utilise les patches 16 × 16, avec 384 dimensions par vue.
- ResNet18 utilise layer4 avant pooling, avec un stride de 32 et 512 dimensions par vue.
- Chaque point lit la cellule correspondante de la carte spatiale. Les champs récepteurs des modèles diffèrent et plusieurs points voisins peuvent partager un embedding.
- Les trois vues et leur concaténation sont sauvegardées en FP16 avec XYZ, coordonnées physiques et affine. Les temps synchronisés et pics mémoire GPU sont inclus dans chaque NPZ.

## Segmentation non supervisée — K-Means et Potts

Clustering indépendant pour chaque souris et modèle, uniquement sur la concaténation des trois vues (`multi`). MiniBatchKMeans utilise K = [10, 20, 50] et tous les embeddings retenus par le masque corporel. Chaque passage mélange les points puis les parcourt une fois par petits lots avec `partial_fit`, en conservant les mêmes centroïdes. `kmeans_batch` règle la taille des lots et `kmeans_iterations` le nombre de passages complets, fixé à 20 actuellement. Le dernier lot est fusionné avec le précédent s'il contient moins de K points. Une affectation finale donne les labels de tous les points. Centroïdes et labels initiaux sont sauvegardés. Les anciens résultats ajustés sur un sous-échantillon utilisent un cache distinct, et les embeddings existants restent réutilisables.

Potts conserve les centroïdes et minimise approximativement par ICM rouge-noir l’énergie suivante.

**E = somme des distances euclidiennes au carré / s + λ × nombre d’arêtes discordantes**

L’échelle s est la médiane des distances au centroïde le plus proche. Les λ par défaut sont [0, 0.1, 0.5, 1, 2]. Les six voisins sont ceux de la grille à 1,2 mm. Aucun lien ne traverse un point exclu. Il s’agit d’un minimum local, dépendant de l’initialisation. L’énergie par passe et les durées sont enregistrées.

L’affichage présente deux lignes et trois plans, initialement au centre du crop. Six sliders déplacent indépendamment les points de coupe. L’opacité permet de voir le CT seul. Les couleurs restent fixes par identifiant de cluster, sans correspondance anatomique garantie entre souris ou méthodes. Les NIfTI sur la grille CT utilisent le plus proche voisin, puis leurs labels sont mis à zéro hors du masque corporel.

Pour K-Means, l’affichage masque par défaut les composantes 3D à six voisins plus petites que `nombre de voxels portant un label / K × display_min_cluster_fraction`. La fraction vaut 0,05, soit 1/20 de la taille moyenne d’un cluster. Chaque composante de chaque label est filtrée séparément, sans ouverture morphologique ni réaffectation des voxels masqués. La case « Filtrer K-Means » permet de voir les labels bruts. Le filtre reste propre à l’affichage, conserve les couleurs et ne modifie aucun résultat sauvegardé. Potts reste affiché brut. Le volume filtré est conservé en mémoire pour éviter de refaire le traitement à chaque mouvement de slider.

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

Le preprocessing corporel possède une seule implémentation dans `src/preprocessing/body.py`. Ses paramètres sont `threshold`, `stationary_fraction`, `erosion_iterations` et `reconstruction_neighbors`. Les anciens benchmarks de preprocessing et leurs configurations ont été supprimés. Les PNG des étapes retenues pour les souris 15 et 23 sont dans `reports/preprocessing/`, avec le contrôle du crop commun sur les sept 25SSC. Les résultats des anciennes variantes ont été supprimés des rapports. Le rapport indépendant de comparaison des scanners reste dans `reports/domain_shift/`.

Avec deux voisins requis, la reconstruction ne dépasse pas la boîte du germe érodé et peut encore tronquer du tissu. Le remplissage axial rétablit uniquement les trous fermés. Le contrôle visuel reste nécessaire avant extraction. Le changement de configuration crée un cache distinct pour les volumes, embeddings et clusters. Les résultats issus du précédent masque ne sont pas réutilisés pour cette préparation.
