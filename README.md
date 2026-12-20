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

**Interprétation** — une anomalie indique un écart aux références. Le support, le protocole
d'acquisition ou la position peuvent aussi produire un score élevé. La spécificité
tumorale reste à évaluer. Le reste du document décrit le modèle et le notebook
de segmentation d'organes historique.

## Audit du modèle officiel

Sources inspectées :

- [Code AutoMICE](https://github.com/namijiang/AutoMICE/tree/548902fe225d4c7cba3062300f6b8a18a6b69266),
  commit `548902fe225d4c7cba3062300f6b8a18a6b69266`.
- [Poids et fiche Hugging Face](https://huggingface.co/namijiang98/AutoMICE/tree/a9be3b6ee66a3786b0bfc7343d05d4f71bab4760),
  révision `a9be3b6ee66a3786b0bfc7343d05d4f71bab4760`.
- [Jiang et al., Bioengineering, 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11673508/),
  DOI : [10.3390/bioengineering11121255](https://doi.org/10.3390/bioengineering11121255).

**Les poids sans contraste ne sont pas identifiés avec certitude dans la release publique.**
L'article distingue les entraînements NACT (native CT, 65 kVp) et CECT (avec contraste,
75 kVp), et évalue le modèle NACT sur un jeu externe à 40 kVp. Hugging Face ne fournit
qu'un `model.pt`, décrit comme la configuration « test4 », sans correspondance explicite
avec NACT ou CECT. Le checkpoint contient `epoch`, `best_acc` et `state_dict`, sans
identifiant du jeu d'entraînement. Le nombre de canaux et les formes des poids ne
permettent pas d'en déduire le contraste.

Il faut obtenir des auteurs la confirmation « test4 = NACT » ou le checkpoint NACT
avec sa configuration. Le notebook peut déjà tester le checkpoint public, mais le
rapport conserve `contrast_status: unconfirmed` ; ses résultats restent exploratoires.
Le code ne présente jamais ce fichier comme un modèle NACT certifié.

L'article décrit un prétraitement expérimental à 0,14 mm et un nettoyage manuel du
support d'immobilisation. La **release logicielle** et la fiche du checkpoint spécifient
0,2 mm. Ce projet suit exactement le preprocessing de cette release, sans nettoyage
manuel ni crop ajouté.

| Réglage | Release officielle et projet |
| --- | --- |
| Architecture | Swin UNETR, 1 canal d'entrée, 8 classes, `feature_size=36` |
| Construction du réseau | Sans `img_size`, `patch_size=2`, `downsample=automice_legacy`, `use_v2=false` |
| Prétraitement | NibabelReader → ajout canal → Spacingd bilinéaire 0,2 mm → clipping/normalisation → tenseur |
| Intensités | [-1000, 5000] HU → [0, 1], après application du slope/intercept NIfTI |
| Orientation | Conservée ; aucune transformation `Orientationd` |
| Fenêtres d'inférence | 128 × 128 × 128, overlap 0,8, fusion gaussienne |
| Batch des fenêtres | 1 pour T4, au lieu de 4 dans le CLI officiel |
| Assemblage des logits | CPU pour limiter la mémoire GPU, au lieu du GPU dans le CLI |
| Précision | FP32 par défaut ; AMP FP16 optionnel, pouvant modifier légèrement les résultats |

Le pipeline, les arguments du constructeur et la table `LABEL_NAMES` sont repris des
petits modules officiels au commit indiqué, avec attribution et copie de leur
[licence Apache-2.0](LICENSE-AutoMICE). Aucun réseau personnalisé n'est réimplémenté :
le constructeur reste `monai.networks.nets.SwinUNETR`.

La release impose MONAI 1.2.0, incompatible avec Python récent. Ce projet utilise
**MONAI 1.5.1 et NumPy 2**, pour le runtime Colab **Python 3.13**.
Les adaptations préservent l'architecture et la séquence de preprocessing :

- `AddChanneld` devient `EnsureChannelFirstd(channel_dim="no_channel")`, ajoutant
  le même axe de canal.
- `img_size`, supprimé du constructeur MONAI, n'est plus transmis. Ce paramètre
  n'effectuait aucun redimensionnement. Le patch embedding de taille 2 et le
  downsampling historique sont explicites, avec `use_v2=false`.
- `AutoMICEPatchMerging`, dans `src/model.py`, conserve exactement le regroupement
  3D de MONAI 1.2, y compris ses doublons historiques. Les versions récentes ont
  corrigé ce regroupement : utiliser directement leur `merging` change les prédictions
  avec les mêmes poids, malgré un chargement strict réussi. L'adaptateur reprend
  uniquement cette opération ; ses couches restent celles de MONAI et sont passées
  au constructeur par son argument natif `downsample`. Le mode YAML est nommé
  `automice_legacy` pour le distinguer du `merging` actuel.
- Les poids doivent passer `load_state_dict(strict=True)` sans modification des clés.
- Le scalaire NumPy `best_acc` est chargé avec `weights_only=True` et une liste
  ciblée de types autorisés. Un alias local reconnaît l'ancien chemin
  `numpy.core.multiarray.scalar`, renommé `numpy._core.multiarray.scalar` dans NumPy 2.

Aucun monkey patch n'est appliqué au runtime. Le chargement est effectué sur CPU,
avant transfert sur GPU. Voir le [constructeur et le regroupement MONAI 1.5.1](https://github.com/Project-MONAI/MONAI/blob/1.5.1/monai/networks/nets/swin_unetr.py).

La reprojection du CLI officiel utilise un zoom fondé sur les dimensions seules.
Ici, elle utilise les **affines physiques** source/cible, au plus proche voisin,
et restaure dimensions, affine, unités, qform et sform d'origine. Le masque est un NIfTI
`uint8` contenant les IDs 0 à 7. Le preprocessing n'effectue ni crop ni redimensionnement
à une taille fixe ; MONAI peut compléter temporairement une petite image aux bords
pour une fenêtre, puis retire ce padding dans ses sorties.

| ID | Organe |
| --- | --- |
| 0 | Fond |
| 1 | Vessie |
| 2 | Poumons |
| 3 | Cœur |
| 4 | Foie |
| 5 | Intestin |
| 6 | Reins |
| 7 | Rate |

## Organisation

```text
configs/default.yaml       # tous les réglages du pipeline
src/config.py              # validation Pydantic du YAML
src/preprocessing/         # chargement, inspection, preprocessing officiel, reprojection
src/model.py               # téléchargement versionné, chargement strict, rapport checkpoint
src/inference.py           # sliding window, mesures de temps/mémoire, sauvegarde et rapport
src/data.py                # liste récursive des NIfTI du Drive monté
src/visualization.py       # superposition interactive dans les trois plans et légende
notebooks/inference.ipynb  # orchestration Colab
tests/                     # tests synthétiques du preprocessing et de l'inférence
requirements.txt           # dépendances pour Colab Python 3.13
```

Les données, résultats, caches et poids sont exclus de Git. Aucun scanner ni checkpoint
n'est distribué dans ce dépôt. Le code adapté d'AutoMICE conserve sa licence Apache-2.0 ;
citer AutoMICE, MONAI et Swin UNETR lors de l'utilisation scientifique des résultats.

## Exécution dans Google Colab

1. Publier ces fichiers dans votre dépôt GitHub pour rendre le clone disponible.
2. Ouvrir [notebooks/inference.ipynb](notebooks/inference.ipynb) dans Colab,
   puis sélectionner **Exécution → Modifier le type d'exécution → GPU T4**.
   Le runtime Python 3.13 actuel est pris en charge.
3. Exécuter la cellule d'installation. Elle conserve exactement la version de
   PyTorch préinstallée en générant une contrainte `torch==<version présente>`,
   y compris le suffixe CUDA éventuel, et utilise les dépendances existantes si
   elles satisfont `requirements.txt`. Aucun paquet audio/vision ni toolkit CUDA
   n'est ajouté. Un conflit de versions provoque une erreur au lieu d'un remplacement
   de PyTorch. La plage demandée est `torch>=2.8,<2.16`, incluant le build
   `2.14.1+cu130` du runtime Colab utilisé ici. La borne supérieure exclut PyTorch
   2.16, dont l'import avec cette version de MONAI a échoué lors des tests locaux.
   Si Colab demande un redémarrage après modification d'une bibliothèque déjà
   importée, redémarrer la session puis reprendre à la cellule suivante.
4. Monter Google Drive. Le dossier d'entrée est
   **`/content/drive/MyDrive/Data/nifti`**, configurable dans `configs/default.yaml`.
   Les NIfTI sont recherchés récursivement dans ce dossier et ses sous-dossiers.
5. Choisir un NIfTI dans la liste déroulante. Le scanner est lu directement depuis
   le Drive monté. Vérifier son rapport géométrique et ses intensités.
6. Télécharger les poids officiels et examiner le rapport du checkpoint.
7. Lancer l'inférence et examiner les superpositions avec les trois curseurs.

Les résultats sont écrits dans `MyDrive/AutoMICE_results/<sous-dossier du scan>/<horodatage>/` :
`<nom>_seg.nii.gz`, un rapport JSON associé et `drive_source.json`.
Le rapport contient configuration, versions, grilles avant/après, avertissements,
volumes par organe, durée et pics mémoire GPU alloué/réservé. Les organes absents
figurent aussi dans le rapport avec un volume nul. Chaque exécution crée un dossier
distinct pour éviter d'écraser les résultats d'un essai précédent.

Les paramètres sont centralisés dans [configs/default.yaml](configs/default.yaml).
En cas de mémoire insuffisante, garder `sw_batch_size: 1` et `output_device: cpu`,
libérer les autres modèles du GPU, puis éventuellement activer `amp: true`.
Le recouvrement officiel de 0,8 est coûteux ; aucune durée T4 n'est présumée avant
mesure. L'assemblage CPU consomme aussi plusieurs Go de RAM selon le volume.

L'affichage réoriente les données en RAS uniquement pour l'inspection, masque le fond
et affiche une couleur par organe avec les proportions physiques des voxels. Pour
les acquisitions obliques, les coupes suivent les axes natifs réorientés, sans
rééchantillonnage orthogonal supplémentaire.

## Vérification locale

Depuis la racine du dépôt, avec Python 3.13 :

```bash
python -m venv .venv
# Linux/macOS : source .venv/bin/activate
# Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Inspection et preprocessing du scanner local, sans télécharger de poids :

```python
from src.config import load_config
from src.preprocessing import preprocess_volume

config = load_config()
prepared = preprocess_volume(
    r"C:\Users\Bapti\Documents\SDI\Projet FDE\src\nifti\23S12\20231220_FES\23S12_20231220_FES_ct.nii.gz",
    config.preprocessing,
)
print(prepared.report)
print(prepared.tensor.shape)
```

Les tests synthétiques couvrent le clipping/normalisation, les coefficients d'intensité
NIfTI, l'espacement, l'absence de crop/réorientation, une reprojection oblique, la
conservation des métadonnées spatiales et les entrées invalides. Un modèle simple
de test vérifie l'assemblage des fenêtres et l'écriture du rapport, sans prétendre
valider la qualité anatomique du réseau préentraîné.

Vérifications de la migration, sur CPU avec Python 3.13.13, PyTorch 2.11.0 puis
2.14.1, MONAI 1.5.1 et NumPy 2.1.3 :

- 11 tests réussis, en activant le contrôle optionnel du checkpoint local.
  Le test du regroupement des voxels protège le comportement historique d'AutoMICE.
- Checkpoint officiel chargé strictement : 35 072 774 paramètres, `epoch=899`,
  `best_acc≈0,893793` (métrique stockée, sans indication NACT/CECT).
  Une passe CPU sur une fenêtre de contrôle 64³ retourne huit canaux finis.
- Comparaison avec l'ancienne pile MONAI 1.3.2 / PyTorch 2.5.1 sur une entrée
  de contrôle 64³ : écart maximal des logits `3,82 × 10⁻⁵` avec PyTorch 2.11
  et `5,34 × 10⁻⁵` avec PyTorch 2.14.1, aucun label différent dans les deux cas.
- Égalité exacte du preprocessing et des affines avec la référence officielle MONAI 1.2
  sur le volume synthétique anisotrope à axes permutés/inversés.
- Schéma du notebook et syntaxe de toutes ses cellules Python validés ; dépendances
  de l'environnement contrôlées avec `uv pip check`.

Le test des poids reste optionnel pour que les tests ordinaires ne téléchargent
aucun checkpoint. Pour l'activer avec un fichier officiel présent localement :

```powershell
$env:AUTOMICE_CHECKPOINT = ".cache/model.pt"
python -m pytest -q
```

Sous Linux : `AUTOMICE_CHECKPOINT=/chemin/model.pt python -m pytest -q`.

Le scanner local a également été prétraité lors de la validation initiale :
300 × 300 × 729, orientation RAS, espacement 0,153896 mm ; sortie
231 × 231 × 561 à 0,2 mm, intensités dans [0, 1]. Intensités originales :
min −1749, max 12873 ; percentiles 1/50/99 : −1064/−996/877 HU.

L'inférence complète sur le scanner réel et les mesures de performance T4 restent
à exécuter dans Colab : aucun GPU CUDA n'est disponible dans cet environnement.

L'étalonnage HU ne peut pas être certifié par les seuls percentiles : vérifier l'air
et les tissus sur vos données et auprès du scanner. Le code avertit notamment lorsque
toutes les valeurs sont positives et ne soustrait jamais arbitrairement 1024.
Les écarts de kV, de positionnement et de bruit doivent être considérés dans
l'évaluation du transfert. Une inspection visuelle est un premier contrôle ; des
annotations indépendantes sont nécessaires pour quantifier la qualité par organe.
