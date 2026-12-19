# Segmentation d'organes de souris avec AutoMICE

Ce projet prépare l'étude de la détection non supervisée de tumeurs dans l'espace latent
d'AutoMICE (Swin UNETR). Cette première étape vérifie uniquement la transférabilité de
la **segmentation des organes** à nos micro-CT sans contraste : 300 × 300 × 729 voxels,
espacement isotropique annoncé de 0,153896 mm, acquisition à 80 kV.

Aucune méthode de détection d'anomalies, aucun entraînement et aucune extraction
d'embeddings ne sont implémentés. Les masques ne constituent pas une détection de tumeurs.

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
| Construction du réseau | `img_size=96`, comme la factory officielle ; ce paramètre ne redimensionne pas le CT |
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

La release impose MONAI 1.2.0, dont l'import échoue sous Python 3.12
(`FileFinder.find_module` supprimé). Ce projet utilise **MONAI 1.3.2** et remplace
uniquement `AddChanneld` par `EnsureChannelFirstd(channel_dim="no_channel")` dans
la séquence de preprocessing, ce qui ajoute le même axe de canal sans modifier la
géométrie ou les intensités. La factory conserve les mêmes arguments et les poids
doivent passer `load_state_dict(strict=True)`. Aucun monkey patch n'est appliqué au runtime.
Le chargement des poids est effectué sur CPU, avant transfert sur GPU.
Le scalaire NumPy `best_acc` exige une liste ciblée de types autorisés avec
`torch.load(weights_only=True)` ; aucun chargement pickle non restreint n'est utilisé.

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
requirements.txt           # dépendances compatibles Python 3.10–3.12
```

Les données, résultats, caches et poids sont exclus de Git. Aucun scanner ni checkpoint
n'est distribué dans ce dépôt. Le code adapté d'AutoMICE conserve sa licence Apache-2.0 ;
citer AutoMICE, MONAI et Swin UNETR lors de l'utilisation scientifique des résultats.

## Exécution dans Google Colab

1. Publier ces fichiers dans votre dépôt GitHub pour rendre le clone disponible.
2. Ouvrir [notebooks/inference.ipynb](notebooks/inference.ipynb) dans Colab,
   puis sélectionner **Exécution → Modifier le type d'exécution → GPU T4**.
   Utiliser un runtime Python 3.10–3.12. La pile MONAI 1.3.2 / NumPy 1.26
   n'est pas prévue ici pour Python 3.13.
3. Exécuter la cellule d'installation, puis **redémarrer la session** et reprendre
   à la cellule suivante. Les extensions torchvision/torchaudio présentes dans Colab
   sont alignées sur la version PyTorch installée.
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

Depuis la racine du dépôt, avec Python 3.10–3.12 :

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

Vérifications effectuées dans cet environnement (CPU, Python 3.12) :

- 9 tests réussis ; schéma du notebook et syntaxe de toutes ses cellules Python validés.
- Égalité exacte des tenseurs et des affines entre le preprocessing officiel MONAI 1.2
  et l'adaptation MONAI 1.3.2 sur un volume synthétique anisotrope à axes permutés/inversés.
  La référence 1.2 a été exécutée dans un processus de contrôle isolé avec son ancien
  mécanisme d'import rétabli ; ce correctif n'est pas utilisé par le projet.
- Checkpoint officiel chargé strictement : 35 072 774 paramètres, `epoch=899`,
  `best_acc≈0,893793` (métrique stockée, sans indication NACT/CECT).
  Une passe CPU sur une fenêtre de contrôle 64³ retourne huit canaux finis.
- Scanner local : 300 × 300 × 729, orientation RAS, espacement 0,153896 mm ;
  sortie prétraitée 231 × 231 × 561 à 0,2 mm, intensités dans [0, 1].
  Intensités originales : min −1749, max 12873 ; percentiles 1/50/99 : −1064/−996/877 HU.
- Affichage des trois plans, curseurs et légende vérifié sur un volume synthétique.

L'inférence complète sur le scanner réel et les mesures de performance T4 restent
à exécuter dans Colab : aucun GPU CUDA n'est disponible dans cet environnement.

L'étalonnage HU ne peut pas être certifié par les seuls percentiles : vérifier l'air
et les tissus sur vos données et auprès du scanner. Le code avertit notamment lorsque
toutes les valeurs sont positives et ne soustrait jamais arbitrairement 1024.
Les écarts de kV, de positionnement et de bruit doivent être considérés dans
l'évaluation du transfert. Une inspection visuelle est un premier contrôle ; des
annotations indépendantes sont nécessaires pour quantifier la qualité par organe.
