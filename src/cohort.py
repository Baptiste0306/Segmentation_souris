"""Un seul CT140 par animal. Les volumes de référence restent sur le disque Colab."""
from pathlib import Path
import random
import re
import shutil
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

import nibabel as nib
import numpy as np

from src.config import AnomalyConfig
from src.data import list_scans

Cohort = dict[str, list[Path]]


def download_reference(url: str, folder: Path) -> Path:
    archive = folder / "native.zip"
    if is_zipfile(archive):
        return archive
    partial = archive.with_suffix(".part")
    for address in dict.fromkeys([url, "https://ndownloader.figshare.com/files/12981293"]):
        try:
            with urlopen(address, timeout=120) as response, partial.open("wb") as target:
                shutil.copyfileobj(response, target, 1024**2)
        except URLError as error:
            print(address, error)
            continue
        if is_zipfile(partial):
            return partial.replace(archive)
        print("ZIP invalide", address)
    raise ValueError("Téléchargement NACT incomplet.")


def select_pairs(names: list[str]) -> dict[str, str]:
    """Premier temps disponible, avec image et en-tête."""
    pairs = {}
    files = set(names)
    for name in sorted(names):
        match = re.search(r"/(M\d+)_[^/]+/CT140\.hdr$", name)
        if match and name[:-3] + "img" in files:
            pairs.setdefault(match[1], name[:-3])
    if len(pairs) != 20:
        raise ValueError(f"20 souris CT140 attendues, trouvé {len(pairs)}.")
    return pairs


def convert_reference(archive: ZipFile, prefix: str, output: Path) -> None:
    for suffix in ("hdr", "img"):
        with archive.open(prefix + suffix) as source, output.with_suffix("." + suffix).open("wb") as target:
            shutil.copyfileobj(source, target)
    image = nib.load(output.with_suffix(".hdr"))
    volume = nib.Nifti1Image(np.asarray(image.dataobj), image.affine)
    volume.header.set_xyzt_units("mm")
    temp = output.with_suffix(".tmp.nii")
    nib.save(volume, temp)
    temp.replace(output)


def list_test_scans(folder: Path) -> list[Path]:
    tests = [p for p in list_scans(folder)
             if p.name.startswith("23") and p.name.lower().endswith(("_ct.nii", "_ct.nii.gz"))]
    if not tests or len({p.name for p in tests}) != len(tests):
        raise ValueError("CT 23 absents ou noms en double.")
    return tests


def load_cohort(cfg: AnomalyConfig) -> Cohort:
    tests = list_test_scans(cfg.test_dir)
    folder = Path("/content/rosenhain")
    folder.mkdir(exist_ok=True, parents=True)
    mice = []
    with ZipFile(download_reference(cfg.url, folder)) as archive:
        for mouse, prefix in select_pairs(archive.namelist()).items():
            path = folder / f"{mouse}.nii"
            if not path.exists():
                convert_reference(archive, prefix, path)
            mice.append(path)
    random.Random(cfg.seed).shuffle(mice)
    groups = {"train": mice[:15], "validation": mice[15:], "test": tests}
    for group, paths in groups.items():
        print(group, [p.name for p in paths])
    return groups
