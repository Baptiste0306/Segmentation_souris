"""Un seul CT140 par animal. Les volumes de référence restent sur le disque Colab."""
from pathlib import Path
import re
import shutil
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile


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
