"""Découverte des scanners sur le Google Drive monté par Colab."""
from pathlib import Path


def list_scans(data_dir: str | Path) -> list[Path]:
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Dossier absent : {data_dir}. Vérifier le montage Google Drive.")
    scans = sorted(path for path in data_dir.rglob("*")
                   if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")))
    if not scans:
        raise FileNotFoundError(f"Aucun scanner NIfTI dans {data_dir} et ses sous-dossiers.")
    return scans
