import csv
import json
import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """
    Fija la semilla para reproducibilidad.
    """
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    """
    Crea un directorio si no existe y regresa el Path.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp() -> str:
    """
    Regresa un timestamp compacto útil para nombres de archivos.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data: dict, path: str | Path) -> None:
    """
    Guarda un diccionario como JSON con formato legible.
    """
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def save_csv(rows: list[dict], path: str | Path) -> None:
    """
    Guarda una lista de diccionarios como CSV.
    """
    path = Path(path)
    ensure_dir(path.parent)

    if not rows:
        raise ValueError("No se puede guardar un CSV vacío.")

    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def config_to_serializable(config: dict) -> dict:
    """
    Convierte la configuración en un dict seguro para JSON.
    """
    serializable = {}
    for key, value in config.items():
        if isinstance(value, Path):
            serializable[key] = str(value)
        else:
            serializable[key] = value
    return serializable