"""Registre : charge tous les modeles du dossier `models/` et permet de les recharger a chaud."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from metadata import Metadata, read_metadata
from predictors import BasePredictor, create_predictor

log = logging.getLogger("registry")


class Registry:
    """Contient les modeles charges. `reload()` rescanne le dossier sans redemarrer le serveur."""

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)
        self.meta: dict[str, Metadata] = {}
        self.predictors: dict[str, BasePredictor] = {}
        self.errors: dict[str, str] = {}
        self._lock = threading.Lock()

    def reload(self) -> None:
        """Charge tous les modeles valides. Un modele casse est signale dans `errors` mais ne bloque pas les autres."""
        meta: dict[str, Metadata] = {}
        predictors: dict[str, BasePredictor] = {}
        errors: dict[str, str] = {}
        dirs = sorted(p for p in self.models_dir.iterdir() if p.is_dir()) if self.models_dir.is_dir() else []
        for directory in dirs:
            try:
                m = read_metadata(directory)
                predictor = create_predictor(m, directory)
                predictor.load()
            except Exception as e:  # un modele defectueux ne doit pas empecher les autres de servir
                errors[directory.name] = str(e)
                log.warning("modele %s ignore : %s", directory.name, e)
                continue
            meta[m.name], predictors[m.name] = m, predictor
        with self._lock:  # remplacement d'un bloc : une requete en cours ne voit jamais un etat a moitie charge
            self.meta, self.predictors, self.errors = meta, predictors, errors

    def names(self) -> list[str]:
        return sorted(self.meta)
