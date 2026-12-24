"""Tests du telechargement, avec un faux Yahoo : aucune connexion internet necessaire."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import data


def faux_yahoo(refus):
    """Imite Yahoo : refuse des titres SANS lever d'erreur. refus = {titre: nombre de refus}."""
    restants = dict(refus)

    def download(lot, **options):
        cours = {}
        for t in lot:
            refuse = restants.get(t, 0) > 0
            if refuse:
                restants[t] -= 1
            cours[t] = [np.nan, np.nan] if refuse else [100.0, 101.0]
        return {"Close": pd.DataFrame(cours, index=pd.date_range("2024-01-01", periods=2))}

    return download


class TestTelechargement(unittest.TestCase):
    def charger(self, refus):
        """Telecharge dans un dossier temporaire, sans attendre entre deux essais."""
        with tempfile.TemporaryDirectory() as dossier:
            cache = Path(dossier) / "data" / "cours.csv"
            with (patch("yfinance.download", faux_yahoo(refus)), patch("time.sleep"),
                  patch("builtins.print"), patch.object(data, "CACHE", cache)):
                try:
                    return data.charger_cours()
                finally:
                    self.cache_ecrit = cache.exists()

    def test_les_titres_refuses_sont_redemandes(self):
        cours = self.charger({"AAPL": 1, "KO": 3})
        self.assertEqual(cours.shape[1], sum(map(len, data.SECTEURS.values())))
        self.assertFalse(cours.isna().any().any())
        self.assertTrue(self.cache_ecrit)

    def test_l_etude_s_arrete_s_il_manque_un_titre(self):
        with self.assertRaisesRegex(RuntimeError, "AAPL"):
            self.charger({"AAPL": 99})
        self.assertFalse(self.cache_ecrit)  # un cache incomplet serait reutilise ensuite


if __name__ == "__main__":
    unittest.main()
