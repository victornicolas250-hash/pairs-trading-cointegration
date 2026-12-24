"""Le test maison est-il juste, et detecte-t-il ce qu'il doit detecter ?"""

import unittest

import numpy as np
from statsmodels.tsa.stattools import coint

from src.cointegration import T_5PCT, engle_granger
from src.controls import simuler_paires


class TestEngleGranger(unittest.TestCase):

    def test_identique_a_statsmodels(self):
        """Meme statistique t que la bibliotheque de reference."""
        rng = np.random.default_rng(1)
        X = np.cumsum(rng.normal(0, 0.01, (504, 10)), axis=0)
        I, J = np.arange(5), np.arange(5) + 5
        _, t, _ = engle_granger(X, I, J)
        for k in range(5):
            attendu = coint(X[:, I[k]], X[:, J[k]], maxlag=1, autolag=None)[0]
            self.assertAlmostEqual(t[k], attendu, places=8)

    def test_environ_5_pct_de_fausses_alertes(self):
        """Sur des marches au hasard independantes, le test se trompe ~5 % du temps."""
        rng = np.random.default_rng(2)
        I, J = np.arange(50), np.arange(50) + 50
        alertes = [engle_granger(np.cumsum(rng.normal(0, 0.01, (504, 100)), axis=0), I, J)[1] < T_5PCT
                   for _ in range(60)]
        self.assertAlmostEqual(np.mean(alertes), 0.05, delta=0.015)

    def test_trouve_une_vraie_cointegration(self):
        """Un spread qui revient en 5 jours doit etre detecte presque a coup sur."""
        X = simuler_paires(half_life=5, jours=504, nb_paires=50, rng=np.random.default_rng(3))
        _, t, _ = engle_granger(X, np.arange(50), np.arange(50) + 50)
        self.assertGreater((t < T_5PCT).mean(), 0.95)

    def test_retrouve_la_half_life(self):
        """Sur un long historique, la half-life estimee est proche de la vraie."""
        X = simuler_paires(half_life=10, jours=5000, nb_paires=50, rng=np.random.default_rng(4))
        _, _, half_life = engle_granger(X, np.arange(50), np.arange(50) + 50)
        self.assertAlmostEqual(np.median(half_life), 10, delta=1)


if __name__ == "__main__":
    unittest.main()
