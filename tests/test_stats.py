"""Les statistiques de performance, verifiees par simulation."""

import unittest

import numpy as np

from src.stats import resume, sharpe_deflate, sharpe_max_par_chance


class TestStats(unittest.TestCase):

    def test_drawdown_et_rendement(self):
        r = resume(np.array([0.10, -0.50, 0.10]))
        self.assertAlmostEqual(r["drawdown"], -0.50)

    def test_une_perte_des_le_premier_jour_compte(self):
        self.assertAlmostEqual(resume(np.array([-0.20, 0.01]))["drawdown"], -0.20)

    def test_meilleur_sharpe_par_chance(self):
        """La formule doit coller a une simulation de 40 strategies sans talent."""
        rng = np.random.default_rng(6)
        annees = 4
        r = rng.normal(0, 0.01, (400, 40, annees * 252))
        sharpes = r.mean(axis=2) / r.std(axis=2) * np.sqrt(252)
        simule = sharpes.max(axis=1).mean()
        self.assertAlmostEqual(sharpe_max_par_chance(40, annees), simule, delta=0.06)

    def test_plus_on_essaie_moins_on_est_convaincu(self):
        r = np.random.default_rng(7).normal(0.0007, 0.01, 1000)
        self.assertGreater(sharpe_deflate(r, 2), sharpe_deflate(r, 100))


if __name__ == "__main__":
    unittest.main()
