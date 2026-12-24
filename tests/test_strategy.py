"""Les erreurs classiques d'un backtest, verrouillees une par une."""

import unittest

import numpy as np
import pandas as pd

from src.strategy import gains, positions
from src.walk_forward import tester_fenetres, trader


class TestPositions(unittest.TestCase):

    def test_entree_puis_sortie(self):
        z = np.array([[0.0], [-2.5], [-1.0], [-0.2], [0.0]])
        self.assertEqual(positions(z)[:, 0].tolist(), [0, 1, 1, 0, 0])

    def test_le_stop_ne_rouvre_pas_le_lendemain(self):
        """Apres un stop, on attend le retour a la normale avant de re-entrer."""
        z = np.array([[0.0], [2.5], [3.6], [3.0], [2.8], [0.2], [2.5], [0.0]])
        self.assertEqual(positions(z)[:, 0].tolist(), [0, -1, 0, 0, 0, 0, -1, 0])

    def test_tout_est_solde_a_la_fin(self):
        z = np.full((10, 3), 2.5)
        self.assertTrue((positions(z)[-1] == 0).all())


class TestGains(unittest.TestCase):

    def test_pas_de_levier_cache_avec_beta_negatif(self):
        """A et B font +1 % : sans levier, le gain ne peut pas depasser 1 %."""
        un_pct = np.full((3, 1), 0.01)
        brut, _ = gains(un_pct, un_pct, np.array([-0.91]), np.ones((3, 1)))
        self.assertAlmostEqual(brut[1, 0], 0.01)

    def test_la_position_ne_gagne_que_le_lendemain(self):
        pos = np.array([[1.0], [0.0], [0.0]])
        r_a = np.array([[0.10], [0.02], [0.05]])
        brut, _ = gains(r_a, np.zeros((3, 1)), np.array([1.0]), pos)
        np.testing.assert_allclose(brut[:, 0], [0, 0.01, 0])

    def test_un_aller_retour_paie_deux_fois_les_frais(self):
        pos = np.array([[0.0], [1.0], [1.0], [0.0]])
        zeros = np.zeros((4, 1))
        _, echange = gains(zeros, zeros, np.array([1.0]), pos)
        self.assertEqual(echange.sum(), 2)


class TestPasDeTricheAvecLeFutur(unittest.TestCase):

    def test_changer_le_futur_ne_change_pas_le_passe(self):
        """On modifie les cours a partir d'un jour donne : tout ce qui precede doit rester
        identique. C'est le test le plus important d'un backtest."""
        rng = np.random.default_rng(5)
        jours = pd.bdate_range("2010-01-01", periods=504 + 126)
        cours = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (630, 5)), axis=0)),
                             index=jours, columns=["KO", "PEP", "PG", "WMT", "COST"])
        jour = 504 + 70
        modifie = cours.copy()
        modifie.iloc[jour:] *= np.exp(np.cumsum(rng.normal(0, 0.05, (630 - jour, 5)), axis=0))

        avant, apres = tester_fenetres(cours)[0], tester_fenetres(modifie)[0]
        np.testing.assert_array_equal(avant["t"], apres["t"])
        toutes = np.arange(len(avant["I"]))
        for regle in ("glissant", "fige"):
            gain, volume = trader(avant, toutes, regle)
            gain_modifie, volume_modifie = trader(apres, toutes, regle)
            self.assertGreater(volume[:70].sum(), 0)  # on verifie qu'il y a bien des trades
            np.testing.assert_allclose(gain[:70], gain_modifie[:70], atol=1e-12)
            np.testing.assert_allclose(volume[:70], volume_modifie[:70])


if __name__ == "__main__":
    unittest.main()
