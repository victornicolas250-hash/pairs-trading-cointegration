"""
Mesurer une performance, et surtout savoir si elle peut etre due a la chance.
"""

import numpy as np
from scipy.stats import kurtosis, norm, skew

JOURS_PAR_AN = 252


def resume(r):
    """
    Resume une serie de rendements quotidiens.

    t (statistique de Student) = Sharpe * racine(nombre d'annees).
    En dessous de 2 environ, on ne peut pas distinguer le resultat de zero.
    """
    annees = len(r) / JOURS_PAR_AN
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(JOURS_PAR_AN)
    capital = np.cumprod(1 + r)
    sommet = np.maximum.accumulate(np.maximum(capital, 1))
    return {
        "sharpe": sharpe,
        "t": sharpe * np.sqrt(annees),
        "rendement": capital[-1] ** (1 / annees) - 1,
        "volatilite": r.std(ddof=1) * np.sqrt(JOURS_PAR_AN),
        "drawdown": (capital / sommet - 1).min(),
    }


def sharpe_max_par_chance(nb_essais, annees):
    """
    Meilleur Sharpe attendu quand on essaie plusieurs strategies SANS AUCUN talent.

    Sur T annees, le Sharpe d'une strategie nulle fluctue autour de 0 avec un ecart-type
    de 1/racine(T). Plus on fait d'essais, plus le meilleur est flatteur.
    Formule : Bailey et Lopez de Prado, The Deflated Sharpe Ratio (2014).
    """
    euler = 0.5772156649
    maximum = ((1 - euler) * norm.ppf(1 - 1 / nb_essais)
               + euler * norm.ppf(1 - 1 / (nb_essais * np.e)))
    return maximum / np.sqrt(annees)


def sharpe_deflate(r, nb_essais):
    """
    Deflated Sharpe Ratio : confiance (entre 0 et 1) que le resultat n'est pas le simple
    "meilleur de nb_essais tirages chanceux". On exige en general plus de 0.95.
    Tient compte de l'asymetrie et des queues epaisses des rendements.
    """
    n = len(r)
    sharpe = r.mean() / r.std(ddof=1)  # par jour, non annualise
    seuil = sharpe_max_par_chance(nb_essais, n / JOURS_PAR_AN) / np.sqrt(JOURS_PAR_AN)
    incertitude = np.sqrt((1 - skew(r) * sharpe
                           + (kurtosis(r, fisher=False) - 1) / 4 * sharpe ** 2) / (n - 1))
    return norm.cdf((sharpe - seuil) / incertitude)
