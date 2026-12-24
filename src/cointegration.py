"""
Test de cointegration d'Engle-Granger, applique a toutes les paires d'un coup.

L'idee : deux actions sont cointegrees si leur ecart (le "spread") finit toujours par
revenir vers sa moyenne, meme si chaque prix, pris seul, se promene au hasard.
"""

import itertools

import numpy as np
from statsmodels.tsa.adfvalues import mackinnoncrit

from src.data import SECTEURS

# Seuil a 5 % du test (table de MacKinnon, 2 series, avec constante) : environ -3.34.
# Une statistique t plus negative que ce seuil equivaut a "p-value < 0.05".
T_5PCT = mackinnoncrit(N=2, regression="c")[1]


def paires_meme_secteur(colonnes):
    """Liste des paires (numero de colonne de A, numero de colonne de B)."""
    numero = {ticker: i for i, ticker in enumerate(colonnes)}
    return np.array([(numero[a], numero[b])
                     for liste in SECTEURS.values()
                     for a, b in itertools.combinations(liste, 2)
                     if a in numero and b in numero])


def engle_granger(X, I, J):
    """
    X    : log-prix, tableau (jours, actions)
    I, J : numeros de colonne de A et de B, pour chaque paire
    Renvoie, pour chaque paire : beta, statistique t, half-life (en jours).

    Pour chaque paire, trois calculs :
      1. log(A) = alpha + beta * log(B) + e        -> beta, et le spread e
      2. de[j] = g * e[j-1] + d * de[j-1] + bruit  -> le spread revient-il ?
         g negatif : un spread trop haut a tendance a redescendre.
         t = g / erreur-type de g. Tres negatif = cointegration.
      3. half-life = temps pour parcourir la moitie du chemin de retour.

    Astuce de vitesse : une regression n'a besoin que de sommes de produits. On calcule
    ces sommes une seule fois pour toutes les actions (tableau M), puis on les combine :
        somme (Ua - beta*Ub)(Va - beta*Vb)
            = M[a,a] - beta * (M[a,b] + M[b,a]) + beta^2 * M[b,b]
    Le resultat est identique a statsmodels.coint, verifie dans tests/.
    """
    X = X - X.mean(axis=0)
    C = X.T @ X
    beta = C[I, J] / C[J, J]

    # trois series par action : niveau de la veille, variation de la veille, variation du jour
    dX = np.diff(X, axis=0)
    series = np.hstack([X[1:-1], dX[:-1], dX[1:]])
    M = series.T @ series
    n = X.shape[1]
    NIVEAU, VEILLE, JOUR = 0, 1, 2

    def somme(u, v):
        bloc = M[u * n:(u + 1) * n, v * n:(v + 1) * n]
        return bloc[I, I] - beta * (bloc[I, J] + bloc[J, I]) + beta ** 2 * bloc[J, J]

    s11, s22, s12 = somme(NIVEAU, NIVEAU), somme(VEILLE, VEILLE), somme(NIVEAU, VEILLE)
    s1y, s2y, syy = somme(NIVEAU, JOUR), somme(VEILLE, JOUR), somme(JOUR, JOUR)

    # --- regression du test : solution des moindres carres a deux variables
    det = s11 * s22 - s12 ** 2
    g = (s22 * s1y - s12 * s2y) / det
    d = (s11 * s2y - s12 * s1y) / det
    variance_bruit = (syy - g * s1y - d * s2y) / (len(series) - 2)
    t = g / np.sqrt(variance_bruit * s22 / det)

    # --- half-life : variation du jour = lambda * niveau de la veille
    lam = s1y / s11
    half_life = np.full(len(lam), np.inf)  # lambda >= 0 : le spread ne revient pas
    half_life[lam < 0] = -np.log(2) / lam[lam < 0]

    return beta, t, half_life
