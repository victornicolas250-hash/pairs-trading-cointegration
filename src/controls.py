"""
Les controles : comme en laboratoire, on compare toujours a un temoin.

  - temoin NEGATIF : des donnees ou il n'y a rien a trouver (jours melanges)
  - temoin POSITIF : des paires vraiment cointegrees, fabriquees expres
  - placebo        : la meme strategie avec des paires tirees au sort
"""

import numpy as np

from src.cointegration import T_5PCT, engle_granger
from src.walk_forward import apres_frais, selection_au_hasard, trader


def taux_jours_melanges(X, I, J, nb_melanges, rng):
    """
    Quelle part des paires passe le test quand il n'y a RIEN a trouver ?

    On melange l'ordre des jours, avec le meme melange pour toutes les actions :
      - conserve : les correlations entre actions et la taille des mouvements
      - detruit  : tout retour a la moyenne
    Les paires "cointegrees" qui restent sont donc dues au seul hasard.
    """
    variations = np.diff(X, axis=0)
    taux = []
    for _ in range(nb_melanges):
        melange = np.cumsum(variations[rng.permutation(len(variations))], axis=0)
        _, t, _ = engle_granger(melange, I, J)
        taux.append((t < T_5PCT).mean())
    return np.array(taux)


def persistance(fenetres, saut, rng, nb_bootstrap=4000, bloc=8):
    """
    Une paire cointegree sur 2 ans l'est-elle encore sur les 2 ans SUIVANTS ?
    saut : nombre de fenetres a sauter pour que les deux periodes ne se chevauchent pas.

    Renvoie : taux si elle l'etait, taux si elle ne l'etait pas, les deux effectifs, et
    l'intervalle a 95 % de l'ecart entre les deux taux. Les fenetres voisines se
    ressemblent (elles se chevauchent) : on retire donc au sort des blocs de fenetres
    entiers (bootstrap par blocs), sinon l'intervalle serait trompeusement etroit.
    """
    T = np.array([f["t_toutes"] for f in fenetres])  # (fenetres x paires)
    avant, apres = T[:-saut], T[saut:]
    connue = ~np.isnan(avant) & ~np.isnan(apres)
    etait, netait_pas = connue & (avant < T_5PCT), connue & (avant >= T_5PCT)
    ensuite = apres < T_5PCT

    # par fenetre : [encore cointegrees, cointegrees avant, le deviennent, ne l'etaient pas]
    n = np.array([(etait & ensuite).sum(1), etait.sum(1),
                  (netait_pas & ensuite).sum(1), netait_pas.sum(1)]).T

    ecarts = []
    for _ in range(nb_bootstrap):
        debuts = rng.integers(0, len(n) - bloc + 1, size=len(n) // bloc + 1)
        k = np.concatenate([n[d:d + bloc] for d in debuts]).sum(axis=0)
        ecarts.append(k[0] / k[1] - k[2] / k[3])

    k = n.sum(axis=0)
    return k[0] / k[1], k[2] / k[3], k[1], k[3], np.percentile(ecarts, [2.5, 97.5])


def sharpes_placebo(fenetres, selections, frais_bps, regles, nb_tirages, rng):
    """
    Refait toute l'etude avec des paires tirees au sort, nb_tirages fois.

    Pour aller vite, on trade d'abord TOUTES les paires. Chaque tirage n'est ensuite
    qu'une moyenne de colonnes : gains (jours x paires) @ poids (paires x tirages).
    """
    rendements = {regle: [] for regle in regles}
    for f, choix in zip(fenetres, selections):
        nb_paires = len(f["I"])
        poids = np.zeros((nb_paires, nb_tirages))
        for k in range(nb_tirages):
            poids[selection_au_hasard(f, len(choix), rng), k] = 1 / len(choix)
        for regle in regles:
            net = apres_frais(*trader(f, np.arange(nb_paires), regle), frais_bps)
            rendements[regle].append(net @ poids)

    sharpes = {}
    for regle in regles:
        r = np.concatenate(rendements[regle])  # (jours x tirages)
        sharpes[regle] = r.mean(axis=0) / r.std(axis=0, ddof=1) * np.sqrt(252)
    return sharpes


def simuler_paires(half_life, jours, nb_paires, rng):
    """
    Fabrique des paires VRAIMENT cointegrees (colonnes A puis colonnes B) :
        log(B) = marche au hasard
        log(A) = log(B) + spread, ou le spread revient vers 0 a la vitesse demandee
    """
    garde = 1 - np.log(2) / half_life  # part de l'ecart qui reste le lendemain
    chocs = rng.normal(0, 0.01, (jours, nb_paires))
    spread = np.zeros((jours, nb_paires))
    spread[0] = chocs[0] / np.sqrt(1 - garde ** 2)
    for j in range(1, jours):
        spread[j] = garde * spread[j - 1] + chocs[j]
    log_b = np.cumsum(rng.normal(0, 0.015, (jours, nb_paires)), axis=0)
    return np.hstack([log_b + spread, log_b])


def controle_positif(half_life, rng, periode=504, nb_lots=40, par_lot=50):
    """
    Un resultat negatif ne vaut que si le test SAIT trouver quelque chose. On lui donne
    donc de vraies paires cointegrees, sur deux periodes successives de 2 ans.
    Renvoie : part detectee sur la 1re periode, part redetectee ensuite parmi celles-ci.
    """
    I, J = np.arange(par_lot), np.arange(par_lot) + par_lot
    avant, apres = [], []
    for _ in range(nb_lots):
        X = simuler_paires(half_life, 2 * periode, par_lot, rng)
        avant.append(engle_granger(X[:periode], I, J)[1] < T_5PCT)
        apres.append(engle_granger(X[periode:], I, J)[1] < T_5PCT)
    avant, apres = np.concatenate(avant), np.concatenate(apres)
    return avant.mean(), apres[avant].mean()
