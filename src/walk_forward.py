"""
Walk-forward : on avance dans le temps comme un vrai gerant.

    |------- formation : 504 jours (2 ans) -------|--- trading : 126 jours (6 mois) ---|
      1. tester toutes les paires, fixer beta       3. trader ces paires avec ce beta
      2. choisir les meilleures

Puis on avance de 6 mois et on recommence. Mises bout a bout, les periodes de trading
donnent 20 ans de resultats ou chaque decision a ete prise AVANT de connaitre la suite.
"""

import numpy as np

from src.cointegration import T_5PCT, engle_granger, paires_meme_secteur
from src.strategy import FENETRE_Z, gains, positions, zscore_fige, zscore_glissant

FORMATION, TRADING = 504, 126
HALF_LIFE_MIN, HALF_LIFE_MAX = 2, 40  # jours : ni du bruit, ni un retour trop lent
MAX_PAIRES = 20


def tester_fenetres(cours, formation=FORMATION, trading=TRADING):
    """Etape 1 : decoupe l'historique et teste toutes les paires sur chaque formation."""
    X = np.log(cours.values)
    R = cours.pct_change(fill_method=None).values
    paires = paires_meme_secteur(cours.columns)
    fenetres = []

    for debut in range(formation, len(X) - trading + 1, trading):
        fin = debut + trading
        passe = X[debut - formation:debut]

        # on ignore les actions qui n'etaient pas encore cotees au debut de la formation
        cotee = ~np.isnan(passe).any(axis=0)
        garde = np.flatnonzero(cotee[paires[:, 0]] & cotee[paires[:, 1]])
        I, J = paires[garde].T
        beta, t, half_life = engle_granger(passe, I, J)

        t_toutes = np.full(len(paires), np.nan)  # NaN = paire pas encore cotee
        t_toutes[garde] = t

        fenetres.append({
            "dates": cours.index[debut:fin],
            "passe": passe,                     # log-prix de la formation
            "X": X[debut - formation:fin],      # log-prix de la formation et du trading
            "R": R[debut:fin],                  # rendements pendant le trading
            "I": I, "J": J, "beta": beta, "t": t, "half_life": half_life,
            "t_toutes": t_toutes,
        })
    return fenetres


def choisir_paires(f, ordre, maximum=MAX_PAIRES):
    """
    Prend les paires dans l'ordre donne. Une action ne sert que dans une seule paire :
    deux paires qui partagent un titre ne sont pas deux paris independants.
    """
    deja_prises, choix = set(), []
    for p in ordre:
        if len(choix) == maximum:
            break
        a, b = f["I"][p], f["J"][p]
        if a not in deja_prises and b not in deja_prises:
            choix.append(p)
            deja_prises |= {a, b}
    return choix


def selection_cointegration(f):
    """Etape 2 : les paires les plus cointegrees, dont le spread revient assez vite."""
    bonnes = ((f["t"] < T_5PCT) & (f["beta"] > 0)
              & (f["half_life"] > HALF_LIFE_MIN) & (f["half_life"] < HALF_LIFE_MAX))
    candidates = np.flatnonzero(bonnes)
    return choisir_paires(f, candidates[np.argsort(f["t"][candidates])])


def selection_au_hasard(f, combien, rng):
    """Placebo : le meme nombre de paires, tirees au sort dans les memes secteurs."""
    candidates = rng.permutation(np.flatnonzero(f["beta"] > 0))
    return choisir_paires(f, candidates, maximum=combien)


def trader(f, choix, regle):
    """
    Etape 3 : gains et volumes echanges des paires choisies, pendant le trading.
    regle : "glissant" (moyenne des 60 derniers jours) ou "fige" (moyenne de la formation)
    """
    I, J, beta = f["I"][choix], f["J"][choix], f["beta"][choix]
    spread = f["X"][:, I] - beta * f["X"][:, J]
    n = len(f["R"])  # nombre de jours de trading
    if regle == "glissant":
        z = zscore_glissant(spread[-(n + FENETRE_Z):])[-n:]
    else:
        z = zscore_fige(spread, len(spread) - n)[-n:]
    return gains(f["R"][:, I], f["R"][:, J], beta, positions(z))


def portefeuille(fenetres, selections, regle):
    """
    Rendement brut et volume echange, jour par jour, a poids egal entre les paires.
    Les deux sont renvoyes separement pour essayer plusieurs niveaux de frais.
    """
    bruts, volumes = [], []
    for f, choix in zip(fenetres, selections):
        if not choix:  # aucune paire retenue : on reste en cash
            aucun_gain = np.zeros(len(f["R"]))
            bruts.append(aucun_gain)
            volumes.append(aucun_gain)
            continue
        brut, echange = trader(f, choix, regle)
        bruts.append(brut.mean(axis=1))
        volumes.append(echange.mean(axis=1))
    return np.concatenate(bruts), np.concatenate(volumes)


def apres_frais(brut, volume, frais_bps):
    """frais_bps : cout en points de base (0.01 %) de chaque montant achete ou vendu."""
    return brut - volume * frais_bps / 10_000
