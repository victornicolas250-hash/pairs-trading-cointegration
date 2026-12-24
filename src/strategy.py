"""
La regle de trading, appliquee a plusieurs paires en meme temps.

    spread  s = log(A) - beta * log(B)
    z-score z = (s - moyenne) / ecart-type    -> a quel point l'ecart est-il anormal ?

    z <= -2         : spread trop bas  -> on achete A et on vend B   (position +1)
    z >= +2         : spread trop haut -> on vend A et on achete B   (position -1)
    z revenu a 0.5  : l'ecart s'est referme -> on encaisse
    |z| >= 3.5      : l'ecart s'aggrave -> stop-loss
"""

import numpy as np
import pandas as pd

ENTREE, SORTIE, STOP = 2.0, 0.5, 3.5
FENETRE_Z = 60  # jours


def zscore_glissant(spread):
    """Ecart a la moyenne des 60 derniers jours (aujourd'hui compris, jamais demain)."""
    s = pd.DataFrame(spread).rolling(FENETRE_Z)
    return (spread - s.mean().values) / s.std().values


def zscore_fige(spread, nb_jours_formation):
    """Ecart a la moyenne de la periode de formation, qui reste figee ensuite."""
    passe = spread[:nb_jours_formation]
    return (spread - passe.mean(axis=0)) / passe.std(axis=0, ddof=1)


def positions(z):
    """
    Transforme les z-scores (jours x paires) en positions +1, -1 ou 0.

    On avance jour par jour en retenant deux choses pour chaque paire :
      etat   : la position actuelle
      bloque : vrai apres un stop, tant que le spread n'est pas revenu a la normale.
               Sans ce verrou, |z| est encore au-dessus de 2 le lendemain du stop : la
               regle rouvre aussitot la position et le stop ne protege de rien.
    """
    nb_jours, nb_paires = z.shape
    pos = np.zeros((nb_jours, nb_paires))
    etat = np.zeros(nb_paires)
    bloque = np.zeros(nb_paires, dtype=bool)

    for jour in range(nb_jours):
        x = np.nan_to_num(z[jour])  # pas de donnee -> 0 -> on ne garde pas de position
        ecart = np.abs(x)
        bloque = bloque & (ecart > SORTIE)

        entre = (etat == 0) & ~bloque & (ecart >= ENTREE) & (ecart < STOP)
        revenu = (etat != 0) & (etat * x >= -SORTIE)
        stoppe = (etat != 0) & (-etat * x >= STOP)

        etat = np.where(entre, -np.sign(x), etat)
        etat = np.where(revenu | stoppe, 0, etat)
        bloque = bloque | stoppe
        pos[jour] = etat

    pos[-1] = 0  # on solde tout a la fin de la periode
    return pos


def gains(r_a, r_b, beta, pos):
    """
    Rendement brut et volume echange, par jour et par paire.

    Pour 1 $ engage au total, on met 1/(1+|beta|) sur A et |beta|/(1+|beta|) sur B.
    La valeur absolue est essentielle : avec (1 + beta) et un beta de -0.91, on
    diviserait par 0.09, soit un levier cache de x21 sur une seule paire.
    Ces proportions sont supposees retablies chaque jour ; ce petit cout est neglige.

    La position est decidee a la cloture du jour, elle ne gagne donc qu'a partir du
    lendemain : ce decalage d'un jour interdit de tricher avec le futur.
    """
    veille = np.vstack([np.zeros(pos.shape[1]), pos[:-1]])
    brut = veille * (r_a - beta * r_b) / (1 + np.abs(beta))
    echange = np.abs(pos - veille)
    return np.nan_to_num(brut), echange
