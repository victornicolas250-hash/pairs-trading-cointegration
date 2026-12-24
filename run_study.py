"""
Lance toute l'etude et enregistre les figures du README :  python run_study.py

Six questions, une fonction pour chacune :
  1. Combien de paires "cointegrees" trouve-t-on, compare au pur hasard ?
  2. Une paire cointegree le reste-t-elle ensuite ?
  3. La strategie gagne-t-elle de l'argent, frais compris ?
  4. Choisir par cointegration fait-il mieux que choisir au hasard ?
  5. Le resultat depend-il des durees choisies ?
  6. Le backtest vedette de la premiere version resiste-t-il au nombre d'essais ?
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

# Nos matrices sont petites : plusieurs fils de calcul se genent et ralentissent tout.
# Ce reglage n'a d'effet que s'il est fait AVANT d'importer numpy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from src import figures
from src.cointegration import T_5PCT, engle_granger
from src.controls import controle_positif, persistance, sharpes_placebo, taux_jours_melanges
from src.data import charger_cours
from src.stats import resume, sharpe_deflate, sharpe_max_par_chance
from src.strategy import STOP, gains, zscore_glissant
from src.walk_forward import (FORMATION, TRADING, apres_frais, portefeuille,
                              selection_cointegration, tester_fenetres)

GRAINE = 2026  # memes tirages au sort a chaque lancement, donc memes chiffres
FRAIS = 5  # points de base sur chaque montant echange (courtage + ecart achat/vente)
NB_MELANGES = 100  # par fenetre
NB_TIRAGES = 1000
REGLES = {"glissant": "z-score sur 60 jours glissants", "fige": "z-score fige (formation)"}

# Configurations essayees dans la premiere version du projet : 4 regles sur Visa /
# Mastercard, puis 2 regles sur 18 autres paires. C'est un minimum (question 6).
NB_ESSAIS = 4 + 2 * 18


def titre(texte):
    print(f"\n=== {texte} ===")


def afficher(nom, r):
    s = resume(r)
    print(f"  {nom:<30} Sharpe {s['sharpe']:>5.2f} (t = {s['t']:>5.2f}) | {s['rendement']:>6.2%}/an"
          f" | vol {s['volatilite']:.2%} | perte max {s['drawdown']:>6.1%}")


def question_1_faux_positifs(fenetres):
    """Un test a 5 % se trompe 5 % du temps : trouver des paires ne prouve donc rien.
    Il faut en trouver PLUS que dans des donnees ou il n'y a rien a trouver."""
    titre("1. Paires qui passent le test a 5 %, reel contre jours melanges")

    def melanger(k):  # chaque fenetre a son propre generateur : resultat reproductible
        f = fenetres[k]
        return taux_jours_melanges(f["passe"], f["I"], f["J"], NB_MELANGES,
                                   np.random.default_rng([GRAINE, k]))

    with ThreadPoolExecutor(max_workers=6) as equipe:  # 6 fenetres traitees en meme temps
        hasard = np.array(list(equipe.map(melanger, range(len(fenetres)))))
    reel = np.array([(f["t"] < T_5PCT).mean() for f in fenetres])
    bas, haut = np.percentile(hasard, [5, 95], axis=1)

    print(f"  reel           : {reel.mean():.1%} des paires en moyenne")
    print(f"  jours melanges : {hasard.mean():.1%}, soit {hasard.mean() / reel.mean():.0%} "
          f"des trouvailles dues au hasard")
    print(f"  fenetres au-dessus de 95 % des melanges : {(reel > haut).sum()} sur {len(reel)}")
    return reel, bas, haut


def question_2_persistance(fenetres, rng):
    """Trader une paire suppose que la relation vue dans le passe continue."""
    titre("2. Persistance : cointegree 2 ans, et les 2 ans suivants ?")
    oui, non, n_oui, n_non, (ic_bas, ic_haut) = persistance(fenetres, FORMATION // TRADING, rng)
    print(f"  cointegree avant     : {oui:.1%} le sont encore  ({n_oui} cas)")
    print(f"  non cointegree avant : {non:.1%} le deviennent   ({n_non} cas)")
    print(f"  ecart : {100 * (oui - non):+.1f} point, intervalle a 95 % "
          f"[{100 * ic_bas:+.1f} ; {100 * ic_haut:+.1f}]")

    temoins = {h: controle_positif(h, rng) for h in (10, 20, 30)}
    for h, (detectees, encore) in temoins.items():
        print(f"  temoin positif, half-life {h} j : {detectees:.1%} detectees, "
              f"{encore:.1%} redetectees ensuite")
    return oui, non, temoins


def question_3_gains(fenetres, choix, dates):
    titre("3. Walk-forward : gains de la strategie")
    print(f"  paires par fenetre : {min(map(len, choix))} a {max(map(len, choix))}")
    annees = dates.astype("datetime64[Y]").astype(int) + 1970
    net = {}
    for regle, nom in REGLES.items():
        print(f"  -- {nom}")
        brut, volume = portefeuille(fenetres, choix, regle)
        for frais in (0, FRAIS, 10):
            afficher(f"frais {frais} bps", apres_frais(brut, volume, frais))
        net[regle] = apres_frais(brut, volume, FRAIS)
        for debut, fin in ((2006, 2012), (2013, 2019), (2020, 2026)):
            periode = (annees >= debut) & (annees <= fin)
            afficher(f"   {debut}-{fin}, frais {FRAIS} bps", net[regle][periode])
    return net


def question_4_placebo(fenetres, choix, net, rng):
    """Si la cointegration sert a quelque chose, elle doit battre un tirage au sort."""
    titre("4. Placebo : paires tirees au hasard dans les memes secteurs")
    hasards = sharpes_placebo(fenetres, choix, FRAIS, REGLES, NB_TIRAGES, rng)
    nous = {regle: resume(net[regle])["sharpe"] for regle in REGLES}
    for regle, nom in REGLES.items():
        s = hasards[regle]
        print(f"  {nom:<30} : nous {nous[regle]:.2f} | hasard {s.mean():.2f} +/- {s.std():.2f} "
              f"| on bat {np.mean(s < nous[regle]):.0%} des tirages")
    return nous, hasards


def question_5_durees(cours):
    """On montre TOUTES les configurations essayees, pas seulement la meilleure."""
    titre("5. Et avec d'autres durees ? (net de frais, depuis 2007)")
    resultats = []
    for formation in (252, 504, 756):
        for trading in (63, 126):
            fenetres = tester_fenetres(cours, formation, trading)
            choix = [selection_cointegration(f) for f in fenetres]
            dates = np.concatenate([f["dates"] for f in fenetres])
            for regle, nom in REGLES.items():
                r = apres_frais(*portefeuille(fenetres, choix, regle), FRAIS)
                r = r[dates >= np.datetime64("2007-01-01")]
                s = resume(r)
                resultats.append((s["sharpe"], s["t"]))
                print(f"  formation {formation} j, trading {trading:>3} j, {nom:<30} "
                      f"Sharpe {s['sharpe']:>5.2f} (t = {s['t']:>5.2f})")
    sharpe, t = max(resultats)
    chance = sharpe_max_par_chance(len(resultats), len(r) / 252)
    print(f"  -> meilleur des {len(resultats)} : Sharpe {sharpe:.2f} (t = {t:.2f}), "
          f"contre {chance:.2f} attendu par pure chance")


def question_6_nombre_essais(cours):
    """
    Refait le backtest vedette de la premiere version : Visa / Mastercard, position en
    escalier (moitie a |z| >= 2, pleine taille a |z| >= 3), SANS frais.
    beta est estime sur les premiers 40 % de la periode, le resultat sur les 60 % restants.
    """
    titre("6. Le backtest vedette de la premiere version, corrige du nombre d'essais")
    c = cours.loc["2020-07-31":"2026-07-31", ["V", "MA"]]
    X, R, n = np.log(c.values), c.pct_change().values, int(len(c) * 0.4)
    beta, _, _ = engle_granger(X[:n], np.array([0]), np.array([1]))
    z = zscore_glissant(X[:, [0]] - beta * X[:, [1]])[n:]
    taille = 0.5 * (np.abs(z) >= 2) + 0.5 * (np.abs(z) >= 3)
    position = np.where(np.abs(z) > STOP, 0, -np.sign(z) * taille)
    r = gains(R[n:, [0]], R[n:, [1]], beta, position)[0][:, 0]

    duree = len(r) / 252
    afficher("Visa / Mastercard en escalier", r)
    print(f"  meilleur Sharpe attendu avec {NB_ESSAIS} essais sans talent sur {duree:.1f} ans : "
          f"{sharpe_max_par_chance(NB_ESSAIS, duree):.2f}")
    print(f"  deflated Sharpe ratio : {sharpe_deflate(r, NB_ESSAIS):.2f}  (il faudrait > 0.95)")


def main():
    chrono = time.time()
    rng = np.random.default_rng(GRAINE)
    cours = charger_cours()
    fenetres = tester_fenetres(cours)
    choix = [selection_cointegration(f) for f in fenetres]
    dates = np.concatenate([f["dates"] for f in fenetres])
    print(f"{cours.shape[1]} actions, {len(fenetres[-1]['I'])} paires de meme secteur, "
          f"{len(fenetres)} fenetres, trading du {str(dates[0])[:10]} au {str(dates[-1])[:10]}")

    reel, bas, haut = question_1_faux_positifs(fenetres)
    oui, non, temoins = question_2_persistance(fenetres, rng)
    net = question_3_gains(fenetres, choix, dates)
    nous, hasards = question_4_placebo(fenetres, choix, net, rng)
    question_5_durees(cours)
    question_6_nombre_essais(cours)

    for theme in (figures.CLAIR, figures.SOMBRE):
        figures.appliquer(theme)
        figures.figure_persistance(theme, oui, non, temoins)
        figures.figure_faux_positifs(theme, [f["dates"][0] for f in fenetres], reel, bas, haut)
        figures.figure_strategie(theme, dates, net, nous, hasards)
    print(f"\nFigures enregistrees dans figures/   ({time.time() - chrono:.0f} s)")


if __name__ == "__main__":
    main()
