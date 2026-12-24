"""
Les trois figures du README. Leurs textes sont en anglais, comme le README.

Couleurs : bleu et orange = resultats reels ou simules, gris = ce que donne le hasard.
Chaque figure existe en deux versions, claire et sombre : GitHub affiche celle qui va
avec le theme choisi par le lecteur.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # on enregistre des images, sans ouvrir de fenetre
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

DOSSIER = Path(__file__).resolve().parent.parent / "figures"
BLEU, ORANGE = "#257de0", "#f47230"  # lisibles sur les deux fonds

CLAIR = {"suffixe": "", "fond": "#ffffff", "encre": "#191919", "encre_2": "#666666",
         "grille": "#e7e7e7", "axe": "#c2c2c2", "gris": "#b4b4b4"}
SOMBRE = {"suffixe": "_dark", "fond": "#0d1117", "encre": "#f0f6fc", "encre_2": "#9198a1",
          "grille": "#21262d", "axe": "#3d444d", "gris": "#656c76"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.axisbelow": True, "ytick.left": False, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "legend.edgecolor": "none", "legend.framealpha": 1,
})


def appliquer(theme):
    """Regle les couleurs de toutes les figures dessinees ensuite."""
    fond, encre, encre_2 = theme["fond"], theme["encre"], theme["encre_2"]
    plt.rcParams.update({
        "axes.facecolor": fond, "savefig.facecolor": fond, "legend.facecolor": fond,
        "text.color": encre, "legend.labelcolor": encre_2, "axes.labelcolor": encre_2,
        "xtick.color": encre_2, "ytick.color": encre_2,
        "axes.edgecolor": theme["axe"], "grid.color": theme["grille"],
    })


def _titre(ax, titre, sous_titre, theme):
    ax.set_title(titre, loc="left", fontsize=12.5, fontweight="semibold", pad=26)
    ax.text(0, 1.035, sous_titre, transform=ax.transAxes, color=theme["encre_2"], fontsize=9.5)


def _enregistrer(fig, nom, theme):
    DOSSIER.mkdir(exist_ok=True)
    fig.savefig(DOSSIER / f"{nom}{theme['suffixe']}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_persistance(theme, oui, non, temoins):
    """temoins : {half-life: (taux de paires detectees, taux de redetectees ensuite)}."""
    lignes = [("Real pairs, cointegrated before", oui, BLEU),
              ("Real pairs, not cointegrated before", non, theme["gris"])]
    lignes += [(f"Simulated true pairs, {h}-day half-life", encore, ORANGE)
               for h, (_, encore) in temoins.items()]
    fig, ax = plt.subplots(figsize=(8.6, 2.6))
    noms, taux, couleurs = zip(*lignes)
    y = np.arange(len(lignes))[::-1]
    ax.barh(y, taux, height=0.45, color=couleurs)
    for yi, v in zip(y, taux):
        ax.text(v + 0.012, yi, f"{v:.1%}", va="center", fontweight="semibold")
    ax.set_yticks(y, noms, color=theme["encre"])
    ax.set_xlim(0, 1.05)
    ax.set_xticks([])  # chaque barre porte deja sa valeur
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.tick_params(length=0)
    _titre(ax, "Past cointegration says almost nothing about the next two years",
           "Share of pairs that pass the cointegration test over the following 2 years", theme)
    _enregistrer(fig, "1_persistence", theme)


def figure_faux_positifs(theme, dates, reel, bas, haut):
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    ax.plot(dates, reel, color=BLEU, lw=1.6, solid_capstyle="round", label="Real data", zorder=3)
    ax.fill_between(dates, bas, haut, color=theme["gris"], alpha=0.45, lw=0,
                    label="Shuffled days, nothing to find (5th to 95th percentile)")
    ax.axhline(0.05, color=theme["encre_2"], lw=1.2, dashes=(6, 4))
    ax.annotate("5%: false-alarm\nrate of the test", (1.01, 0.05), va="center",
                xycoords=("axes fraction", "data"), color=theme["encre_2"], fontsize=9)
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylim(0, 0.25)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    ax.legend(loc="upper right", fontsize=9.5)
    _titre(ax, "Most \u201ccointegrated\u201d pairs are what chance alone would produce",
           "Share of same-sector pairs passing the 5% test, one point per 2-year window", theme)
    _enregistrer(fig, "2_false_positives", theme)


def figure_strategie(theme, dates, net, nous, hasards):
    """
    Pour chaque regle : net = ses rendements apres frais, nous = son Sharpe,
    hasards = les Sharpe obtenus avec des paires tirees au sort.
    """
    regles = [("glissant", "60-day\nrolling mean", BLEU), ("fige", "Frozen\n2-year mean", ORANGE)]
    fig, (g, d) = plt.subplots(1, 2, figsize=(11.5, 3.7), width_ratios=[1.35, 1],
                               gridspec_kw={"wspace": 0.62})
    for regle, nom, couleur in regles:
        capital = np.cumprod(1 + net[regle])
        g.plot(dates[::5], capital[::5], color=couleur, lw=1.4)  # un point par semaine
        g.annotate(nom, (1.02, capital[-1]), xycoords=("axes fraction", "data"),
                   va="center", fontsize=9.5)
    g.axhline(1, color=theme["axe"], lw=1)
    g.set_xlim(dates[0], dates[-1])
    g.grid(axis="y")
    _titre(g, "After costs, 20 years of trading earn almost nothing",
           "Growth of $1, walk-forward, net of 5 bps per trade", theme)

    for y, (regle, nom, couleur) in zip((1, 0), regles):
        sharpe = nous[regle]
        bas, milieu, haut = np.percentile(hasards[regle], [5, 50, 95])
        d.plot([bas, haut], [y, y], color=theme["gris"], lw=9, solid_capstyle="round",
               label="Random pairs (5th to 95th percentile)" if y else None)
        d.plot([milieu], [y], marker="|", ms=13, mew=2, color=theme["encre_2"], ls="",
               label="Random pairs, median" if y else None)
        d.plot([sharpe], [y], marker="o", ms=10, color=couleur, mec=theme["fond"], mew=1.5, ls="")
        valeur = f"{sharpe:.2f}".replace("-", "\N{MINUS SIGN}")
        d.text(sharpe, y + 0.2, f"cointegrated pairs: {valeur}", ha="center", fontsize=9.5)
    d.set_yticks([1, 0], [nom for _, nom, _ in regles], color=theme["encre"])
    d.set_ylim(-0.85, 1.55)
    d.grid(axis="x")
    d.tick_params(length=0)
    d.legend(loc="lower left", fontsize=9)
    _titre(d, "Cointegrated pairs do not clearly beat random ones",
           "Net Sharpe ratio, 2006 to 2026", theme)
    _enregistrer(fig, "3_strategy_vs_random", theme)
