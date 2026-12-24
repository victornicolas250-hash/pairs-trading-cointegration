"""
Donnees : cours journaliers ajustes (Yahoo Finance), gardes en cache local.

Deux precautions :
  - Yahoo refuse des titres quand on en demande trop d'un coup, SANS lever d'erreur.
    Les resultats changeraient alors d'un lancement a l'autre. Ici on redemande les
    titres manquants, et s'il en reste un seul, le programme s'arrete.
  - Les dates sont figees : relancer l'etude plus tard donne les memes chiffres.
"""

import logging
import time
from pathlib import Path

import pandas as pd

DEBUT = "2004-01-01"
FIN = "2026-12-24"  # date exclue : le dernier jour utilise est le 23/12/2026
CACHE = Path(__file__).resolve().parent.parent / "data" / "cours.csv"

# Grandes actions US classees par secteur. On ne teste que des paires d'un MEME
# secteur : deux entreprises du meme metier ont une raison economique de bouger ensemble.
SECTEURS = {
    "Tech": ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "ADBE", "CRM", "ORCL",
             "CSCO", "INTC", "AMD", "QCOM", "TXN", "AVGO", "ACN"],
    "Finance": ["JPM", "BAC", "WFC", "C", "GS", "MS", "AXP", "COF", "BLK",
                "SCHW", "USB", "PNC", "TFC", "BNY", "V", "MA"],
    "Energie": ["XOM", "CVX", "COP", "SLB", "EOG", "PSX", "MPC", "VLO", "OXY"],
    "Sante": ["JNJ", "PFE", "MRK", "ABBV", "LLY", "UNH", "BMY", "AMGN",
              "GILD", "CVS", "MDT", "TMO", "ABT"],
    "Conso de base": ["KO", "PEP", "PG", "WMT", "COST", "MDLZ", "CL", "MO", "PM", "KMB"],
    "Conso discretionnaire": ["MCD", "SBUX", "NKE", "HD", "LOW", "TGT", "YUM", "BKNG"],
    "Industrie": ["CAT", "DE", "UPS", "FDX", "BA", "HON", "GE", "MMM", "LMT", "RTX", "UNP"],
    "Telecom et medias": ["T", "VZ", "TMUS", "CMCSA", "DIS", "NFLX"],
    "Services publics": ["DUK", "SO", "NEE", "D", "AEP", "EXC"],
}


def charger_cours():
    """Renvoie un tableau (jours x actions) de cours ajustes des dividendes et splits."""
    if CACHE.exists():
        return pd.read_csv(CACHE, index_col=0, parse_dates=True)

    import yfinance as yf  # importe ici seulement : lent a charger, inutile avec le cache

    # Pour un titre simplement refuse, yfinance affiche "possibly delisted" : trompeur.
    # On coupe ses messages, car on verifie nous-memes plus bas qu'il ne manque rien.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    tickers = [t for liste in SECTEURS.values() for t in liste]
    print(f"Telechargement de {len(tickers)} titres (au premier lancement seulement)...")
    cours = {}
    for essai in range(5):
        manquants = [t for t in tickers if t not in cours]
        if not manquants:
            break
        if essai > 0:
            print(f"  Refus de Yahoo pour {', '.join(manquants)} : nouvel essai dans 5 s")
            time.sleep(5)  # Yahoo limite le nombre de requetes : on patiente
        for i in range(0, len(manquants), 10):
            lot = manquants[i:i + 10]
            brut = yf.download(lot, start=DEBUT, end=FIN, auto_adjust=True,
                               progress=False)["Close"]
            for t in lot:
                if t in brut and brut[t].notna().any():
                    cours[t] = brut[t]

    manquants = [t for t in tickers if t not in cours]
    if manquants:
        raise RuntimeError(f"Titres sans donnees, etude arretee : {manquants}")

    tableau = pd.DataFrame(cours)[tickers].sort_index()
    CACHE.parent.mkdir(exist_ok=True)
    tableau.to_csv(CACHE)
    return tableau
