"""Backtest de paris (moneyline) à partir des prédictions déjà sauvegardées des modèles.

Hors mémoire / hors MAP6009 : outil exploratoire pour juger si un modèle serait rentable.
Aucun réentraînement : on relit ``data/processed/experimentation/<modele>.parquet`` (prédictions
hors échantillon walk-forward, une saison testée par pli) et les cotes décimales de
``data/raw/odds/nhl_odds_20052006_20252026.csv``.

Stratégie (pour chaque match) :
  * côté parié = celui dont la fraction de Kelly f* = (p·o − 1)/(o − 1) est la plus grande ;
  * on parie seulement si l'avantage p·o − 1 dépasse ``--seuil`` ;
  * mise = min(fraction · f*, plafond) × bankroll  (par défaut : Kelly × 1/15, sans plafond) ;
  * les matchs d'une même journée sont misés sur la bankroll du début de journée ; si la somme
    des fractions du jour dépasse ``--expo-max``, elles sont réduites proportionnellement.

Deux lectures : par pli (bankroll remise à 1 au début de chaque saison testée) et en continu
sur tous les plis (bankroll composée d'une saison à l'autre). On rapporte aussi le ROI en mise
fixe (1 unité par pari sélectionné) et la log loss du modèle contre celle du marché (cotes
normalisées) : un modèle qui ne bat pas le marché en log loss gagne rarement à long terme.

    uv run python scripts/backtest_paris.py                       # tous les modèles
    uv run python scripts/backtest_paris.py 02_xgboost --figure
    uv run python scripts/backtest_paris.py 02_xgboost --fraction 0.25 --plafond 0.05 --seuil 0.02
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy import stats

from nhl_forecast.config import PROJECT_ROOT

PRED_DIR = PROJECT_ROOT / "data" / "processed" / "experimentation"
COTES = PROJECT_ROOT / "data" / "raw" / "odds" / "nhl_odds_20052006_20252026.csv"
MATCHS = PROJECT_ROOT / "data" / "processed" / "jeu_base_matchs.parquet"
SORTIE = PROJECT_ROOT / "reports" / "paris"


# --------------------------------------------------------------------------- données
def charger(modele: str) -> pd.DataFrame:
    """Prédictions d'un modèle + cotes + date, triées chronologiquement."""
    preds = pd.read_parquet(PRED_DIR / f"{modele}.parquet")
    cotes = pd.read_csv(COTES).rename(columns={"game_id": "gameId"})[
        ["gameId", "odd_home", "odd_away"]
    ]
    dates = pd.read_parquet(MATCHS, columns=["gameId", "date"])
    df = preds.merge(cotes, on="gameId", how="left").merge(dates, on="gameId", how="left")
    manquants = df[["odd_home", "odd_away", "date"]].isna().any(axis=1).sum()
    if manquants:
        print(f"  [{modele}] {manquants} matchs sans cote ou date : ignorés", file=sys.stderr)
        df = df.dropna(subset=["odd_home", "odd_away", "date"])
    return df.sort_values(["date", "gameId"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- décisions
def decisions(df: pd.DataFrame, fraction: float, plafond: float, seuil: float) -> pd.DataFrame:
    """Côté parié, avantage et fraction de bankroll (avant contrainte journalière)."""
    p, oh, oa = df["p"].to_numpy(), df["odd_home"].to_numpy(), df["odd_away"].to_numpy()
    f_dom = (p * oh - 1) / (oh - 1)
    f_ext = ((1 - p) * oa - 1) / (oa - 1)
    dom = f_dom >= f_ext
    cote = np.where(dom, oh, oa)
    p_cote = np.where(dom, p, 1 - p)
    avantage = p_cote * cote - 1
    f = np.where(dom, f_dom, f_ext)
    parie = (f > 0) & (avantage > seuil)
    gagne = np.where(dom, df["y"].to_numpy() == 1, df["y"].to_numpy() == 0)
    return df.assign(
        parie=parie, domicile=dom, cote=cote, p_cote=p_cote, avantage=avantage, gagne=gagne,
        f=np.where(parie, np.minimum(fraction * f, plafond), 0.0),
    )  # fmt: skip


def simuler(d: pd.DataFrame, expo_max: float) -> pd.DataFrame:
    """Bankroll (départ = 1) journée par journée ; ajoute mise, gain et bankroll après."""
    bank = 1.0
    mises, gains, apres = np.zeros(len(d)), np.zeros(len(d)), np.zeros(len(d))
    f, cote, gagne = d["f"].to_numpy(), d["cote"].to_numpy(), d["gagne"].to_numpy()
    for idx in d.groupby("date", sort=True).indices.values():
        fj = f[idx]
        tot = fj.sum()
        if tot > expo_max:
            fj = fj * expo_max / tot
        m = fj * bank
        g = np.where(gagne[idx], m * (cote[idx] - 1), -m)
        bank += g.sum()
        mises[idx], gains[idx], apres[idx] = m, g, bank
    return d.assign(mise=mises, gain=gains, bankroll=apres)


# --------------------------------------------------------------------------- statistiques
def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def stats_paris(s: pd.DataFrame) -> dict:
    """Statistiques d'une séquence simulée (bankroll de départ = 1)."""
    b = s[s["parie"]]
    n = len(b)
    # bankroll en fin de chaque journée (pour le drawdown), précédée du départ à 1
    courbe = np.concatenate([[1.0], s.groupby("date", sort=True)["bankroll"].last().to_numpy()])
    pic = np.maximum.accumulate(courbe)
    rend_fixe = np.where(b["gagne"], b["cote"] - 1, -1.0)  # 1 unité par pari
    _, pval = (stats.ttest_1samp(rend_fixe, 0, alternative="greater") if n > 1 else (np.nan,) * 2)
    p_marche = (1 / s["odd_home"]) / (1 / s["odd_home"] + 1 / s["odd_away"])
    return {
        "Matchs": len(s),
        "Paris": n,
        "% pariés": 100 * n / len(s) if len(s) else np.nan,
        "% domicile": 100 * b["domicile"].mean() if n else np.nan,
        "Réussite (%)": 100 * b["gagne"].mean() if n else np.nan,
        "Réussite attendue (%)": 100 * b["p_cote"].mean() if n else np.nan,
        "Cote moy.": b["cote"].mean() if n else np.nan,
        "Avantage moy. (%)": 100 * b["avantage"].mean() if n else np.nan,
        "Mise moy. (% BR)": 100 * b["f"].mean() if n else np.nan,
        "Total misé": b["mise"].sum(),
        "Profit": b["gain"].sum(),
        "ROI Kelly (%)": 100 * b["gain"].sum() / b["mise"].sum() if n else np.nan,
        "Bankroll finale": courbe[-1],
        "Drawdown max (%)": 100 * np.max(1 - courbe / pic),
        "ROI mise fixe (%)": 100 * rend_fixe.mean() if n else np.nan,
        "p-val (ROI fixe > 0)": pval,
        "LogLoss modèle": log_loss(s["y"].to_numpy(), s["p"].to_numpy()),
        "LogLoss marché": log_loss(s["y"].to_numpy(), p_marche.to_numpy()),
    }


def backtest(modele: str, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tableau par pli + ligne « continu » ; renvoie aussi la simulation continue."""
    d = decisions(charger(modele), args.fraction, args.plafond, args.seuil)
    lignes = []
    for (k, ph, sa), g in d.groupby(["pli", "phase", "saison"], sort=True):
        lignes.append({"Pli": str(k), "Phase": ph, "Saison": sa,
                       **stats_paris(simuler(g, args.expo_max))})  # fmt: skip
    cont = simuler(d, args.expo_max)
    lignes.append({"Pli": "Tous (continu)", "Phase": "", "Saison": "", **stats_paris(cont)})
    return pd.DataFrame(lignes), cont


# --------------------------------------------------------------------------- sorties
def afficher(tab: pd.DataFrame, modele: str, args: argparse.Namespace) -> None:
    print(f"\n=== {modele}  |  Kelly × {args.fraction:.4f}, plafond {args.plafond:.4f} BR, "
          f"seuil d'avantage {100 * args.seuil:g} %, exposition/jour ≤ {args.expo_max:g} BR ===")
    cols_1 = ["Pli", "Saison", "Paris", "% pariés", "Réussite (%)", "Réussite attendue (%)",
              "Cote moy.", "Avantage moy. (%)", "Mise moy. (% BR)"]
    cols_2 = ["Pli", "Saison", "Total misé", "Profit", "ROI Kelly (%)", "Bankroll finale",
              "Drawdown max (%)", "ROI mise fixe (%)", "p-val (ROI fixe > 0)",
              "LogLoss modèle", "LogLoss marché"]
    with pd.option_context("display.width", 250, "display.max_columns", 50,
                           "display.float_format", "{:.3f}".format):
        print(tab[cols_1].to_string(index=False))
        print()
        print(tab[cols_2].to_string(index=False))
    plis = tab[tab["Pli"] != "Tous (continu)"]
    tot = tab.iloc[-1]
    print(f"\nPlis rentables : {(plis['Profit'] > 0).sum()}/{len(plis)}  |  "
          f"bankroll continue : 1 → {tot['Bankroll finale']:.3f}  |  "
          f"ROI Kelly {tot['ROI Kelly (%)']:+.2f} %  |  ROI mise fixe "
          f"{tot['ROI mise fixe (%)']:+.2f} % (p = {tot['p-val (ROI fixe > 0)']:.3f})  →  "
          f"{'RENTABLE' if tot['Bankroll finale'] > 1 else 'NON RENTABLE'} sur la période")


def figure(courbes: dict[str, pd.DataFrame]) -> None:
    """Bankroll continue (échelle log) ; traits et marqueurs distincts pour le N&B."""
    import matplotlib.pyplot as plt

    from nhl_forecast.visualization.style import appliquer_style

    appliquer_style()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for nom, s in courbes.items():
        c = s.groupby("date", sort=True)["bankroll"].last()
        x = np.arange(len(c))
        ax.plot(x, c.to_numpy(), label=nom, markevery=max(len(c) // 15, 1))
    # séparateurs de saisons (axe = journées de match jouées, sans les intersaisons)
    s0 = next(iter(courbes.values()))
    jours = s0.groupby("date", sort=True)["saison"].first().reset_index(drop=True)
    debuts = jours.index[jours.ne(jours.shift())]
    for i in debuts[1:]:
        ax.axvline(i, color="#9a9994", lw=0.6, ls=":", marker="")
    ax.set_xticks(debuts, jours[debuts], rotation=45, ha="right")
    ax.axhline(1, color="#0b0b0b", lw=0.8, marker="")
    ax.set_yscale("log")
    ax.set_ylabel("Bankroll (départ = 1, échelle log)")
    ax.set_xlabel("Saison testée (journées de match)")
    ax.legend(frameon=False)
    fig.tight_layout()
    SORTIE.mkdir(parents=True, exist_ok=True)
    out = SORTIE / "bankroll_continue.png"
    fig.savefig(out, dpi=200)
    print(f"\nFigure : {out}")


def main() -> None:
    dispo = sorted(f.stem for f in PRED_DIR.glob("*.parquet"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("modeles", nargs="*", default=dispo, help=f"parmi {dispo} (défaut : tous)")
    ap.add_argument("--fraction", type=float, default=1 / 15, help="multiplicateur de Kelly (1/15)")
    ap.add_argument("--plafond", type=float, default=1.0, help="mise max en fraction de BR (aucun)")
    ap.add_argument("--seuil", type=float, default=0.0, help="avantage minimal p·o−1 (défaut 0)")
    ap.add_argument("--expo-max", type=float, default=1.0, help="somme max des mises d'un jour")
    ap.add_argument("--figure", action="store_true", help="trace reports/paris/bankroll_continue.png")
    ap.add_argument("--csv", action="store_true", help="exporte les tableaux dans reports/paris/")
    args = ap.parse_args()

    courbes = {}
    for m in args.modeles:
        tab, cont = backtest(m, args)
        afficher(tab, m, args)
        courbes[str(cont["modele"].iloc[0])] = cont
        if args.csv:
            SORTIE.mkdir(parents=True, exist_ok=True)
            tab.round(4).to_csv(SORTIE / f"backtest_{m}.csv", index=False, sep=";",
                                encoding="utf-8-sig")
    if args.figure:
        figure(courbes)


if __name__ == "__main__":
    main()
