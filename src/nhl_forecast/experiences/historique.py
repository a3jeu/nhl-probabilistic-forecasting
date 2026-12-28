"""Q14 — Représentation de l'historique (mémoire, section C).

Compare la référence (cumul de saison + moyenne mobile sur 10 matchs, 1 060 variables) à des
représentations à **un** résumé par statistique (531 variables) : 13 noyaux communs, 15
combinaisons de fenêtres par famille (volumes de tirs × % d'arrêts), et trois ajouts à la fiche :

- ``S_vic``  : pour chaque statistique, noyau dont l'écart local − visiteur est le plus corrélé
  (en valeur absolue) à la victoire locale (principe de Berrar et al., 2024) ;
- ``S_stat`` : pour chaque statistique, noyau le plus corrélé à la valeur de cette même
  statistique au match suivant (persistance) ;
- ``BE``     : cumul rétréci vers la moyenne de la ligue, (somme + k·mu) / (n + k), avec un k
  propre à chaque statistique (Bayes empirique ; Efron et Morris, 1975 ; Franks et al., 2016).

Les choix de ces trois variantes sont appris sur les données d'ajustement de chaque pli.

Expérience complémentaire (:func:`combinaisons`) : Bayes empirique combiné à un historique
récent, en un seul résumé par statistique (fusion) ou en deux (juxtaposition).

    from nhl_forecast.experiences.historique import preparer, representations
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nhl_forecast.experiences.imputation import plis_developpement
from nhl_forecast.features.equipes import (
    FENETRE,
    SEP,
    charger_equipes,
    colonnes_stats,
    construire_matchs,
    variables_avant_match,
)
from nhl_forecast.features.historique import (
    Noyau,
    constante_retrecissement,
    correlations,
    cumulatif,
    exponentiel,
    logistique,
    mobile,
    nombre_observations,
    resumer,
    retrecir,
    sommes_ponderees,
)

HORIZONS = (5, 10, 20, 40)
NOYAUX: list[Noyau] = [cumulatif(), *(f(h) for f in (mobile, exponentiel, logistique)
                                      for h in HORIZONS)]  # fmt: skip
CODES = [n.code for n in NOYAUX]
DERNIERE_SAISON = 2023  # 2024-25 et 2025-26 réservées à l'évaluation finale

# Familles figées avant l'expérience
ARRETS = ["percentages__savePct5v5"]
_MP_TIRS = ["shotsOnGoal", "shotAttempts", "unblockedShotAttempts"]
_MP_TIRS_AJUSTES = ["scoreAdjustedShotsAttempts", "scoreAdjustedUnblockedShotAttempts"]
TIRS = [
    "summary__shotsForPerGame", "summary__shotsAgainstPerGame", "summaryshooting__shots5v5",
    "summaryshooting__satFor", "summaryshooting__satAgainst",
    "summaryshooting__usatFor", "summaryshooting__usatAgainst",
    *(f"mp_{s}{SEP}{t}{c}" for s in ("all", "5on5", "5on4", "4on5", "other")
      for t in _MP_TIRS for c in ("For", "Against")),
    *(f"mp_{s}{SEP}{t}{c}" for s in ("all", "5on5")
      for t in _MP_TIRS_AJUSTES for c in ("For", "Against")),
]  # fmt: skip


@dataclass
class Historiques:
    """Valeurs d'avant-match par côté pour chaque noyau (saisons de développement)."""

    matchs: pd.DataFrame
    plis: list[dict]
    stats: list[str]
    V: dict[str, np.ndarray]  # code du noyau → équipes-matchs × statistiques
    contexte: np.ndarray  # écarts : repos, matchs joués
    brut: np.ndarray  # valeurs du match lui-même (cible de S_stat, estimation de k)
    n_obs: np.ndarray
    joues: np.ndarray  # matchs déjà joués, par équipe-match
    groupes: np.ndarray  # équipe-saison
    eq: pd.DataFrame  # équipes-matchs, mêmes lignes que V
    iL: np.ndarray  # ligne de l'équipe locale de chaque match
    iR: np.ndarray

    def ecart(self, code: str, cols=slice(None)) -> np.ndarray:
        v = self.V[code][:, cols]
        return v[self.iL].astype(float) - v[self.iR]

    @property
    def y(self) -> np.ndarray:
        return self.matchs["victoire_locale"].to_numpy(float)


def preparer() -> Historiques:
    eq = charger_equipes()
    matchs = construire_matchs(eq)
    matchs = matchs[[c for c in matchs.columns if not c.startswith("d_")]]
    plis = plis_developpement(matchs)
    # Tri chronologique : les saisons de développement forment un préfixe des deux tableaux.
    n_m = int((matchs["saison"] <= DERNIERE_SAISON).sum())
    matchs = matchs.iloc[:n_m].copy()
    eq = eq[eq["saison"] <= DERNIERE_SAISON]
    assert (matchs["saison"] <= DERNIERE_SAISON).all()
    assert eq.index.equals(pd.RangeIndex(len(eq)))
    assert max(p["test"].max() for p in plis) < n_m

    stats = colonnes_stats(eq)
    assert set(TIRS) <= set(stats) and set(ARRETS) <= set(stats)
    assert len(TIRS) == len(set(TIRS))
    av = variables_avant_match(eq)
    # Cumul et mobile 10 : variables de la référence elles-mêmes (reproduction exacte de Q12)
    V = {"C": av[[f"{s}_saison" for s in stats]].to_numpy(float),
         f"M{FENETRE}": av[[f"{s}_{FENETRE}" for s in stats]].to_numpy(float)}  # fmt: skip
    for n in NOYAUX:
        v = resumer(eq, stats, n)
        if n.code in V:
            assert np.allclose(v, V[n.code], equal_nan=True, rtol=1e-6, atol=1e-6)
        else:
            V[n.code] = v.astype(np.float32)  # simple précision : mémoire
    ctx = av[["repos", "matchs_joues"]].to_numpy(float)
    cles = pd.MultiIndex.from_frame(eq[["gameId", "domicile"]])
    ligne = pd.Series(np.arange(len(eq)), index=cles)
    iL, iR = (ligne.loc[[(g, d) for g in matchs["gameId"]]].to_numpy() for d in (1, 0))
    return Historiques(
        matchs=matchs, plis=plis, stats=stats, V=V, contexte=ctx[iL] - ctx[iR],
        brut=eq[stats].to_numpy(float), n_obs=nombre_observations(eq, stats),
        joues=av["matchs_joues"].to_numpy(),
        groupes=(eq["saison"] * 1000 + eq["teamId"]).to_numpy(), eq=eq, iL=iL, iR=iR,
    )  # fmt: skip


# --------------------------------------------------------------------------------------------
# Représentations (interface de experiences.walkforward)
# --------------------------------------------------------------------------------------------
class Fixe:
    """Un ou plusieurs noyaux communs juxtaposés (la référence en utilise deux)."""

    def __init__(self, h: Historiques, nom: str, codes: list[str]):
        self.h, self.nom, self.codes = h, nom, codes

    def matrice(self, ajust):
        return np.hstack([*(self.h.ecart(c) for c in self.codes), self.h.contexte]), None


class ParFamille:
    """Fenêtre mobile propre aux volumes de tirs et au % d'arrêts ; 10 matchs ailleurs."""

    def __init__(self, h: Historiques, tirs: int, arrets: int):
        self.h, self.nom, self.tirs, self.arrets = h, nom_famille(tirs, arrets), tirs, arrets

    def matrice(self, ajust):
        X = self.h.ecart(f"M{FENETRE}")
        for cols, k in ((TIRS, self.tirs), (ARRETS, self.arrets)):
            j = [self.h.stats.index(c) for c in cols]
            X[:, j] = self.h.ecart(f"M{k}", j)
        return np.hstack([X, self.h.contexte]), None


def scores_noyaux(h: Historiques, ajust: np.ndarray, critere: str) -> pd.DataFrame:
    """|corrélation| par statistique (colonnes) et par noyau (lignes), sur ``ajust``.

    ``critere`` : ``"victoire"`` ou ``"statistique"``. Seuls les matchs où chaque équipe
    concernée a déjà joué au moins 3 matchs comptent, pour que tous les noyaux soient comparés
    sur les mêmes observations.
    """
    if critere == "victoire":
        i = ajust[(h.joues[h.iL[ajust]] >= 3) & (h.joues[h.iR[ajust]] >= 3)]
        y = h.y[i]
        r = {c: correlations(h.V[c][h.iL[i]].astype(float) - h.V[c][h.iR[i]], y) for c in CODES}
    else:
        i = np.concatenate([h.iL[ajust], h.iR[ajust]])
        i = i[h.joues[i] >= 3]
        y = h.brut[i]
        r = {c: correlations(h.V[c][i].astype(float), y) for c in CODES}
    r = pd.DataFrame(r, index=h.stats).T
    # S_vic : le signe n'importe pas ; S_stat : une persistance négative n'en est pas une
    return r.abs() if critere == "victoire" else r


class ParStatistique:
    """Noyau propre à chaque statistique, choisi sur les données d'ajustement."""

    def __init__(self, h: Historiques, nom: str, critere: str):
        self.h, self.nom, self.critere = h, nom, critere

    def matrice(self, ajust):
        s = scores_noyaux(self.h, ajust, self.critere).fillna(-1.0)
        choix = s.idxmax()  # égalité ou corrélation indéfinie : premier noyau (cumul)
        X = np.empty((len(self.h.matchs), len(self.h.stats)))
        for code in choix.unique():
            j = np.flatnonzero((choix == code).to_numpy())
            X[:, j] = self.h.ecart(code, j)
        return np.hstack([X, self.h.contexte]), choix


class BayesEmpirique:
    """Cumul rétréci vers la moyenne de la ligue, k par statistique (aucun manquant)."""

    def __init__(self, h: Historiques, nom: str):
        self.h, self.nom = h, nom

    def matrice(self, ajust):
        h = self.h
        i = np.concatenate([h.iL[ajust], h.iR[ajust]])
        mu, k = constante_retrecissement(h.brut[i], h.groupes[i])
        somme = np.nan_to_num(h.V["C"]) * h.n_obs
        v = (somme + k * mu) / np.maximum(h.n_obs + k, 1e-12)
        return (np.hstack([v[h.iL] - v[h.iR], h.contexte]), pd.Series(k, index=h.stats))


    def _mu_k(self, ajust):
        i = np.concatenate([self.h.iL[ajust], self.h.iR[ajust]])
        return constante_retrecissement(self.h.brut[i], self.h.groupes[i])


class BayesNoyau(BayesEmpirique):
    """Fusion : moyenne pondérée par un noyau, rétrécie vers la ligue (un résumé)."""

    def __init__(self, h: Historiques, nom: str, noyau: Noyau):
        super().__init__(h, nom)
        self.somme, self.poids, _ = sommes_ponderees(h.eq, h.stats, noyau)

    def matrice(self, ajust):
        h = self.h
        mu, k = self._mu_k(ajust)
        v = retrecir(self.somme, self.poids, mu, k)
        return np.hstack([v[h.iL] - v[h.iR], h.contexte]), pd.Series(k, index=h.stats)


class BayesForme(BayesNoyau):
    """Bayes empirique, plus l'écart de forme : (noyau récent rétréci) − (saison rétrécie)."""

    def matrice(self, ajust):
        saison, k = BayesEmpirique.matrice(self, ajust)
        recent, _ = super().matrice(ajust)
        p = len(self.h.stats)
        return np.hstack([saison[:, :p], recent[:, :p] - saison[:, :p], self.h.contexte]), k


class BayesJuxtapose(BayesEmpirique):
    """Bayes empirique et un noyau commun non rétréci, côte à côte."""

    def __init__(self, h: Historiques, nom: str, code: str):
        super().__init__(h, nom)
        self.code = code

    def matrice(self, ajust):
        X, k = super().matrice(ajust)
        p = len(self.h.stats)
        return np.hstack([X[:, :p], self.h.ecart(self.code), self.h.contexte]), k


REF = "Référence"
S_VIC, S_STAT, BE = "Par statistique (victoire)", "Par statistique (persistance)", "Bayes empirique"
BE_M40, BE_E40 = "Bayes × mobile 40", "Bayes × exponentielle 40"
BE_FORME, BE_ET_M40 = "Bayes + écart de forme (10)", "Bayes + mobile 40"
COMBOS = [BE_M40, BE_E40, BE_FORME, BE_ET_M40]
COMMUNES = [n.libelle for n in NOYAUX]
AJOUTS = [S_VIC, S_STAT, BE]


def nom_famille(tirs: int, arrets: int) -> str:
    """La combinaison 10–10 est la moyenne mobile commune sur 10 matchs."""
    if tirs == arrets == FENETRE:
        return mobile(FENETRE).libelle
    return f"Par famille, tirs {tirs} / arrêts {arrets}"


FAMILLES = [nom_famille(t, a) for t in HORIZONS for a in HORIZONS if (t, a) != (FENETRE, FENETRE)]


def representations(h: Historiques) -> list:
    """Plan d'expérience : référence, 13 communes, 15 par famille, 3 ajouts."""
    reps = [Fixe(h, REF, ["C", f"M{FENETRE}"])]
    reps += [Fixe(h, n.libelle, [n.code]) for n in NOYAUX]
    reps += [ParFamille(h, t, a) for t in HORIZONS for a in HORIZONS
             if (t, a) != (FENETRE, FENETRE)]  # fmt: skip
    reps += [ParStatistique(h, S_VIC, "victoire"), ParStatistique(h, S_STAT, "statistique"),
             BayesEmpirique(h, BE)]  # fmt: skip
    assert [r.nom for r in reps] == [REF, *COMMUNES, *FAMILLES, *AJOUTS]
    return reps


def combinaisons(h: Historiques) -> list:
    """Expérience complémentaire : 2 fusions (531 variables) et 2 juxtapositions (1 060)."""
    reps = [BayesNoyau(h, BE_M40, mobile(40)), BayesNoyau(h, BE_E40, exponentiel(40)),
            BayesForme(h, BE_FORME, mobile(10)), BayesJuxtapose(h, BE_ET_M40, "M40")]
    assert [r.nom for r in reps] == COMBOS
    return reps


# --------------------------------------------------------------------------------------------
# Plan d'analyse (contrastes fixés avant de regarder les résultats)
# --------------------------------------------------------------------------------------------
def contrastes_decision(ajouts: bool = True) -> list[tuple[str, str, str]]:
    """``(étiquette, variante, comparateur)`` : chaque variante contre la référence du modèle."""
    noms = [*COMMUNES, *FAMILLES, *(AJOUTS if ajouts else [])]
    return [(f"{m} | {v} − réf.", f"{m} | {v}", f"{m} | {REF}")
            for m in ("LR", "XGB") for v in noms]  # fmt: skip


def contrastes_familles() -> list[tuple[str, str, str]]:
    """Toutes les paires (fenêtres par famille, représentation commune), par modèle."""
    return [(f"{m} | {f} − {c}", f"{m} | {f}", f"{m} | {c}")
            for m in ("LR", "XGB") for f in FAMILLES for c in COMMUNES]  # fmt: skip


def ecarts_horizon(L: pd.DataFrame) -> pd.DataFrame:
    """Par match : moyenne(20, 40) − moyenne(5, 10) d'une famille, l'autre fenêtre étant fixe.

    Négatif = une fenêtre longue est meilleure. « moyenne » = moyenne des quatre fenêtres fixes.
    """
    cols = {}
    for m in ("LR", "XGB"):
        for varie, fixe in (("arrêts", "tirs"), ("tirs", "arrêts")):
            lot = {}
            for f in HORIZONS:
                p = {k: L[f"{m} | {nom_famille(f, k) if fixe == 'tirs' else nom_famille(k, f)}"]
                     for k in HORIZONS}  # fmt: skip
                lot[f"{m} | {varie} longs − courts ({fixe} {f})"] = (
                    (p[20] + p[40]) / 2 - (p[5] + p[10]) / 2)  # fmt: skip
            cols |= lot
            cols[f"{m} | {varie} longs − courts (moyenne)"] = sum(lot.values()) / len(lot)
    return pd.DataFrame(cols)
