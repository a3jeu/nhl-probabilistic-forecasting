"""Résumés de l'historique d'une équipe : moyennes pondérées des matchs **précédents**.

Une représentation est un *noyau* : le poids ``w(a)`` d'une observation d'âge ``a`` (0 = dernier
match joué avant le match à prédire). Le résumé d'avant-match d'une statistique est

    somme(w(a) · x) / somme(w(a))   sur les observations valides de la même saison.

- ``cumulatif()``     : w = 1 (moyenne de la saison à date) ;
- ``mobile(k)``       : w = 1 si a < k, sinon 0 (k derniers matchs, au moins 3 valeurs valides) ;
- ``exponentiel(h)``  : w = 2^(-a/h) (demi-vie h, en matchs) ;
- ``logistique(k)``   : w = 1 / (1 + exp((a - k) / (k/4))) (seuil k ; Bulsink, 2023).

    from nhl_forecast.features.historique import exponentiel, resumer
    V = resumer(eq, colonnes_stats(eq), exponentiel(20))   # une ligne par équipe-match
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Noyau:
    code: str  # ex. "E20"
    libelle: str  # ex. "Exponentielle, h = 20"
    famille: str  # "Cumulative", "Mobile", "Exponentielle", "Logistique"
    horizon: int | None
    poids: Callable[[np.ndarray], np.ndarray]
    min_obs: int = 1  # nombre minimal d'observations valides de poids non nul


def cumulatif() -> Noyau:
    return Noyau("C", "Cumulative", "Cumulative", None, lambda a: np.ones_like(a, dtype=float))


def mobile(k: int) -> Noyau:
    return Noyau(f"M{k}", f"Mobile, {k} matchs", "Mobile", k,
                 lambda a: (a < k).astype(float), min_obs=3)  # fmt: skip


def exponentiel(h: int) -> Noyau:
    return Noyau(f"E{h}", f"Exponentielle, h = {h}", "Exponentielle", h,
                 lambda a: 2.0 ** (-a / h))  # fmt: skip


def logistique(k: int) -> Noyau:
    return Noyau(f"L{k}", f"Logistique, k = {k}", "Logistique", k,
                 lambda a: 1.0 / (1.0 + np.exp((a - k) / (k / 4))))  # fmt: skip


def sommes_ponderees(eq: pd.DataFrame, cols: list[str], noyau: Noyau):
    """``(somme(w·x), somme(w), nombre)`` d'avant-match : tableaux (lignes × statistiques).

    ``nombre`` = observations valides de poids non nul.

    ``eq`` : une ligne par équipe-match (``saison``, ``teamId``, ``date``, ``gameId``). Le match
    courant n'entre jamais dans son propre résumé ; l'historique repart à zéro chaque saison.
    """
    X = eq[cols].to_numpy(float)
    somme, poids, nombre = (np.zeros(X.shape) for _ in range(3))
    rang = np.lexsort((eq["gameId"].to_numpy(), eq["date"].to_numpy()))
    tri = eq.iloc[rang]
    for pos in tri.groupby(["saison", "teamId"], sort=False).indices.values():
        lignes = rang[pos]
        x = X[lignes]
        t = np.arange(len(lignes))
        age = t[:, None] - 1 - t[None, :]  # âge du match s vu juste avant le match t
        w = np.where(age >= 0, noyau.poids(np.maximum(age, 0)), 0.0)
        valide = ~np.isnan(x)
        nombre[lignes] = (w > 0).astype(float) @ valide
        somme[lignes] = w @ np.where(valide, x, 0.0)
        poids[lignes] = w @ valide
    return somme, poids, nombre


def resumer(eq: pd.DataFrame, cols: list[str], noyau: Noyau) -> np.ndarray:
    """Résumé d'avant-match de ``cols`` : moyenne pondérée, NaN sous ``noyau.min_obs`` valeurs."""
    somme, poids, nombre = sommes_ponderees(eq, cols, noyau)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(nombre >= noyau.min_obs, somme / poids, np.nan)


def retrecir(somme: np.ndarray, poids: np.ndarray, mu: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Moyenne pondérée rétrécie vers ``mu`` : (somme + k·mu) / (poids + k)."""
    return (somme + k * mu) / np.maximum(poids + k, 1e-12)


def nombre_observations(eq: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Nombre d'observations valides de la saison avant chaque match (même forme)."""
    tri = eq.sort_values(["date", "gameId"])
    valide = tri[cols].notna().astype(np.int16)
    n = valide.groupby([tri["saison"], tri["teamId"]]).cumsum() - valide
    return n.reindex(eq.index).to_numpy()


def constante_retrecissement(x: np.ndarray, groupes: np.ndarray, k_max: float = 1000.0):
    """``(mu, k)`` par statistique, pour le résumé (somme + k·mu) / (n + k).

    ``k`` = variance intra-groupe / variance inter-groupes (méthode des moments, groupes de
    tailles inégales) ; un groupe est une équipe-saison. Grand ``k`` = statistique dominée par
    le hasard. ``k`` est borné à ``k_max`` quand la variance inter-groupes estimée est nulle.
    """
    _, g = np.unique(groupes, return_inverse=True)
    G = g.max() + 1
    valide = ~np.isnan(x)
    x0 = np.where(valide, x, 0.0)
    n = np.zeros((G, x.shape[1]))
    s = np.zeros_like(n)
    np.add.at(n, g, valide)
    np.add.at(s, g, x0)
    N = n.sum(0)
    mu = s.sum(0) / np.maximum(N, 1)
    m = np.where(n > 0, s / np.maximum(n, 1), 0.0)
    carre = np.where(valide, (x0 - m[g]) ** 2, 0.0).sum(0)
    n_g = (n > 0).sum(0)
    intra = carre / np.maximum(N - n_g, 1)
    entre = (n * (m - mu) ** 2).sum(0) / np.maximum(n_g - 1, 1)
    n0 = (N - (n**2).sum(0) / np.maximum(N, 1)) / np.maximum(n_g - 1, 1)
    inter = (entre - intra) / np.maximum(n0, 1e-12)
    k = np.where(inter > 0, intra / np.where(inter > 0, inter, 1.0), k_max)
    return mu, np.clip(k, 0.0, k_max)


def correlations(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Corrélation de Pearson colonne par colonne, paires complètes seulement.

    ``y`` : vecteur, ou tableau de même forme que ``X``. NaN si une variance est nulle.
    """
    Y = np.broadcast_to(y[:, None] if y.ndim == 1 else y, X.shape)
    ok = ~(np.isnan(X) | np.isnan(Y))
    n = np.maximum(ok.sum(0), 1)
    a, b = np.where(ok, X, 0.0), np.where(ok, Y, 0.0)
    a = np.where(ok, a - a.sum(0) / n, 0.0)
    b = np.where(ok, b - b.sum(0) / n, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))
