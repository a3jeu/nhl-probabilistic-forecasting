"""Tableaux de comparaison communs aux fiches d'expérience du mémoire.

Ils partent du tableau des métriques par pli de
:func:`nhl_forecast.evaluation.preliminaire.resultats_par_pli` (colonnes ``Modèle``, ``Pli``,
``Saison testée``, ``n``, ``Log loss``, ``Brier``, ``Accuracy``).

- :func:`tableau_resultats` : le tableau « Résultats » des fiches (une ligne par variante,
  la référence en premier) ;
- :func:`comparaison_par_pli` : une variante contre la référence, pli par pli, avec la
  moyenne des plis ;
- :func:`meilleure_variante` : la configuration de plus faible log loss moyenne ;
- :func:`tableau_ressources` : nombre de variables et temps de calcul par configuration.

    from nhl_forecast.evaluation.comparaison import tableau_resultats, comparaison_par_pli
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRIQUES = {"Log loss": "Log Loss", "Brier": "Brier", "Accuracy": "Accuracy"}


def _pivot(par_pli: pd.DataFrame, metrique: str) -> pd.DataFrame:
    return par_pli.pivot_table(index="Pli", columns="Modèle", values=metrique)


def meilleure_variante(par_pli: pd.DataFrame, candidats: list[str]) -> str:
    """Configuration de ``candidats`` dont la log loss moyenne sur les plis est la plus faible."""
    return str(_pivot(par_pli, "Log loss")[candidats].mean().idxmin())


def tableau_resultats(par_pli: pd.DataFrame, reference: str, variantes: list[str],
                      etiquettes: dict[str, str] | None = None,
                      temps: pd.Series | None = None,
                      nom_temps: str = "Temps d'entraînement (s)") -> pd.DataFrame:  # fmt: skip
    """Tableau « Résultats » d'une fiche : moyennes des plis et comparaison à la référence.

    Colonnes : Variante, Log Loss (dév.), Brier (dév.), Accuracy (dév.), Écart Log Loss vs
    référence (moyenne des écarts par pli ; négatif = meilleur) et Plis améliorés (log loss
    plus faible que la référence). La ligne de la référence n'a ni écart ni plis améliorés.
    ``temps`` (optionnel, indexé par configuration) ajoute une dernière colonne ``nom_temps``,
    p. ex. le temps de calcul total de :func:`tableau_ressources`.
    """
    etiquettes = etiquettes or {}
    ll = _pivot(par_pli, "Log loss")
    n_plis = len(ll)
    lignes = []
    for n in [reference, *[v for v in variantes if v != reference]]:
        g = par_pli[par_pli["Modèle"] == n]
        ref = n == reference
        lignes.append({
            "Variante": etiquettes.get(n, n),
            **{f"{v} (dév.)": g[k].mean() for k, v in METRIQUES.items()},
            "Écart Log Loss vs référence": np.nan if ref else (ll[n] - ll[reference]).mean(),
            f"Plis améliorés (/{n_plis})": pd.NA if ref else int((ll[n] < ll[reference]).sum()),
        })  # fmt: skip
        if temps is not None:
            lignes[-1][nom_temps] = float(temps.get(n, np.nan))
    return pd.DataFrame(lignes)


def comparaison_par_pli(
    par_pli: pd.DataFrame,
    reference: str,
    variante: str,
    noms: tuple[str, str] = ("Référence", "Variante"),
) -> pd.DataFrame:
    """Log loss, Brier et accuracy de ``reference`` et de ``variante`` pour chaque pli.

    Une colonne par métrique et par modèle, plus l'écart (variante − référence ; négatif =
    meilleur pour la log loss et le Brier, positif = meilleur pour l'accuracy). La dernière
    ligne est la moyenne des plis (même pondération que partout ailleurs : chaque saison
    testée compte pour une).
    """
    base = (par_pli[par_pli["Modèle"] == reference].set_index("Pli")[["Saison testée", "n"]]
            .rename(columns={"n": "Matchs"}))  # fmt: skip
    cols = {}
    for k, v in METRIQUES.items():
        p = _pivot(par_pli, k)
        cols[f"{v} — {noms[0]}"] = p[reference]
        cols[f"{v} — {noms[1]}"] = p[variante]
        cols[f"{v} — Écart"] = p[variante] - p[reference]
    out = base.join(pd.DataFrame(cols)).reset_index()
    moyenne = {"Pli": "Moyenne", "Saison testée": f"{len(out)} plis",
               "Matchs": int(out["Matchs"].sum()), **out[list(cols)].mean().to_dict()}  # fmt: skip
    out["Pli"] = out["Pli"].astype(str)
    return pd.concat([out, pd.DataFrame([moyenne])], ignore_index=True)


def tableau_ressources(preds: pd.DataFrame, ordre: list[str] | None = None,
                       variables: tuple[str, ...] = ("Variables (modèle)", "Composantes ACP",
                                                     "Indicateurs")) -> pd.DataFrame:  # fmt: skip
    """Nombre de variables et temps de calcul par configuration (une ligne par ``modele``).

    ``preds`` : prédictions au format commun, avec par pli des colonnes de variables
    (``variables``) et de temps en secondes (``Temps … (s)``), constantes à l'intérieur d'un
    pli. Variables : moyenne, minimum et maximum sur les plis (elles changent d'un pli à
    l'autre quand l'ACP est réajustée). Temps : somme sur les plis et moyenne par pli.
    """
    par_pli = preds.groupby(["modele", "pli"], sort=False).first()
    temps = [c for c in par_pli.columns if c.startswith("Temps ")]
    lignes = []
    for m, g in par_pli.groupby(level=0, sort=False):
        ligne = {"Configuration": m, "Plis": len(g)}
        for v in variables:
            if v in g and g[v].notna().any():
                ligne[f"{v} — moy."] = g[v].mean()
                ligne[f"{v} — min."] = int(g[v].min())
                ligne[f"{v} — max."] = int(g[v].max())
        for t in temps:
            nom = t.removeprefix("Temps ").removesuffix(" (s)")
            ligne[f"Temps {nom}, total (s)"] = g[t].sum()
            ligne[f"Temps {nom}, par pli (s)"] = g[t].mean()
        lignes.append(ligne)
    out = pd.DataFrame(lignes)
    if ordre is not None:
        presentes = set(out["Configuration"])
        out = out.set_index("Configuration").loc[[o for o in ordre if o in presentes]]
        out = out.reset_index()
    return out
