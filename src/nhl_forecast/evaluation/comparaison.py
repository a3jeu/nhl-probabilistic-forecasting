"""Tableaux de comparaison communs aux fiches d'expérience du mémoire.

Ils partent du tableau des métriques par pli de
:func:`nhl_forecast.evaluation.preliminaire.resultats_par_pli` (colonnes ``Modèle``, ``Pli``,
``Saison testée``, ``n``, ``Log loss``, ``Brier``, ``Accuracy``).

- :func:`tableau_resultats` : le tableau « Résultats » des fiches (une ligne par variante,
  la référence en premier) ;
- :func:`comparaison_par_pli` : une variante contre la référence, pli par pli, avec la
  moyenne des plis ;
- :func:`meilleure_variante` : la configuration de plus faible log loss moyenne ;
- :func:`tableau_ressources` : nombre de variables et temps de calcul par configuration ;
- :func:`evaluer_contrastes` et :func:`retenir_variante` : critère de décision des fiches
  (≥ 6 plis améliorés sur 8 et IC à 95 % négatif, bootstrap apparié par match dans chaque pli).

    from nhl_forecast.evaluation.comparaison import tableau_resultats, comparaison_par_pli
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRIQUES = {"Log loss": "Log Loss", "Brier": "Brier", "Accuracy": "Accuracy"}
COL_CONFIANCE = "Confiance variante meilleure (%)"


def texte_confiance(v: float) -> str:
    """Pourcentage tronqué à 0,1 ; jamais 0 ni 100, qu'un bootstrap ne peut pas établir."""
    if pd.isna(v):
        return "—"
    if v >= 100:
        return ">99.9"
    return "<0.1" if v < 0.1 else f"{np.floor(round(v * 10, 6)) / 10:.1f}"


def _pivot(par_pli: pd.DataFrame, metrique: str) -> pd.DataFrame:
    return par_pli.pivot_table(index="Pli", columns="Modèle", values=metrique)


def meilleure_variante(par_pli: pd.DataFrame, candidats: list[str]) -> str:
    """Configuration de ``candidats`` dont la log loss moyenne sur les plis est la plus faible."""
    return str(_pivot(par_pli, "Log loss")[candidats].mean().idxmin())


def tableau_resultats(par_pli: pd.DataFrame, reference: str, variantes: list[str],
                      etiquettes: dict[str, str] | None = None,
                      temps: pd.Series | None = None,
                      nom_temps: str = "Temps d'entraînement (s)",
                      confiance: pd.Series | None = None) -> pd.DataFrame:  # fmt: skip
    """Tableau « Résultats » d'une fiche : moyennes des plis et comparaison à la référence.

    Colonnes : Variante, Log Loss (dév.), Brier (dév.), Accuracy (dév.), Écart Log Loss vs
    référence (moyenne des écarts par pli ; négatif = meilleur) et Plis améliorés (log loss
    plus faible que la référence). La ligne de la référence n'a ni écart ni plis améliorés.
    ``temps`` (optionnel, indexé par configuration) ajoute une dernière colonne ``nom_temps``,
    p. ex. le temps de calcul total de :func:`tableau_ressources`. ``confiance`` (optionnel,
    en %, indexé par configuration) ajoute ``COL_CONFIANCE`` après les plis améliorés, p. ex.
    la colonne du même nom de :func:`evaluer_contrastes`.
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
        if confiance is not None:
            lignes[-1][COL_CONFIANCE] = np.nan if ref else float(confiance[n])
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


# --------------------------------------------------------------------------------------------
# Critère de décision des fiches : plis améliorés + IC du bootstrap apparié par match
# --------------------------------------------------------------------------------------------
def bootstrap_matchs(diff: pd.DataFrame, plis: pd.Series, n_boot: int = 10_000,
                     graine: int = 42) -> tuple[pd.Series, pd.DataFrame]:  # fmt: skip
    """Bootstrap apparié de l'écart moyen, matchs rééchantillonnés à l'intérieur de chaque pli.

    ``diff`` : perte de la variante − perte du comparateur, une ligne par match, une colonne
    par contraste ; ``plis`` : pli de chaque match (même index). La statistique est la moyenne
    des moyennes par pli (même pondération que la log loss moyenne rapportée partout).
    Retourne l'estimation et la distribution (``n_boot`` × contrastes). Les tirages sont
    communs à tous les contrastes, et identiques d'un appel à l'autre pour une même graine.
    """
    if diff.isna().any().any():
        raise ValueError("Écarts manquants : les modèles ne sont pas comparés aux mêmes matchs.")
    rng = np.random.default_rng(graine)
    groupes = [g.to_numpy() for _, g in diff.groupby(plis.loc[diff.index])]
    boot = np.zeros((n_boot, diff.shape[1]))
    for x in groupes:
        n = len(x)
        # Nombre de fois où chaque match est tiré, équivalent à n tirages avec remise
        comptes = rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
        boot += comptes @ x / n
    est = np.mean([x.mean(axis=0) for x in groupes], axis=0)
    return (pd.Series(est, index=diff.columns),
            pd.DataFrame(boot / len(groupes), columns=diff.columns))  # fmt: skip


def resumer_ecarts(diff: pd.DataFrame, plis: pd.Series, niveau: float = 0.95,
                   n_boot: int = 10_000, graine: int = 42) -> pd.DataFrame:  # fmt: skip
    """Écart moyen, intervalle percentile, confiance et plis où l'écart est négatif.

    Une ligne par colonne de ``diff`` (voir :func:`bootstrap_matchs`). ``COL_CONFIANCE`` : part
    des tirages où l'écart moyen est négatif.
    """
    est, boot = bootstrap_matchs(diff, plis, n_boot, graine)
    par_pli = diff.groupby(plis.loc[diff.index]).mean()
    a, ic = (1 - niveau) / 2, f"IC {100 * niveau:g} %"
    return pd.DataFrame({
        "Écart moyen": est, f"{ic} bas": boot.quantile(a), f"{ic} haut": boot.quantile(1 - a),
        COL_CONFIANCE: 100 * (boot < 0).mean(),
        f"Plis améliorés (/{len(par_pli)})": (par_pli < 0).sum(),
    }, index=diff.columns).rename_axis("Contraste")  # fmt: skip


def evaluer_contrastes(pertes: pd.DataFrame, plis: pd.Series,
                       contrastes: list[tuple[str, str, str]], plis_min: int = 6,
                       niveau: float = 0.95, n_boot: int = 10_000,
                       graine: int = 42) -> pd.DataFrame:  # fmt: skip
    """Applique le critère de décision des fiches à des contrastes variante − comparateur.

    ``pertes`` : log loss par match (lignes) et par configuration (colonnes) ; ``contrastes`` :
    triplets ``(étiquette, variante, comparateur)``. ``Critère atteint`` : log loss plus faible
    sur au moins ``plis_min`` plis **et** intervalle percentile à ``niveau`` entièrement
    négatif. Autres colonnes : voir :func:`resumer_ecarts`.
    """
    diff = pd.DataFrame({e: pertes[v] - pertes[r] for e, v, r in contrastes})
    out = resumer_ecarts(diff, plis, niveau, n_boot, graine)
    col_plis = next(c for c in out if c.startswith("Plis améliorés"))
    out["Critère atteint"] = (out[col_plis] >= plis_min) & (out[f"IC {100 * niveau:g} % haut"] < 0)
    out.insert(0, "Variante", [v for _, v, _ in contrastes])
    out.insert(1, "Comparateur", [r for _, _, r in contrastes])
    return out.reset_index()


def retenir_variante(res: pd.DataFrame, log_loss: pd.Series, reference: str) -> str:
    """Variante admissible de plus faible log loss moyenne ; sinon ``reference``.

    ``res`` : sortie de :func:`evaluer_contrastes` (les lignes comparées à ``reference`` sont
    utilisées) ; ``log_loss`` : log loss moyenne des plis, indexée par configuration.
    """
    ok = res.loc[(res["Comparateur"] == reference) & res["Critère atteint"], "Variante"]
    return str(log_loss.loc[ok].idxmin()) if len(ok) else reference
