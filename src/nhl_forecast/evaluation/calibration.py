"""Vérification de la calibration des probabilités prédites et test de recalibration.

Trois volets :

1. **Diagramme de fiabilité** (``courbe_fiabilite``) : classes de même effectif, fréquence
   observée avec intervalle de Wilson à 95 %.
2. **Indicateurs** (``indicateurs_calibration``) : écart global, ordonnée de calibration
   (*calibration-in-the-large*), pente de calibration (Cox, 1958), test de Spiegelhalter (1986),
   test de Hosmer-Lemeshow et ECE.
3. **Recalibration progressive** (``recalibration_progressive``) : la correction est apprise
   sur les prédictions des plis **antérieurs** seulement (jamais sur la saison testée), puis
   appliquée au pli suivant. Le gain de log loss hors échantillon indique si une recalibration
   serait réellement utile (``diagnostic_recalibration``).

    from nhl_forecast.evaluation.calibration import indicateurs_calibration
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.isotonic import IsotonicRegression

EPS = 1e-6
SEUIL = 0.05  # niveau des tests
PLATT, ISOTONIQUE = "Platt", "Isotonique"


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _log_loss_matchs(y, p) -> np.ndarray:
    """Log loss de chaque match (pour les comparaisons appariées)."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece(y, p, n_classes: int = 10) -> float:
    """Erreur de calibration attendue (classes de même effectif)."""
    classes = pd.qcut(np.asarray(p), n_classes, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "c": classes}).groupby("c")
    return float((d.size() / len(p) * (d["y"].mean() - d["p"].mean()).abs()).sum())


def courbe_fiabilite(y, p, n_classes: int = 10, niveau: float = 0.95) -> pd.DataFrame:
    """Points du diagramme de fiabilité, avec intervalle de Wilson sur la fréquence observée."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    classes = pd.qcut(p, n_classes, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "c": classes}).groupby("c")
    out = pd.DataFrame({"p_moy": g["p"].mean(), "freq": g["y"].mean(), "n": g.size()})
    z = stats.norm.ppf(0.5 + niveau / 2)
    n, f = out["n"], out["freq"]
    centre = (f + z**2 / (2 * n)) / (1 + z**2 / n)
    demi = z / (1 + z**2 / n) * np.sqrt(f * (1 - f) / n + z**2 / (4 * n**2))
    out["ic_bas"], out["ic_haut"] = centre - demi, centre + demi
    return out.reset_index(drop=True)


def indicateurs_calibration(y, p, n_classes: int = 10) -> dict:
    """Indicateurs de calibration d'un ensemble de prédictions.

    - **Écart global** : moyenne prédite − fréquence observée (> 0 : surestime la victoire locale).
    - **Ordonnée** α (*calibration-in-the-large*) : ``logit P(y=1) = α + logit(p)``. Idéal : 0 ;
      α > 0 : le modèle sous-estime la victoire locale.
    - **Pente** β : ``logit P(y=1) = a + β·logit(p)``. Idéal : 1 ; β < 1 : probabilités trop
      extrêmes (surconfiance) ; β > 1 : probabilités trop prudentes (sous-confiance).
      Non définie si les probabilités sont quasi constantes (référence naïve).
    - **Spiegelhalter** : test de H0 « calibration parfaite » (statistique Z, valeur p).
    - **Hosmer-Lemeshow** : χ² sur ``n_classes`` classes de même effectif, ``n_classes`` degrés
      de liberté (prédictions hors échantillon : aucun paramètre estimé sur ces données).
    """
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    lp = _logit(p)
    res = {"n": len(y), "Écart global": p.mean() - y.mean()}

    ordo = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    a_bas, a_haut = ordo.conf_int()[0]
    res.update({"Ordonnée": ordo.params[0], "Ordonnée IC bas": a_bas, "Ordonnée IC haut": a_haut})

    if np.std(lp) > 0.05:
        pente = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
        b_bas, b_haut = pente.conf_int()[1]
        res.update({"Pente": pente.params[1], "Pente IC bas": b_bas, "Pente IC haut": b_haut})
    else:
        res.update({"Pente": np.nan, "Pente IC bas": np.nan, "Pente IC haut": np.nan})

    z = np.sum((y - p) * (1 - 2 * p)) / np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    res.update({"Spiegelhalter Z": z, "Spiegelhalter p": 2 * stats.norm.sf(abs(z))})

    c = courbe_fiabilite(y, p, n_classes)
    obs, att = c["freq"] * c["n"], c["p_moy"] * c["n"]
    hl = float(np.sum((obs - att) ** 2 / (att * (1 - c["p_moy"]))))
    res.update({"Hosmer-Lemeshow χ²": hl, "Hosmer-Lemeshow p": stats.chi2.sf(hl, len(c))})
    res["ECE"] = ece(y, p, n_classes)
    return res


def _ajuster(methode: str, y, p):
    """Fonction de recalibration p -> p' apprise sur (y, p)."""
    if methode == PLATT:  # régression logistique sur logit(p) : 2 paramètres
        m = sm.GLM(np.asarray(y, float), sm.add_constant(_logit(p)),
                   family=sm.families.Binomial()).fit()  # fmt: skip
        return lambda q: np.asarray(m.predict(sm.add_constant(_logit(q), has_constant="add")))
    if methode == ISOTONIQUE:
        iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(p, y)
        return iso.predict
    raise ValueError(methode)


def recalibration_progressive(preds: pd.DataFrame, methodes=(PLATT, ISOTONIQUE)) -> pd.DataFrame:
    """Recalibration walk-forward de chaque modèle de ``preds``.

    Pour le pli k, la correction est apprise sur les prédictions (hors échantillon) des plis
    1 à k−1 du même modèle, puis appliquée au pli k. Le pli 1 n'a pas d'historique : il est
    exclu. Retourne ``preds`` (plis ≥ 2) avec une colonne ``p_<méthode>`` par méthode.
    """
    morceaux = []
    for _, g in preds.groupby("modele", observed=True, sort=False):
        for k in sorted(g["pli"].unique())[1:]:
            passe, test = g[g["pli"] < k], g[g["pli"] == k].copy()
            for meth in methodes:
                test[f"p_{meth}"] = _ajuster(meth, passe["y"], passe["p"])(test["p"].to_numpy())
            morceaux.append(test)
    return pd.concat(morceaux, ignore_index=True)


def gain_recalibration(y, p_brut, p_recal, n_boot: int = 2000, graine: int = 42) -> dict:
    """Δ log loss (recalibré − brut), IC bootstrap à 95 % (rééchantillonnage des matchs).

    Δ < 0 : la recalibration améliore la log loss.
    """
    d = _log_loss_matchs(y, p_recal) - _log_loss_matchs(y, p_brut)
    rng = np.random.default_rng(graine)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    bas, haut = np.quantile(boot, [0.025, 0.975])
    return {"Δ log loss": d.mean(), "IC bas": bas, "IC haut": haut}


def nombre_fr(x: float, fmt: str = ".3f") -> str:
    """Nombre au format français (virgule décimale)."""
    return format(x, fmt).replace(".", ",")


def diagnostic_recalibration(ind: dict, gains: dict[str, dict], plis_ameliores: dict[str, str],
                             modele: str) -> str:  # fmt: skip
    """Interprétation en français : le modèle a-t-il besoin d'une recalibration ?

    ``ind`` : ``indicateurs_calibration`` (phase de développement) ; ``gains`` : par méthode,
    ``gain_recalibration`` en développement ; ``plis_ameliores`` : par méthode, « a/b » saisons
    où la log loss baisse.

    Règle : un écart de calibration n'est un problème **pratique** que si une correction
    apprise sur le passé l'améliore hors échantillon. La recalibration est recommandée si l'IC
    à 95 % du gain de log loss est entièrement négatif ; elle est jugée optionnelle si le gain
    est négatif en moyenne et obtenu dans la majorité des saisons sans être significatif.
    """
    constats = []
    a, a_bas, a_haut = ind["Ordonnée"], ind["Ordonnée IC bas"], ind["Ordonnée IC haut"]
    if a_bas > 0 or a_haut < 0:
        sens = "sous-estime" if a > 0 else "surestime"
        ecart_moy = nombre_fr(ind["Écart global"], "+.4f")
        constats.append(f"biais global significatif : le modèle {sens} la victoire locale "
                        f"(écart moyen {ecart_moy}, α = {nombre_fr(a, '+.3f')})")  # fmt: skip
    b, b_bas, b_haut = ind["Pente"], ind["Pente IC bas"], ind["Pente IC haut"]
    pente_txt = f"{nombre_fr(b)} [{nombre_fr(b_bas)} ; {nombre_fr(b_haut)}]"
    if not np.isnan(b) and (b_bas > 1 or b_haut < 1):
        sens = ("trop extrêmes (surconfiance)" if b < 1 else "trop prudentes, trop proches de "
                "50 % (sous-confiance)")  # fmt: skip
        constats.append(f"pente {pente_txt} ≠ 1 : probabilités {sens}")
    if ind["Spiegelhalter p"] < SEUIL:
        constats.append("test de Spiegelhalter significatif "
                        f"(p = {nombre_fr(ind['Spiegelhalter p'])})")  # fmt: skip
    if ind["Hosmer-Lemeshow p"] < SEUIL:
        constats.append("test de Hosmer-Lemeshow significatif "
                        f"(p = {nombre_fr(ind['Hosmer-Lemeshow p'])})")  # fmt: skip
    ecart = bool(constats)

    meilleure = min(gains, key=lambda m: gains[m]["Δ log loss"])
    gm = gains[meilleure]
    a_ok, n_s = (int(v) for v in plis_ameliores[meilleure].split("/"))
    utile = gm["IC haut"] < 0
    tendance = gm["Δ log loss"] < 0 and a_ok > n_s / 2
    nuisible = all(g["IC bas"] > 0 for g in gains.values())
    gain_txt = (f"{meilleure} : Δ log loss = {nombre_fr(gm['Δ log loss'], '+.4f')} "
                f"[{nombre_fr(gm['IC bas'], '+.4f')} ; {nombre_fr(gm['IC haut'], '+.4f')}], "
                f"{a_ok}/{n_s} saisons améliorées")  # fmt: skip

    alpha_txt = (f"{nombre_fr(a, '+.3f')} [{nombre_fr(a_bas, '+.3f')} ; "
                 f"{nombre_fr(a_haut, '+.3f')}]")  # fmt: skip
    lignes = [f"**{modele}** — pente {pente_txt}, α = {alpha_txt}, "
              f"ECE = {nombre_fr(ind['ECE'], '.4f')}."]  # fmt: skip
    if ecart:
        lignes.append("Écart de calibration détecté : " + " ; ".join(constats) + ".")
    else:
        lignes.append("Aucun écart de calibration statistiquement significatif (pente compatible "
                      "avec 1, ordonnée compatible avec 0, tests de Spiegelhalter et de "
                      "Hosmer-Lemeshow non significatifs).")  # fmt: skip
    lignes.append(f"Meilleure recalibration hors échantillon — {gain_txt}.")

    if utile:
        verdict = (f"**Recalibration recommandée** ({meilleure}) : une correction apprise sur "
                   "les saisons passées améliore significativement la log loss des saisons "
                   "suivantes.")  # fmt: skip
    elif tendance:
        verdict = (f"**Recalibration optionnelle** ({meilleure}) : la correction apprise sur le "
                   "passé améliore la log loss dans la majorité des saisons, mais le gain est "
                   "trop faible pour être significatif. Peut être ajoutée au pipeline sans "
                   "risque notable ; à confirmer par un test apparié.")  # fmt: skip
    elif nuisible:
        verdict = ("**Recalibration non recommandée** : la correction apprise sur le passé "
                   "dégrade la log loss (écart instable d'une saison à l'autre).")
    elif ecart:
        verdict = ("**Recalibration non nécessaire** : l'écart détecté n'est pas stable d'une "
                   "saison à l'autre ; une correction apprise sur le passé ne l'améliore pas "
                   "hors échantillon.")  # fmt: skip
    else:
        verdict = ("**Recalibration non nécessaire** : le modèle est bien calibré et la "
                   "recalibration n'apporte aucun gain.")  # fmt: skip
    lignes.append(verdict)
    return "\n".join(f"- {s}" if i else s for i, s in enumerate(lignes))
