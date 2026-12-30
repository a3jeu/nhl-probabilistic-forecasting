"""Exécution walk-forward d'une représentation quelconque, avec les modèles de référence.

Mêmes chaînes que celles retenues à l'issue de Q12, mais indépendantes de la façon dont les
variables sont construites : une *représentation* fournit une matrice d'écarts (NaN permis),
signale les valeurs absentes de chaque côté et peut apprendre des choix sur les données
d'ajustement du pli.

- ``LR``  : médiane → standardisation → ACP de Kaiser → régression logistique ;
- ``XGB`` : NaN conservés (traitement natif) + indicateurs d'absence par côté, ni constants ni en
  double sur l'ajustement, sans ACP → XGBoost (profondeur et nombre d'arbres choisis sur les
  20 % les plus récents de l'entraînement, puis réajustement sur tout l'entraînement).

    from nhl_forecast.experiences.walkforward import executer
    preds, choix = executer(representation, "LR", matchs, plis)
"""

from __future__ import annotations

import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from nhl_forecast.evaluation.preliminaire import (
    GRAINE,
    ACPKaiser,
    predictions,
    separation_interne,
)
from nhl_forecast.experiences.imputation import PARAMS_XGB, PROFONDEURS, indicateurs_distincts


class Representation(Protocol):
    nom: str

    def matrice(self, ajust: np.ndarray) -> tuple[np.ndarray, Any]:
        """``(X, choix)`` : X pour tous les matchs ; ``choix`` appris sur ``ajust`` ou None."""

    def absences(self, choix: Any) -> np.ndarray:
        """Booléens (matchs × côtés-variables) : absences avant imputation ou rétrécissement."""


def _imputer(X: np.ndarray, ajust: np.ndarray, *autres: np.ndarray) -> list[np.ndarray]:
    """Lignes ``ajust`` puis ``autres``, NaN remplacés par la médiane de ``ajust``."""
    with np.errstate(all="ignore"):
        mediane = np.nan_to_num(np.nanmedian(X[ajust], axis=0))
    return [np.where(np.isnan(X[i]), mediane, X[i]) for i in (ajust, *autres)]


def _avec_indicateurs(rep: Representation, ajust: np.ndarray, *autres: np.ndarray):
    """Écarts (NaN conservés) + indicateurs d'absence choisis sur ``ajust``.

    Retourne ``([lignes ajust, lignes autres…], choix, nombre d'indicateurs)``.
    """
    X, choix = rep.matrice(ajust)
    absent = rep.absences(choix)
    cols = indicateurs_distincts(absent[ajust])
    blocs = [np.hstack([X[i], absent[np.ix_(i, cols)].astype(float)]) for i in (ajust, *autres)]
    return blocs, choix, len(cols)


def _pli_lr(rep: Representation, pli: dict, y: np.ndarray):
    t0 = time.perf_counter()
    X, choix = rep.matrice(pli["entr"])
    Xa, Xt = _imputer(X, pli["entr"], pli["test"])
    echelle = StandardScaler().fit(Xa)
    Za = echelle.transform(Xa)
    acp = ACPKaiser(random_state=GRAINE).fit(Za)
    Za = acp.transform(Za)
    t1 = time.perf_counter()
    m = LogisticRegression(max_iter=5000).fit(Za, y[pli["entr"]])
    t2 = time.perf_counter()
    p = m.predict_proba(acp.transform(echelle.transform(Xt)))[:, 1]
    return p, choix, {
        "Variables d'origine": X.shape[1], "Composantes ACP": acp.n_components_,
        "Variables (modèle)": Za.shape[1],
        "Temps réglage (s)": 0.0, "Temps prétraitement (s)": t1 - t0,
        "Temps entraînement (s)": t2 - t1, "Temps total (s)": time.perf_counter() - t0,
    }  # fmt: skip


def _pli_xgb(rep: Representation, pli: dict, y: np.ndarray, graine: int):
    params = {**PARAMS_XGB, "random_state": graine}
    t0 = time.perf_counter()
    ajust, val = separation_interne(pli["entr"])
    (Xa, Xv), _, _ = _avec_indicateurs(rep, ajust, val)
    essais = {}
    for prof in PROFONDEURS:
        m = XGBClassifier(**params, max_depth=prof, n_estimators=3000,
                          early_stopping_rounds=100)  # fmt: skip
        m.fit(Xa, y[ajust], eval_set=[(Xv, y[val])], verbose=False)
        essais[prof] = (m.best_score, m.best_iteration + 1)
    prof = min(essais, key=lambda k: essais[k][0])
    perte, n_arbres = essais[prof]
    t1 = time.perf_counter()
    (Xe, Xt), choix, n_ind = _avec_indicateurs(rep, pli["entr"], pli["test"])
    t2 = time.perf_counter()
    m = XGBClassifier(**params, max_depth=prof, n_estimators=n_arbres)
    m.fit(Xe, y[pli["entr"]])
    t3 = time.perf_counter()
    p = m.predict_proba(Xt)[:, 1]
    return p, choix, {
        "Variables d'origine": Xe.shape[1] - n_ind, "Indicateurs": n_ind,
        "Variables (modèle)": Xe.shape[1],
        "Temps réglage (s)": t1 - t0, "Temps prétraitement (s)": t2 - t1,
        "Temps entraînement (s)": t3 - t2, "Temps total (s)": time.perf_counter() - t0,
        "Profondeur": prof, "Arbres": n_arbres, "Log loss (validation)": perte,
    }  # fmt: skip


def executer(rep: Representation, modele: str, matchs: pd.DataFrame, plis: list[dict],
             graine: int = GRAINE) -> tuple[pd.DataFrame, dict[int, Any]]:  # fmt: skip
    """Prédictions hors échantillon (format commun) et choix appris, pour chaque pli."""
    y = matchs["victoire_locale"].to_numpy()
    preds, choix = [], {}
    for pli in plis:
        if modele == "LR":
            p, c, infos = _pli_lr(rep, pli, y)
        elif modele == "XGB":
            p, c, infos = _pli_xgb(rep, pli, y, graine)
        else:
            raise ValueError(f"Modèle inconnu : {modele!r}")
        choix[pli["pli"]] = c
        preds.append(predictions(matchs, pli, p, f"{modele} | {rep.nom}").assign(
            modele_base=modele, variante=rep.nom, graine=graine, **infos))  # fmt: skip
    return pd.concat(preds, ignore_index=True), choix


def nom_fichier(modele: str, nom: str, graine: int = GRAINE) -> str:
    """Nom de fichier ASCII d'une configuration, ex. ``XGB_mobile_10_matchs_g42``.

    « × » et « + » sont écrits « x » et « plus » : « A × B » et « A + B » restent distincts.
    """
    nom = nom.replace("×", " x ").replace("+", " plus ")
    ascii_ = unicodedata.normalize("NFKD", nom).encode("ascii", "ignore").decode().lower()
    return f"{modele}_{re.sub('[^a-z0-9]+', '_', ascii_).strip('_')}_g{graine}"


def executer_et_sauver(rep: Representation, modele: str, matchs: pd.DataFrame, plis: list[dict],
                       dossier: Path, graine: int = GRAINE,
                       reutiliser: bool = False) -> pd.DataFrame:  # fmt: skip
    """:func:`executer`, puis sauvegarde des prédictions dans ``dossier``.

    ``reutiliser=True`` relit une configuration déjà sauvegardée (reprise après interruption).
    """
    f = dossier / f"{nom_fichier(modele, rep.nom, graine)}.parquet"
    if reutiliser and f.exists():
        preds = pd.read_parquet(f)
        if set(preds["variante"]) != {rep.nom} or set(preds["graine"]) != {graine}:
            raise ValueError(f"{f.name} contient une autre configuration que {rep.nom!r}")
        return preds
    preds, _ = executer(rep, modele, matchs, plis, graine)
    dossier.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(f, index=False)
    return preds
