"""Q12 — Stratégies d'imputation des valeurs manquantes (mémoire, section B).

Données : le jeu d'équipes de l'expérimentation MAP6009 (``features.equipes``), soit
1 060 écarts local − visiteur (moyenne de saison à date, forme sur 10 matchs, repos, matchs
joués). Les valeurs **de chaque côté** (équipe locale, équipe visiteuse) sont conservées pour
pouvoir imputer un côté sans toucher à l'autre.

Stratégies (voir la fiche Q12) :

- ``M`` : médiane globale de l'écart, apprise sur la portion d'ajustement du pli ;
- ``E`` : moyenne équipe-saison à date du côté manquant (matchs terminés de la même saison,
  observations valides), puis écart recalculé ; reste manquant → ``M`` ;
- ``P`` : moyenne de la même statistique pour la même équipe sur la saison précédente, puis
  écart recalculé ; reste manquant (expansion, déménagement) → ``M`` ;
- ``N`` : NaN conservés, traitement natif de XGBoost.

Indicateurs d'absence : un indicateur par côté et par variable (``local`` / ``visiteur``),
dédoublonnés sur la portion d'ajustement (des centaines de variables partagent exactement le
même motif, p. ex. « premier match de la saison »). Variante exploratoire : indicateurs
**par cause** (début de saison, non défini, non mesuré).

Causes d'une valeur d'avant-match manquante (``cause_*``) :

- ``DEBUT`` : historique insuffisant (0 match joué pour ``_saison`` et ``repos``, < 3 pour
  ``_10``) ;
- ``NON_MESURE`` : la source n'a pas de ligne pour les matchs précédents de la fenêtre
  (ex. MoneyPuck absent pour un match) ;
- ``NON_DEFINI`` : la statistique existe mais n'est pas définie (dénominateur nul, ex. % en
  avantage numérique sans avantage numérique, % de tirs en avance sans jamais avoir mené).

    from nhl_forecast.experiences.imputation import preparer_donnees, executer_config

L'expérience est exécutée dans
``notebooks/04_memoire/B_representation/q12_imputation.ipynb``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from nhl_forecast.config import PROJECT_ROOT
from nhl_forecast.evaluation.preliminaire import (
    DEVELOPPEMENT,
    GRAINE,
    ACPKaiser,
    plis_chronologiques,
    predictions,
    separation_interne,
)
from nhl_forecast.features.equipes import (
    FENETRE,
    SEP,
    charger_equipes,
    colonnes_stats,
    construire_matchs,
    variables_avant_match,
)

PRED_DIR = PROJECT_ROOT / "results" / "predictions" / "q12_imputation"
OBSERVE, DEBUT, NON_DEFINI, NON_MESURE = 0, 1, 2, 3
NOMS_CAUSES = {DEBUT: "Début de saison", NON_DEFINI: "Non défini", NON_MESURE: "Non mesuré"}

PROFONDEURS = [2, 3, 4]
PARAMS_XGB = dict(objective="binary:logistic", eval_metric="logloss", learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                  tree_method="hist", random_state=GRAINE, n_jobs=-1)  # fmt: skip


# --------------------------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------------------------
@dataclass
class Donnees:
    matchs: pd.DataFrame  # un match par ligne (ordre de construire_matchs)
    noms: list[str]  # variables côté équipe (sans préfixe d_)
    D: np.ndarray  # écarts bruts (NaN = manquant)
    trous: tuple[np.ndarray, np.ndarray]  # (lignes, colonnes) des écarts manquants de D
    remplissage: dict[str, np.ndarray]  # "E", "P" : écart reconstruit à chaque trou (ou NaN)
    cause_L: np.ndarray  # cause par côté local (int8, OBSERVE si présent)
    cause_R: np.ndarray  # cause par côté visiteur

    def ecarts(self, strategie: str) -> np.ndarray:
        """Matrice des écarts après imputation des côtés par E ou P (NaN restants)."""
        X = self.D.copy()
        if strategie in self.remplissage:
            X[self.trous] = self.remplissage[strategie]
        return X


def _type_variable(nom: str) -> tuple[str, str | None]:
    """``("saison"|"recent"|"repos"|"joues", statistique de base)``."""
    if nom.endswith("_saison"):
        return "saison", nom.removesuffix("_saison")
    if nom.endswith(f"_{FENETRE}"):
        return "recent", nom.removesuffix(f"_{FENETRE}")
    return ("repos", "repos") if nom == "repos" else ("joues", None)


def _source_absente_avant(eq: pd.DataFrame, stats: list[str]) -> dict[str, pd.DataFrame]:
    """Par source : y a-t-il, parmi les matchs précédents de la saison (``saison``) ou des
    ``FENETRE`` derniers (``recent``), un match où la source n'a aucune valeur (non mesuré) ?"""
    cle = [eq["saison"], eq["teamId"]]
    sources = sorted({s.split(SEP)[0] for s in stats})
    absente = pd.DataFrame({src: eq[[s for s in stats if s.startswith(src + SEP)]]
                            .isna().all(axis=1).astype(int) for src in sources})  # fmt: skip
    prec = absente.groupby(cle).shift().fillna(0)
    saison = prec.groupby(cle).cumsum() > 0
    recent = (prec.groupby(cle).rolling(FENETRE, min_periods=1).sum()
              .reset_index(level=[0, 1], drop=True).reindex(eq.index) > 0)  # fmt: skip
    return {"saison": saison, "recent": recent}


def preparer_donnees() -> Donnees:
    """Construit les écarts bruts, les imputations de côté E et P, et les causes d'absence."""
    eq = charger_equipes()  # trié par date, match, domicile ; index 0..n-1
    assert eq.index.equals(pd.RangeIndex(len(eq))) and eq["date"].is_monotonic_increasing
    stats = colonnes_stats(eq)
    matchs = construire_matchs(eq)
    av = variables_avant_match(eq)
    noms = [c for c in av.columns if c not in ("gameId", "teamId", "domicile")]
    assert av.index.equals(eq.index)  # mêmes lignes, même ordre que ``eq``
    assert [f"d_{n}" for n in noms] == [c for c in matchs.columns if c.startswith("d_")]

    # --- P : moyenne de la saison précédente complète (connue avant la saison courante)
    brut = eq[["saison", "teamId", *stats]].copy()
    brut["repos"] = av["repos"]  # repos de chaque match (valeur brute)
    moy = brut.groupby(["saison", "teamId"]).mean()
    moy.index = moy.index.set_levels(moy.index.levels[0] + 1, level=0)  # saison s → s + 1
    prec = moy.reindex(pd.MultiIndex.from_frame(eq[["saison", "teamId"]])).to_numpy()
    col_base = {s: j for j, s in enumerate(moy.columns)}

    # --- causes (côté équipe)
    absente = _source_absente_avant(eq, stats)
    mj = av["matchs_joues"].to_numpy()
    V = av[noms].to_numpy(float)
    del av
    cause = np.zeros(V.shape, dtype=np.int8)
    pos = {n: j for j, n in enumerate(noms)}
    col_E = np.full(len(noms), -1)  # E : colonne _saison qui remplace une colonne _10
    col_P = np.full(len(noms), -1)  # P : colonne de la moyenne de la saison précédente
    for j, n in enumerate(noms):
        typ, base = _type_variable(n)
        if typ == "recent":
            col_E[j] = pos[f"{base}_saison"]
        if base is not None:
            col_P[j] = col_base[base]
        manq = np.isnan(V[:, j])
        if not manq.any():
            continue
        debut = mj < (3 if typ == "recent" else 1)
        if base in (None, "repos"):
            nm = np.zeros(len(V), bool)
        else:
            nm = absente[typ][base.split(SEP)[0]].to_numpy()
        cause[:, j] = np.where(~manq, OBSERVE, np.where(debut, DEBUT,
                               np.where(nm, NON_MESURE, NON_DEFINI)))  # fmt: skip

    # --- un match par ligne (local, visiteur), dans l'ordre de ``matchs``
    cles = pd.MultiIndex.from_frame(eq[["gameId", "domicile"]])
    ligne = pd.Series(np.arange(len(eq)), index=cles)
    iL = ligne.reindex(pd.MultiIndex.from_arrays([matchs["gameId"], np.ones(len(matchs), int)]))
    iR = ligne.reindex(pd.MultiIndex.from_arrays([matchs["gameId"], np.zeros(len(matchs), int)]))
    iL, iR = iL.to_numpy(), iR.to_numpy()
    D = V[iL] - V[iR]
    assert np.allclose(D, matchs[[f"d_{n}" for n in noms]].to_numpy(float), equal_nan=True)

    # --- E et P, seulement aux écarts manquants : côté observé conservé, côté manquant remplacé
    lig, col = np.nonzero(np.isnan(D))
    remplissage = {}
    for strat, cible, source in (("E", col_E, V), ("P", col_P, prec)):
        cotes = []
        for i_cote in (iL[lig], iR[lig]):
            v = V[i_cote, col]
            j = cible[col]
            rempl = np.where(j >= 0, source[i_cote, np.maximum(j, 0)], np.nan)
            cotes.append(np.where(np.isnan(v), rempl, v))
        remplissage[strat] = cotes[0] - cotes[1]
    return Donnees(matchs=matchs, noms=noms, D=D, trous=(lig, col), remplissage=remplissage,
                   cause_L=cause[iL], cause_R=cause[iR])  # fmt: skip


# --------------------------------------------------------------------------------------------
# Prétraitement d'un pli
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    modele: str  # "LR" ou "XGB"
    acp: bool
    strategie: str  # "M", "E", "P", "N"
    indicateurs: str = ""  # "", "I" (par côté), "Ic" (par côté et par cause)

    @property
    def variante(self) -> str:
        return self.strategie + (f"+{self.indicateurs}" if self.indicateurs else "")

    @property
    def bloc(self) -> str:
        return "ACP" if self.acp else "Sans ACP"

    @property
    def nom(self) -> str:
        return f"{self.modele} | {self.bloc} | {self.variante}"

    @property
    def fichier(self) -> str:
        return f"{self.modele}_{'acp' if self.acp else 'brut'}_{self.variante.replace('+', '_')}"


def indicateurs_distincts(ind: np.ndarray) -> np.ndarray:
    """Colonnes d'indicateurs (booléens) à garder : ni constantes, ni en double."""
    cols = np.flatnonzero(ind.any(axis=0) & ~ind.all(axis=0))
    _, premiers = np.unique(np.packbits(ind[:, cols], axis=0).T, axis=0, return_index=True)
    return cols[np.sort(premiers)]


class Pretraitement:
    """Imputation (+ ACP de Kaiser) + indicateurs, ajusté sur ``ajust`` seulement."""

    def __init__(self, d: Donnees, cfg: Config):
        self.d, self.cfg = d, cfg

    def _indicateurs(self, idx: np.ndarray) -> np.ndarray:
        cL, cR = self.d.cause_L[idx], self.d.cause_R[idx]
        if self.cfg.indicateurs == "I":
            blocs = [cL != OBSERVE, cR != OBSERVE]
        else:  # par cause
            blocs = [c == k for c in (cL, cR) for k in (DEBUT, NON_DEFINI, NON_MESURE)]
        return np.concatenate(blocs, axis=1)

    def fit(self, ajust: np.ndarray) -> Pretraitement:
        cfg, D = self.cfg, self.d.D
        if cfg.strategie != "N":
            with np.errstate(all="ignore"):
                med = np.nanmedian(D[ajust], axis=0)
            self.mediane_ = np.nan_to_num(med)
        if cfg.indicateurs:
            self.cols_ind_ = indicateurs_distincts(self._indicateurs(ajust))
        X = self._impute(ajust)
        if cfg.acp:
            self.echelle_ = StandardScaler().fit(X)
            self.acp_ = ACPKaiser(random_state=GRAINE).fit(self.echelle_.transform(X))
        elif cfg.modele == "LR":
            self.echelle_ = StandardScaler().fit(X)
        return self

    def _impute(self, idx: np.ndarray) -> np.ndarray:
        s = self.cfg.strategie
        X = self.d.D[idx]  # copie (indexation par tableau)
        if s in self.d.remplissage:  # E, P : écarts reconstruits aux trous des lignes ``idx``
            lig, col = self.d.trous
            rang = np.full(len(self.d.D), -1)
            rang[idx] = np.arange(len(idx))
            ok = rang[lig] >= 0
            X[rang[lig[ok]], col[ok]] = self.d.remplissage[s][ok]
        if s != "N":
            ou = np.isnan(X)
            X[ou] = np.take(self.mediane_, np.nonzero(ou)[1])
        return X

    def transform(self, idx: np.ndarray) -> np.ndarray:
        X = self._impute(idx)
        if self.cfg.acp:
            X = self.acp_.transform(self.echelle_.transform(X))
        elif self.cfg.modele == "LR":
            X = self.echelle_.transform(X)
        if self.cfg.indicateurs:
            X = np.hstack([X, self._indicateurs(idx)[:, self.cols_ind_].astype(float)])
        return X

    @property
    def n_indicateurs(self) -> int:
        return len(getattr(self, "cols_ind_", []))

    @property
    def n_composantes(self) -> int | None:
        return self.acp_.n_components_ if self.cfg.acp else None


# --------------------------------------------------------------------------------------------
# Exécution
# --------------------------------------------------------------------------------------------
def _infos_pli(d: Donnees, pre: Pretraitement, X: np.ndarray, temps: dict) -> dict:
    """Nombre de variables vues par le modèle final et temps de calcul du pli (secondes)."""
    return {
        "Variables d'origine": len(d.noms),
        "Composantes ACP": pre.n_composantes,
        "Indicateurs": pre.n_indicateurs,
        "Variables (modèle)": X.shape[1],
        **{f"Temps {k} (s)": v for k, v in temps.items()},
    }


def _pli_lr(d: Donnees, cfg: Config, pli: dict, y: np.ndarray):
    t0 = time.perf_counter()
    pre = Pretraitement(d, cfg).fit(pli["entr"])
    X = pre.transform(pli["entr"])
    t1 = time.perf_counter()
    m = LogisticRegression(max_iter=5000).fit(X, y[pli["entr"]])
    t2 = time.perf_counter()
    p = m.predict_proba(pre.transform(pli["test"]))[:, 1]
    temps = {"réglage": 0.0, "prétraitement": t1 - t0, "entraînement": t2 - t1,
             "total": time.perf_counter() - t0}  # fmt: skip
    return p, _infos_pli(d, pre, X, temps)


def _pli_xgb(d: Donnees, cfg: Config, pli: dict, y: np.ndarray):
    # (a) profondeur et nombre d'arbres : prétraitement ajusté sur l'ajustement seulement
    t0 = time.perf_counter()
    ajust, val = separation_interne(pli["entr"])
    pre = Pretraitement(d, cfg).fit(ajust)
    Za, Zv = pre.transform(ajust), pre.transform(val)
    essais = {}
    for prof in PROFONDEURS:
        m = XGBClassifier(**PARAMS_XGB, max_depth=prof, n_estimators=3000,
                          early_stopping_rounds=100)  # fmt: skip
        m.fit(Za, y[ajust], eval_set=[(Zv, y[val])], verbose=False)
        essais[prof] = (m.best_score, m.best_iteration + 1)
    prof = min(essais, key=lambda k: essais[k][0])
    perte, n_arbres = essais[prof]
    # (b) modèle final : prétraitement réajusté sur tout l'entraînement du pli
    t1 = time.perf_counter()
    pre = Pretraitement(d, cfg).fit(pli["entr"])
    X = pre.transform(pli["entr"])
    t2 = time.perf_counter()
    m = XGBClassifier(**PARAMS_XGB, max_depth=prof, n_estimators=n_arbres)
    m.fit(X, y[pli["entr"]])
    t3 = time.perf_counter()
    p = m.predict_proba(pre.transform(pli["test"]))[:, 1]
    temps = {"réglage": t1 - t0, "prétraitement": t2 - t1, "entraînement": t3 - t2,
             "total": time.perf_counter() - t0}  # fmt: skip
    return p, {**_infos_pli(d, pre, X, temps), "Profondeur": prof, "Arbres": n_arbres,
               "Log loss (validation)": perte}


def plis_developpement(matchs: pd.DataFrame) -> list[dict]:
    """Les 8 plis de développement seulement (2016-17 à 2023-24) ; 2024-25 et 2025-26 exclus."""
    plis = [p for p in plis_chronologiques(matchs) if p["phase"] == DEVELOPPEMENT]
    assert len(plis) == 8 and max(p["saison_test"] for p in plis) == 2023
    return plis


def executer_config(d: Donnees, cfg: Config, reutiliser: bool = False) -> pd.DataFrame:
    """Entraîne ``cfg`` sur les 8 plis de développement et retourne ses prédictions.

    Les prédictions sont sauvegardées dans ``PRED_DIR`` (relues par Q5, Q17…). Avec
    ``reutiliser=True``, une configuration déjà sauvegardée est relue au lieu d'être
    réentraînée (reprise après interruption seulement).
    """
    f = PRED_DIR / f"{cfg.fichier}.parquet"
    if reutiliser and f.exists():
        return pd.read_parquet(f)
    y = d.matchs["victoire_locale"].to_numpy()
    preds = []
    for pli in plis_developpement(d.matchs):
        p, info = (_pli_lr if cfg.modele == "LR" else _pli_xgb)(d, cfg, pli, y)
        preds.append(predictions(d.matchs, pli, p, cfg.nom).assign(
            modele_base=cfg.modele, bloc=cfg.bloc, variante=cfg.variante,
            **{k: v for k, v in info.items() if v is not None}))  # fmt: skip
    out = pd.concat(preds, ignore_index=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(f, index=False)
    return out


def configurations(exploratoires: bool = True) -> list[Config]:
    """Plan d'expérience de la fiche Q12 (+ indicateurs par cause, exploratoire)."""
    cfgs = []
    for modele in ("LR", "XGB"):
        for acp in (True, False):
            for s in ("M", "E", "P"):
                for i in ("", "I"):
                    cfgs.append(Config(modele, acp, s, i))
            if modele == "XGB" and not acp:
                cfgs += [Config("XGB", False, "N", ""), Config("XGB", False, "N", "I")]
            if exploratoires:
                cfgs.append(Config(modele, acp, "M", "Ic"))
    return cfgs


# --------------------------------------------------------------------------------------------
# Analyse : pertes appariées, bootstrap par blocs de 14 jours, intervalles simultanés
# --------------------------------------------------------------------------------------------
def pertes(preds: pd.DataFrame) -> pd.DataFrame:
    """Tableau large : une ligne par match testé, une colonne de log loss par configuration."""
    p = np.clip(preds["p"].to_numpy(), 1e-6, 1 - 1e-6)
    y = preds["y"].to_numpy()
    ll = preds.assign(ll=-(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return ll.pivot_table(index="gameId", columns="modele", values="ll")


def blocs_bootstrap(matchs: pd.DataFrame, gids: pd.Index, jours: int = 14) -> pd.DataFrame:
    """Saison et numéro de bloc de ``jours`` jours consécutifs (depuis le 1er match testé)."""
    m = matchs.set_index("gameId").loc[gids, ["saison", "date"]]
    debut = m.groupby("saison")["date"].transform("min")
    return pd.DataFrame({"saison": m["saison"], "bloc": (m["date"] - debut).dt.days // jours},
                        index=gids)  # fmt: skip


class Bootstrap:
    """Bootstrap par blocs (à l'intérieur de chaque saison), tirages réutilisés partout.

    La statistique est la moyenne, sur les saisons, de la moyenne par match dans la saison
    (même pondération que la log loss moyenne des 8 plis).
    """

    def __init__(self, blocs: pd.DataFrame, n_boot: int = 10_000, graine: int = GRAINE):
        rng = np.random.default_rng(graine)
        self.index = blocs.index
        self.saisons = []
        for _, g in blocs.groupby("saison"):
            codes, uniques = pd.factorize(g["bloc"])
            membres = np.zeros((len(uniques), len(blocs)))
            membres[codes, blocs.index.get_indexer(g.index)] = 1.0
            tirages = rng.integers(0, len(uniques), size=(n_boot, len(uniques)))
            comptes = np.zeros((n_boot, len(uniques)))
            np.add.at(comptes, (np.arange(n_boot)[:, None], tirages), 1)
            self.saisons.append((membres, comptes))

    def distribution(self, diff: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
        """Estimation et distribution bootstrap (n_boot × contrastes) de l'écart moyen."""
        diff = diff.loc[self.index]
        X = diff.to_numpy()
        est, boot = 0.0, 0.0
        for membres, comptes in self.saisons:
            somme = membres @ X  # (blocs × contrastes)
            taille = membres.sum(axis=1)
            est = est + somme.sum(axis=0) / taille.sum()
            boot = boot + (comptes @ somme) / (comptes @ taille)[:, None]
        k = len(self.saisons)
        return (pd.Series(est / k, index=diff.columns),
                pd.DataFrame(boot / k, columns=diff.columns))  # fmt: skip

    def intervalles(self, diff: pd.DataFrame, niveau: float = 0.95) -> pd.DataFrame:
        """IC simultanés (max-|t| sur la famille de contrastes) et IC individuels (percentiles).

        ``Confiance simultanée (%)`` : plus haut niveau auquel l'IC simultané exclut zéro. Elle
        dépasse 95 % exactement quand l'IC simultané à 95 % exclut zéro. Ce n'est pas la
        probabilité que la variante soit meilleure ; le sens est donné par le signe de l'écart.
        """
        est, boot = self.distribution(diff)
        se = boot.std(ddof=1)
        t_max = ((boot - est).abs() / se).max(axis=1)
        q = float(np.quantile(t_max, niveau))
        a = (1 - niveau) / 2
        return pd.DataFrame({
            "Écart moyen": est, "Erreur type": se,
            "IC simultané bas": est - q * se, "IC simultané haut": est + q * se,
            "Confiance simultanée (%)": confiance(est / se, t_max),
            "IC individuel bas": boot.quantile(a), "IC individuel haut": boot.quantile(1 - a),
            "q (max-t)": q, "Contrastes dans la famille": len(est),
        })  # fmt: skip

    def t_max(self, diff: pd.DataFrame) -> pd.Series:
        """Distribution bootstrap du plus grand |t| de la famille de contrastes ``diff``."""
        est, boot = self.distribution(diff)
        return ((boot - est).abs() / boot.std(ddof=1)).max(axis=1)

    def confiance_meilleure(self, diff: pd.DataFrame) -> pd.Series:
        """Confiance (%) que chaque variante soit meilleure que son comparateur.

        ``diff`` : perte de la variante − perte du comparateur, par match. Part des tirages
        bootstrap où l'écart moyen est négatif (test unilatéral) : 50 % = aucune indication,
        près de 0 % = variante moins bonne. Aucune correction pour comparaisons multiples.
        """
        return 100 * (self.distribution(diff)[1] < 0).mean()


def confiance(t: pd.Series, t_max: pd.Series) -> pd.Series:
    """Part (%) des tirages où le plus grand |t| de la famille est inférieur à |t| observé."""
    rangs = np.searchsorted(np.sort(t_max.to_numpy()), t.abs().to_numpy(), side="left")
    return pd.Series(100 * rangs / len(t_max), index=t.index)


def compacter(res: pd.DataFrame) -> pd.DataFrame:
    """Version compacte pour affichage : un IC par colonne, confiances tronquées à 0,1.

    La troncature (et non l'arrondi) évite d'afficher 95,0 quand le seuil n'est pas atteint.
    """
    out = res.copy()
    for ic in ("IC simultané", "IC individuel"):
        if f"{ic} bas" in out:
            i = out.columns.get_loc(f"{ic} bas")
            bas, haut = out.pop(f"{ic} bas"), out.pop(f"{ic} haut")
            textes = [f"[{b:+.4f} ; {h:+.4f}]" for b, h in zip(bas, haut, strict=True)]
            out.insert(i, f"{ic} 95 %", textes)
    for c in [c for c in out if c.startswith("Confiance")]:
        out[c] = [">99.9" if v >= 100 else f"{np.floor(round(v * 10, 6)) / 10:.1f}"
                  for v in out[c]]  # fmt: skip
    return out


def plis_ameliores(preds: pd.DataFrame, variante: str, comparateur: str) -> int:
    """Nombre de saisons testées où la log loss de ``variante`` < celle de ``comparateur``."""
    from nhl_forecast.evaluation.preliminaire import resultats_par_pli

    t = resultats_par_pli(preds[preds["modele"].isin([variante, comparateur])])
    t = t.pivot_table(index="Pli", columns="Modèle", values="Log loss")
    return int((t[variante] < t[comparateur]).sum())


def matchs_joues_min() -> pd.Series:
    """Par match : nombre de matchs déjà joués dans la saison par l'équipe qui en a le moins."""
    eq = charger_equipes().sort_values(["date", "gameId"])
    mj = eq.assign(mj=eq.groupby(["saison", "teamId"]).cumcount())
    return mj.groupby("gameId")["mj"].min()


def ecarts_par_tranche(L: pd.DataFrame, paires: list[tuple[str, str]],
                       bornes=(-1, 0, 2, 9, 200)) -> pd.DataFrame:  # fmt: skip
    """Écart moyen de log loss par tranche de matchs déjà joués (minimum des deux équipes).

    ``bornes`` : tranches ]a, b] de matchs déjà joués ; défaut 0, 1–2, 3–9, 10 et +.
    """
    mj = matchs_joues_min().reindex(L.index)
    etiquettes = [str(b) if b == a + 1 else (f"{a + 1}–{b}" if b < 200 else f"{a + 1} et +")
                  for a, b in pairwise(bornes)]  # fmt: skip
    tranche = pd.cut(mj, [b + 0.5 for b in bornes], labels=etiquettes)
    lignes = []
    for var, ref in paires:
        diff = (L[var] - L[ref]).groupby(tranche, observed=True)
        lignes.append(pd.DataFrame({"Variante": var, "Comparateur": ref,
                                    "Écart moyen": diff.mean(),
                                    "Matchs": diff.size()}))  # fmt: skip
    return pd.concat(lignes).rename_axis("Matchs joués (minimum des deux équipes)").reset_index()


# --------------------------------------------------------------------------------------------
# Plan d'analyse (familles de contrastes fixées avant de regarder les résultats)
# --------------------------------------------------------------------------------------------
BLOCS = ("ACP", "Sans ACP")
COMMUNES = ("M+I", "E", "E+I", "P", "P+I")  # stratégies communes aux deux modèles


def nom(modele: str, bloc: str, variante: str) -> str:
    return f"{modele} | {bloc} | {variante}"


def familles(noms_dispo: set[str]) -> dict[str, list[tuple[str, str, str]]]:
    """Contrastes ``(étiquette, variante, comparateur)`` ; différence = variante − comparateur.

    - ``decision`` : chaque variante contre la référence du même modèle (MAP6009 : M avec
      ACP), selon le critère de la fiche ;
    - ``imputation`` : chaque stratégie contre M du même bloc, pour isoler l'effet de
      l'imputation à représentation identique (sans valeur décisionnelle) ;
    - ``hypotheses`` : les contrastes de l'hypothèse de la fiche ;
    - ``exploratoire`` : indicateurs par cause (Ic) contre M et contre M+I.
    La différence de différences est construite à part (voir :func:`ecarts_interaction`).
    """
    fam = {"decision": [], "imputation": [], "hypotheses": [], "exploratoire": []}
    for mod in ("LR", "XGB"):
        for bloc in BLOCS:
            ref = nom(mod, bloc, "M")
            autres = list(COMMUNES) + (["N", "N+I"] if (mod, bloc) == ("XGB", "Sans ACP") else [])
            fam["imputation"] += [(f"{nom(mod, bloc, v)} − M", nom(mod, bloc, v), ref)
                                  for v in autres]  # fmt: skip
            for v in ("M+Ic",):
                fam["exploratoire"] += [(f"{nom(mod, bloc, v)} − M", nom(mod, bloc, v), ref),
                                        (f"{nom(mod, bloc, v)} − M+I", nom(mod, bloc, v),
                                         nom(mod, bloc, "M+I"))]  # fmt: skip
        ref_acp = nom(mod, "ACP", "M")
        candidats = [nom(mod, "ACP", v) for v in COMMUNES]
        candidats += [nom(mod, "Sans ACP", v)
                      for v in ("M", *COMMUNES, *(("N", "N+I") if mod == "XGB" else ()))]
        fam["decision"] += [(f"{n} − réf.", n, ref_acp) for n in candidats]
    fam["hypotheses"] = [
        ("H1 LR | ACP : M+I − M", nom("LR", "ACP", "M+I"), nom("LR", "ACP", "M")),
        ("H1 LR | Sans ACP : M+I − M", nom("LR", "Sans ACP", "M+I"), nom("LR", "Sans ACP", "M")),
        ("H2 XGB | Sans ACP : N − M+I", nom("XGB", "Sans ACP", "N"),
         nom("XGB", "Sans ACP", "M+I")),
    ]  # fmt: skip
    return {k: [c for c in v if c[1] in noms_dispo and c[2] in noms_dispo]
            for k, v in fam.items()}  # fmt: skip


def ecarts_interaction(L: pd.DataFrame) -> pd.DataFrame:
    """Différence de différences par match : (LR_s − LR_M) − (XGB_s − XGB_M)."""
    cols = {}
    for bloc in BLOCS:
        for s in COMMUNES:
            noms_ = [nom(m, bloc, v) for m in ("LR", "XGB") for v in (s, "M")]
            if set(noms_) <= set(L.columns):
                lr_s, lr_m, xg_s, xg_m = (L[n] for n in noms_)
                cols[f"{bloc} | {s} : (LR − M) − (XGB − M)"] = (lr_s - lr_m) - (xg_s - xg_m)
    return pd.DataFrame(cols)


def tester_famille(L: pd.DataFrame, preds: pd.DataFrame, boot: Bootstrap,
                   contrastes: list[tuple[str, str, str]]) -> pd.DataFrame:  # fmt: skip
    """IC simultanés + nombre de plis améliorés pour une famille de contrastes."""
    diff = pd.DataFrame({e: L[v] - L[r] for e, v, r in contrastes})
    out = boot.intervalles(diff)
    out.insert(0, "Variante", [v for _, v, _ in contrastes])
    out.insert(1, "Comparateur", [r for _, _, r in contrastes])
    out["Plis améliorés (/8)"] = [plis_ameliores(preds, v, r) for _, v, r in contrastes]
    out["Critère atteint"] = (out["Plis améliorés (/8)"] >= 6) & (out["IC simultané haut"] < 0)
    return out.rename_axis("Contraste").reset_index()
