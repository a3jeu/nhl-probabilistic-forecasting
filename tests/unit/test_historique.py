from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from nhl_forecast.experiences.historique import REF, VARIANTES, BayesEmpirique, Fixe
from nhl_forecast.experiences.imputation import indicateurs_distincts
from nhl_forecast.experiences.walkforward import nom_fichier
from nhl_forecast.features.historique import (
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


def _eq(x, saison=2020, equipe=1):
    n = len(x)
    return pd.DataFrame({"gameId": np.arange(n), "teamId": equipe, "saison": saison,
                         "date": pd.date_range("2020-10-01", periods=n), "x": x})  # fmt: skip


def test_poids_a_la_main():
    eq = _eq([1.0, np.nan, 4.0, 8.0, 100.0])
    e = resumer(eq, ["x"], exponentiel(1))[:, 0]
    assert np.isnan(e[0])
    assert e[3] == pytest.approx((4 + 1 / 4) / (1 + 1 / 4))
    c = resumer(eq, ["x"], cumulatif())[:, 0]
    assert c[4] == pytest.approx(13 / 3)
    w = 1 / (1 + np.exp((np.array([0, 1, 3]) - 4) / 1))
    lo = resumer(eq, ["x"], logistique(4))[:, 0]
    assert lo[4] == pytest.approx(w @ [8, 4, 1] / w.sum())


def test_mobile_egale_pandas():
    x = np.random.default_rng(0).normal(size=30)
    attendu = pd.Series(x).shift().rolling(5, min_periods=3).mean().to_numpy()
    np.testing.assert_allclose(resumer(_eq(x), ["x"], mobile(5))[:, 0], attendu)


@pytest.mark.parametrize("noyau", [cumulatif(), mobile(5), exponentiel(5), logistique(5)])
def test_aucune_fuite(noyau):
    x = np.arange(20.0)
    a = resumer(_eq(x), ["x"], noyau)
    x2 = x.copy()
    x2[10:] = 999  # changer le match 10 et les suivants ne touche pas les résumés 0 à 10
    b = resumer(_eq(x2), ["x"], noyau)
    np.testing.assert_array_equal(a[:11], b[:11])


def test_saisons_et_equipes_separees_ordre_quelconque():
    eq = pd.concat([_eq([1.0, 2.0]), _eq([10.0, 20.0], saison=2021),
                    _eq([5.0, 6.0], equipe=2)], ignore_index=True)  # fmt: skip
    attendu = [np.nan, 1, np.nan, 10, np.nan, 5]
    np.testing.assert_allclose(resumer(eq, ["x"], cumulatif())[:, 0], attendu)
    mel = eq.sample(frac=1, random_state=0)
    r = pd.Series(resumer(mel, ["x"], cumulatif())[:, 0], index=mel.index).sort_index()
    np.testing.assert_allclose(r, attendu)
    n = pd.Series(nombre_observations(mel, ["x"])[:, 0], index=mel.index).sort_index()
    assert n.tolist() == [0, 1, 0, 1, 0, 1]


def test_constante_retrecissement():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(400), 80)
    x = np.column_stack([rng.normal(0, 1, 400)[g] + rng.normal(0, 3, len(g)),
                         rng.normal(size=len(g))])  # fmt: skip
    mu, k = constante_retrecissement(x, g)
    assert k[0] == pytest.approx(9, rel=0.2)  # variance intra 9 / inter 1
    assert k[1] > 200  # hasard pur


def test_retrecir_moyenne_ponderee():
    eq = _eq([4.0, np.nan, 8.0, 100.0])
    somme, poids, n = sommes_ponderees(eq, ["x"], exponentiel(1))
    v = retrecir(somme, poids, np.array([2.0]), np.array([3.0]))[:, 0]
    assert v[0] == 2.0  # aucun match : moyenne de la ligue
    assert n[3, 0] == 2
    assert v[3] == pytest.approx((8 + 4 / 4 + 3 * 2) / (1 + 1 / 4 + 3))
    sans = retrecir(somme, poids, np.array([2.0]), np.array([0.0]))[1:, 0]
    np.testing.assert_allclose(sans, resumer(eq, ["x"], exponentiel(1))[1:, 0])


def test_correlations_ignore_nan():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(50, 2)), rng.normal(size=50)
    X[:5, 0] = np.nan
    r = correlations(X, y)
    assert r[0] == pytest.approx(np.corrcoef(X[5:, 0], y[5:])[0, 1])
    assert r[1] == pytest.approx(np.corrcoef(X[:, 1], y)[0, 1])


def test_noms_de_fichiers_uniques():
    noms = [REF, *VARIANTES]
    assert len({nom_fichier("LR", n) for n in noms}) == len(noms)
    assert len(VARIANTES) == len(set(VARIANTES)) == 31


def test_indicateurs_distincts():
    a, b = np.array([1, 0, 0, 1], bool), np.array([0, 1, 0, 0], bool)
    ind = np.column_stack([a, np.zeros(4, bool), b, a, np.ones(4, bool)])
    assert indicateurs_distincts(ind).tolist() == [0, 2]  # constantes et doublon retirés


def test_absences_avant_retrecissement():
    """Le rétrécissement comble la valeur, mais l'absence d'historique reste signalée."""
    n_obs = np.array([[0, 5], [3, 0], [4, 4], [2, 2]])
    cumul = np.where(n_obs == 0, np.nan, 1.0)
    h = SimpleNamespace(V={"C": cumul}, n_obs=n_obs, stats=["a", "b"], brut=np.ones((4, 2)),
                        groupes=np.array([1, 1, 2, 2]), iL=np.array([0, 2]), iR=np.array([1, 3]),
                        contexte=np.zeros((2, 2)), contexte_absent=np.zeros((4, 2), bool),
                        ecart=lambda c: cumul[[0, 2]] - cumul[[1, 3]])  # fmt: skip
    attendu = [[1, 0, 0, 0, 0, 1, 0, 0], [0] * 8]  # match 1 : a absent (local), b (visiteur)
    for rep in (BayesEmpirique(h, "BE"), Fixe(h, "C", ["C"])):
        X, choix = rep.matrice(np.array([0, 1]))
        assert rep.absences(choix).astype(int).tolist() == attendu
        assert np.isnan(X[0]).any() == (rep.nom == "C")
