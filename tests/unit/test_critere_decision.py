import numpy as np
import pandas as pd
import pytest

from nhl_forecast.evaluation.comparaison import (
    COL_CONFIANCE,
    bootstrap_matchs,
    evaluer_contrastes,
    retenir_variante,
)


def _cas(n_par_pli=(100, 300), n_plis=8):
    """Référence, une variante nettement meilleure et une variante sans effet."""
    rng = np.random.default_rng(0)
    plis = pd.Series(np.repeat(np.arange(1, n_plis + 1), np.resize(n_par_pli, n_plis)))
    ref = rng.normal(0.68, 0.1, len(plis))
    bruit = rng.normal(0, 0.05, len(plis))
    L = pd.DataFrame({"ref": ref, "bonne": ref - 0.02 + bruit, "nulle": ref + bruit - bruit.mean()})
    return L, plis


def test_estimation_est_la_moyenne_des_plis():
    L, plis = _cas()
    diff = pd.DataFrame({"d": L["bonne"] - L["ref"]})
    est, boot = bootstrap_matchs(diff, plis, n_boot=2000)
    assert est["d"] == pytest.approx(diff["d"].groupby(plis).mean().mean())
    # Erreur type analytique d'un rééchantillonnage des matchs à l'intérieur de chaque pli
    g = diff["d"].groupby(plis)
    se = np.sqrt((g.var(ddof=0) / g.size()).sum()) / plis.nunique()
    assert boot["d"].std() == pytest.approx(se, rel=0.06)


def test_critere_exige_les_deux_conditions():
    L, plis = _cas()
    contrastes = [("b", "bonne", "ref"), ("n", "nulle", "ref")]
    res = evaluer_contrastes(L, plis, contrastes, n_boot=2000).set_index("Variante")
    assert res.loc["bonne", "Critère atteint"] and not res.loc["nulle", "Critère atteint"]
    assert res.loc["bonne", "Plis améliorés (/8)"] == 8 and res.loc["bonne", COL_CONFIANCE] > 99
    strict = evaluer_contrastes(L, plis, contrastes, plis_min=9, n_boot=2000)
    assert not strict["Critère atteint"].any()  # IC négatif, mais trop peu de plis


def test_retenir_variante():
    res = pd.DataFrame({"Variante": ["a", "b", "c"], "Comparateur": "ref",
                        "Critère atteint": [True, True, False]})  # fmt: skip
    ll = pd.Series({"ref": 0.68, "a": 0.67, "b": 0.66, "c": 0.60})
    assert retenir_variante(res, ll, "ref") == "b"
    assert retenir_variante(res.assign(**{"Critère atteint": False}), ll, "ref") == "ref"


def test_matchs_non_apparies_refuses():
    L, plis = _cas()
    L.loc[0, "bonne"] = np.nan
    with pytest.raises(ValueError):
        evaluer_contrastes(L, plis, [("b", "bonne", "ref")], n_boot=10)
