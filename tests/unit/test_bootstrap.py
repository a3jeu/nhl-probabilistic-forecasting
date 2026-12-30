import numpy as np
import pandas as pd

from nhl_forecast.evaluation.comparaison import texte_confiance
from nhl_forecast.experiences.imputation import Bootstrap, compacter


def _cas():
    rng = np.random.default_rng(3)
    n = 600
    saison, bloc = np.repeat([1, 2, 3], n // 3), np.tile(np.arange(20), 30)
    blocs = pd.DataFrame({"saison": saison, "bloc": bloc})
    moyennes = np.linspace(-0.3, 0.3, 13)
    diff = pd.DataFrame({f"c{i}": rng.normal(m, 1, n) for i, m in enumerate(moyennes)})
    return Bootstrap(blocs, n_boot=2000), diff


def test_confiance_coherente_avec_ic_simultane():
    boot, diff = _cas()
    for niveau in (0.5, 0.8, 0.95):
        r = boot.intervalles(diff, niveau)
        exclut = (r["IC simultané bas"] > 0) | (r["IC simultané haut"] < 0)
        assert exclut.any() and not exclut.all()
        assert (exclut == (r["Confiance simultanée (%)"] >= 100 * niveau)).all()


def test_confiance_baisse_avec_la_taille_de_la_famille():
    boot, diff = _cas()
    seul = boot.intervalles(diff[["c2"]])["Confiance simultanée (%)"].iloc[0]
    assert boot.intervalles(diff)["Confiance simultanée (%)"]["c2"] < seul


def test_compacter_tronque():
    res = pd.DataFrame({"IC simultané bas": [-0.2, -0.1, -0.3],
                        "IC simultané haut": [0.1, 0.2, -0.1],
                        "Confiance simultanée (%)": [94.99, 95.0, 100.0]})  # fmt: skip
    out = compacter(res)
    assert list(out["Confiance simultanée (%)"]) == ["94.9", "95.0", ">99.9"]
    assert out["IC simultané 95 %"].iloc[0] == "[-0.2000 ; +0.1000]"


def test_confiance_meilleure_suit_le_signe_de_l_ecart():
    boot, diff = _cas()
    c = boot.confiance_meilleure(diff)
    assert c["c0"] > 99 and c["c12"] < 1  # écart négatif = variante meilleure
    np.testing.assert_allclose(boot.confiance_meilleure(-diff), 100 - c)


def test_texte_confiance():
    valeurs = [np.nan, 0.0, 0.1, 94.99, 99.99, 100.0]
    assert [texte_confiance(v) for v in valeurs] == ["—", "<0.1", "0.1", "94.9", "99.9", ">99.9"]
