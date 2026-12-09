import numpy as np

from percepcao.placas.classificador import LIMITES, PLACAS, ROTULOS_PLACAS, recortar


def test_tabela_de_placas():
    assert len(PLACAS) == 43 and PLACAS[14] == "pare" and PLACAS[13] == "de_a_preferencia"
    assert set(ROTULOS_PLACAS) == set(PLACAS) | {"outra"}
    assert all(k in PLACAS for k in LIMITES)


def test_recorte_quadrado_com_margem():
    img = np.zeros((100, 200, 3), np.uint8)
    r = recortar(img, (90, 40, 110, 60), margem=0.1)
    assert r.shape[:2] == (24, 24)
    assert recortar(img, (0, 0, 2, 2)) is None
