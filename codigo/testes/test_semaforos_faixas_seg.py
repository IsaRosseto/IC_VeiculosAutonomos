import numpy as np

from percepcao.faixas.segmentacao import polilinha_para_poligono
from percepcao.semaforos.classificador import ap50, recortar_semaforo


def test_ap50_perfeito_e_vazio():
    gts = {"a": [("semaforo_vermelho", (0, 0, 10, 20))], "b": [("semaforo_vermelho", (5, 5, 15, 25))]}
    preds = [("a", "semaforo_vermelho", 0.9, (0, 0, 10, 20)), ("b", "semaforo_vermelho", 0.8, (5, 5, 15, 25))]
    assert abs(ap50(preds, gts, "semaforo_vermelho")[0] - 1.0) < 1e-9
    assert ap50([], gts, "semaforo_vermelho")[0] == 0.0


def test_ap50_falso_positivo_com_confianca_maior():
    gts = {"a": [("semaforo_verde", (0, 0, 10, 20))]}
    preds = [("a", "semaforo_verde", 0.9, (50, 50, 60, 70)), ("a", "semaforo_verde", 0.5, (0, 0, 10, 20))]
    ap, n = ap50(preds, gts, "semaforo_verde")
    assert n == 1 and abs(ap - 0.5) < 1e-9


def test_recorte_semaforo_e_copia():
    img = np.zeros((100, 100, 3), np.uint8)
    r = recortar_semaforo(img, (40, 30, 50, 60))
    assert r.base is None and r.shape[0] == r.shape[1]


def test_poligono_da_polilinha_mais_largo_embaixo():
    poly = polilinha_para_poligono([[100, 100], [100, 700]], 720, esp_topo=2, esp_base=20)
    larg_topo = np.ptp(poly[np.isclose(poly[:, 1], 100), 0])
    larg_base = np.ptp(poly[np.isclose(poly[:, 1], 700), 0])
    assert larg_base > 3 * larg_topo  # 2 + 18*(100/720) ≈ 4,5 px no topo; ≈ 19,5 px na base


def test_nms_agnostico_mantem_a_caixa_mais_confiante():
    from percepcao.semaforos.classificador import nms_agnostico

    caixas = [(0, 0, 10, 20), (1, 0, 11, 20), (50, 50, 60, 70)]
    assert nms_agnostico(caixas, [0.3, 0.4, 0.2]) == [1, 2]
