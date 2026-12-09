import numpy as np

from percepcao.faixas import sintetica as fs
from percepcao.faixas.geometrica import DetectorFaixa, intersecao


def test_intersecao():
    # x = -y + 500 e x = y - 100 se cruzam em y = 300, x = 200
    assert intersecao((-1, 500), (1, -100)) == (200.0, 300.0)


def test_verdade_centralizada():
    cam = fs.Camera()
    gt = fs.verdade(cam, fs.Cena())
    assert abs(gt["desvio"]) < 1e-9 and abs(gt["desvio_base"]) < 1e-6


def test_guinada_move_ponto_de_fuga_e_deslocamento_nao():
    cam = fs.Camera()
    assert fs.verdade(cam, fs.Cena(guinada_graus=5))["desvio"] < -0.05
    assert abs(fs.verdade(cam, fs.Cena(deslocamento=0.5))["desvio"]) < 1e-9
    assert fs.verdade(cam, fs.Cena(deslocamento=0.5))["desvio_base"] < 0


def test_detector_em_cena_limpa():
    cam = fs.Camera()
    rng = np.random.default_rng(3)
    erros = []
    for _ in range(15):
        cena = fs.amostrar_cena(rng, "normal")
        gt = fs.verdade(cam, cena)
        r = DetectorFaixa()(fs.renderizar(cam, cena, rng))
        if r.desvio_base is not None:
            erros.append(abs(r.desvio_base - gt["desvio_base"]))
    assert len(erros) >= 12
    assert np.median(erros) < 0.05


def test_retencao_temporal():
    cam = fs.Camera()
    rng = np.random.default_rng(0)
    det = DetectorFaixa()
    det(fs.renderizar(cam, fs.Cena(tracejada_dir=False), rng))
    r = det(fs.renderizar(cam, fs.Cena(oculta=True), rng))
    assert r.estimado and r.desvio is not None
    r_cl = DetectorFaixa.classico()(fs.renderizar(cam, fs.Cena(oculta=True), rng))
    assert r_cl.desvio is None
