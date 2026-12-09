from percepcao.sistema import ConfigDecisao, Decisor, Deteccao

W, H = 1280, 720


def _verm(conf=0.9):
    return [Deteccao("semaforo_vermelho", conf, (600, 100, 630, 170))]


def test_um_quadro_isolado_nao_para():
    d = Decisor()
    cmds = [d.atualizar(d.semaforo_relevante(x, W, H)) for x in ([], _verm(), [], [], [])]
    assert "parar" not in cmds


def test_vermelho_persistente_para_e_verde_libera():
    d = Decisor()
    cmds = [d.atualizar(d.semaforo_relevante(_verm(), W, H)) for _ in range(4)]
    assert cmds[-1] == "parar"
    verde = [Deteccao("semaforo_verde", 0.9, (600, 100, 630, 170))]
    cmds = [d.atualizar(d.semaforo_relevante(verde, W, H)) for _ in range(3)]
    assert cmds[-1] == "seguir"


def test_ignora_semaforo_pequeno_lateral_ou_baixa_confianca():
    d = Decisor(ConfigDecisao())
    assert d.semaforo_relevante([Deteccao("semaforo_vermelho", 0.9, (600, 100, 603, 104))], W, H) is None
    assert d.semaforo_relevante([Deteccao("semaforo_vermelho", 0.9, (5, 100, 40, 170))], W, H) is None
    assert d.semaforo_relevante(_verm(0.2), W, H) is None


def test_semaforo_mais_proximo_vence():
    perto = Deteccao("semaforo_verde", 0.8, (600, 50, 660, 200))
    longe = Deteccao("semaforo_vermelho", 0.8, (700, 100, 712, 130))
    assert Decisor().semaforo_relevante([perto, longe], W, H) == "verde"
