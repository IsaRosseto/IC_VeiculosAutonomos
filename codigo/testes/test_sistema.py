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


def test_cor_semaforo_hsv():
    import numpy as np

    from percepcao.sistema import cor_semaforo_hsv

    def semaforo(cor_bgr, pos):
        img = np.full((60, 24, 3), 25, np.uint8)
        if cor_bgr is not None:
            img[pos:pos + 14, 5:19] = cor_bgr
        return img

    assert cor_semaforo_hsv(semaforo((30, 30, 230), 4)) == "semaforo_vermelho"
    assert cor_semaforo_hsv(semaforo((20, 200, 240), 23)) == "semaforo_amarelo"
    assert cor_semaforo_hsv(semaforo((60, 220, 40), 42)) == "semaforo_verde"
    assert cor_semaforo_hsv(semaforo(None, 0)) == "semaforo_apagado"


def test_semaforo_aceso_tem_prioridade_sobre_apagado():
    apagado = Deteccao("semaforo_apagado", 0.9, (600, 50, 640, 160))
    verde = Deteccao("semaforo_verde", 0.6, (700, 100, 720, 150))
    assert Decisor().semaforo_relevante([apagado, verde], W, H) == "verde"


def _placa(tipo, conf=0.9, caixa=(900, 300, 960, 360)):
    return Deteccao("placa_transito", 0.8, caixa, tipo=tipo, conf_tipo=conf)


def test_placa_pare_gera_parada_temporaria_e_depois_libera():
    d = Decisor(ConfigDecisao(quadros_parada=5, quadros_ignorar_pare=10))
    paradas = []
    for _ in range(20):
        tipo = d.placa_relevante([_placa("pare")], W, H)
        paradas.append(d.atualizar_placa(tipo))
    assert paradas[0] is False and paradas[1] is True      # 2 quadros com "pare" iniciam a parada
    assert sum(paradas) == 5                              # para por 5 quadros
    assert paradas[-1] is False                            # depois ignora a mesma placa


def test_placa_desconhecida_ou_a_esquerda_nao_conta():
    d = Decisor()
    assert d.placa_relevante([_placa("desconhecida")], W, H) is None
    assert d.placa_relevante([_placa("pare", caixa=(20, 300, 80, 360))], W, H) is None
    assert d.placa_relevante([_placa("pare", caixa=(900, 300, 905, 305))], W, H) is None


def test_limite_de_velocidade_fica_memorizado():
    d = Decisor()
    d.atualizar_placa(d.placa_relevante([_placa("limite_60")], W, H))
    d.atualizar_placa(None)
    assert d.limite_velocidade == 60


def test_pare_volta_a_valer_depois_que_a_placa_some():
    d = Decisor(ConfigDecisao(quadros_parada=3, quadros_ignorar_pare=4))
    seq = ["pare"] * 8 + [None] * 4 + ["pare"] * 3
    res = [d.atualizar_placa(t) for t in seq]
    assert sum(res[:12]) == 3          # uma parada só, mesmo com a placa visível por 8 quadros
    assert any(res[12:])               # nova placa depois de sumir: para de novo


def test_votacao_reduz_paradas_indevidas():
    from percepcao.avaliacao_decisao import simular

    df = simular({"1de1": (1, 1), "3de5": (3, 5)}, p_dets=(0.7,), ciclos=200)
    um, tres = df.iloc[0], df.iloc[1]
    assert tres["paradas_indevidas_por_1000_quadros"] < um["paradas_indevidas_por_1000_quadros"] / 10
    assert tres["atraso_medio_quadros"] > um["atraso_medio_quadros"]
