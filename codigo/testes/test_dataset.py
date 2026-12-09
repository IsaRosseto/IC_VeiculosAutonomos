import yaml

from bdd_falso import gerar
from percepcao.dados.classes import ID, classe_do_rotulo
from percepcao.dados.bdd100k import caixa_para_yolo, converter_bdd100k, localizar_dataset


def test_caixa_normal():
    xc, yc, w, h = caixa_para_yolo(100, 200, 300, 400, 1280, 720)
    assert abs(xc - 200 / 1280) < 1e-9 and abs(yc - 300 / 720) < 1e-9
    assert abs(w - 200 / 1280) < 1e-9 and abs(h - 200 / 720) < 1e-9


def test_caixa_recortada_antes_da_conversao():
    # caixa de -50 a 150 em x: depois do recorte vai de 0 a 150
    xc, _, w, _ = caixa_para_yolo(-50, 10, 150, 50, 1280, 720)
    assert abs(xc - 75 / 1280) < 1e-9
    assert abs(w - 150 / 1280) < 1e-9


def test_caixa_invalida():
    assert caixa_para_yolo(10, 10, 10, 50) is None
    assert caixa_para_yolo(1300, 10, 1400, 50) is None


def test_cores_do_semaforo():
    assert classe_do_rotulo("traffic light", {"trafficLightColor": "red"}) == "semaforo_vermelho"
    assert classe_do_rotulo("traffic light", {"trafficLightColor": "Y"}) == "semaforo_amarelo"
    assert classe_do_rotulo("traffic light", {"trafficLightColor": "G"}) == "semaforo_verde"
    assert classe_do_rotulo("traffic light", {"trafficLightColor": "none"}) == "semaforo_apagado"
    assert classe_do_rotulo("traffic light", {}) == "semaforo_apagado"
    assert classe_do_rotulo("traffic sign", None) == "placa_transito"
    assert classe_do_rotulo("drivable area", None) is None


def test_localiza_100k_e_nao_10k(tmp_path):
    origem = gerar(tmp_path, 4, 2)
    c = localizar_dataset(origem)
    assert "100k" in str(c["train_imagens"])
    assert c["train_json"].name == "bdd100k_labels_images_train.json"


def test_conversao_completa(tmp_path):
    origem = gerar(tmp_path, 20, 6)
    destino = tmp_path / "saida"
    r = converter_bdd100k(origem, destino)
    assert r["splits"]["train"]["imagens"] == 20
    assert len(list((destino / "labels" / "train").glob("*.txt"))) == 20
    assert (destino / "images" / "train" / "train_0000.jpg").exists()
    # imagens em subpastas (trainA/trainB) também são encontradas
    assert (destino / "images" / "train" / "train_0001.jpg").exists()
    assert r["splits"]["train"]["imagens_sem_arquivo"] == 0
    dados = yaml.safe_load((destino / "data.yaml").read_text())
    assert "path" not in dados and dados["nc"] == 13
    assert dados["val"] == "val.txt" and (destino / "val.txt").read_text().count(".jpg") == 6
    # todas as coordenadas normalizadas em [0, 1]
    for txt in (destino / "labels" / "train").glob("*.txt"):
        for linha in txt.read_text().split("\n"):
            if linha:
                v = list(map(float, linha.split()[1:]))
                assert all(0 <= x <= 1 for x in v)
    # balanceamento repete imagens com amarelo/apagado
    lista = (destino / "train_balanceado.txt").read_text().split()
    assert len(lista) >= 20
    b = r["balanceamento"]
    assert b["fatores"]["semaforo_amarelo"] >= 1
    assert (destino / "faixas_val.json").exists()
    assert r["splits"]["train"]["instancias"]["semaforo_vermelho"] > 0
    assert ID["semaforo_vermelho"] == 9


def test_subconjunto(tmp_path):
    from percepcao.dados.bdd100k import gerar_subconjunto

    origem = gerar(tmp_path, 20, 6)
    destino = tmp_path / "saida"
    converter_bdd100k(origem, destino)
    r = gerar_subconjunto(destino, 8, 3, semente=1)
    assert r["imagens_treino"] == 8 and r["imagens_val"] == 3
    dados = yaml.safe_load((destino / "data_sub8.yaml").read_text())
    linhas = (destino / dados["train"]).read_text().split()
    assert len(set(linhas)) == 8 and len(linhas) >= 8
    assert gerar_subconjunto(destino, 8, 3, semente=1)["imagens_treino"] == 8
    assert (destino / dados["train"]).read_text().split() == linhas  # reprodutível
