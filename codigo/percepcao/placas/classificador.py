"""Reconhecimento do tipo de placa (segundo estágio da detecção).

O BDD100K tem uma única classe ``traffic sign``: o detector encontra a placa,
mas não sabe qual é. Este módulo classifica o recorte da caixa em um dos 43
tipos do GTSRB (German Traffic Sign Recognition Benchmark), que segue a
Convenção de Viena — a mesma base da sinalização brasileira (pare octogonal,
limite de velocidade em círculo com borda vermelha, dê a preferência em
triângulo invertido etc.).

Fluxo: YOLO (``placa_transito``) -> recorte com margem -> classificador
(YOLO11n-cls) -> tipo da placa + confiança. Abaixo do limiar de confiança a
placa fica como ``desconhecida`` (por exemplo, placas de nome de rua, que não
existem no GTSRB).
"""

from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path

import numpy as np

# Índice = ClassId do GTSRB
PLACAS = [
    "limite_20", "limite_30", "limite_50", "limite_60", "limite_70", "limite_80",
    "fim_limite_80", "limite_100", "limite_120",
    "proibido_ultrapassar", "proibido_ultrapassar_caminhao",
    "cruzamento_preferencial", "via_preferencial", "de_a_preferencia", "pare",
    "transito_proibido", "proibido_caminhao", "sentido_proibido",
    "perigo", "curva_esquerda", "curva_direita", "curva_dupla", "pista_irregular",
    "pista_escorregadia", "estreitamento_direita", "obras", "semaforo_adiante", "pedestres",
    "criancas", "ciclistas", "neve_gelo", "animais",
    "fim_restricoes", "vire_direita", "vire_esquerda", "siga_em_frente",
    "em_frente_ou_direita", "em_frente_ou_esquerda", "mantenha_direita", "mantenha_esquerda",
    "rotatoria", "fim_proibido_ultrapassar", "fim_proibido_ultrapassar_caminhao",
]

ROTULOS_PLACAS = {
    "limite_20": "Limite 20 km/h", "limite_30": "Limite 30 km/h", "limite_50": "Limite 50 km/h",
    "limite_60": "Limite 60 km/h", "limite_70": "Limite 70 km/h", "limite_80": "Limite 80 km/h",
    "fim_limite_80": "Fim do limite 80", "limite_100": "Limite 100 km/h", "limite_120": "Limite 120 km/h",
    "proibido_ultrapassar": "Proibido ultrapassar", "proibido_ultrapassar_caminhao": "Proibido ultrapassar (caminhão)",
    "cruzamento_preferencial": "Cruzamento com preferência", "via_preferencial": "Via preferencial",
    "de_a_preferencia": "Dê a preferência", "pare": "Pare", "transito_proibido": "Trânsito proibido",
    "proibido_caminhao": "Proibido caminhão", "sentido_proibido": "Sentido proibido", "perigo": "Perigo",
    "curva_esquerda": "Curva à esquerda", "curva_direita": "Curva à direita", "curva_dupla": "Curva dupla",
    "pista_irregular": "Pista irregular", "pista_escorregadia": "Pista escorregadia",
    "estreitamento_direita": "Estreitamento à direita", "obras": "Obras", "semaforo_adiante": "Semáforo adiante",
    "pedestres": "Pedestres", "criancas": "Crianças", "ciclistas": "Ciclistas", "neve_gelo": "Neve / gelo",
    "animais": "Animais", "fim_restricoes": "Fim das restrições", "vire_direita": "Vire à direita",
    "vire_esquerda": "Vire à esquerda", "siga_em_frente": "Siga em frente",
    "em_frente_ou_direita": "Em frente ou à direita", "em_frente_ou_esquerda": "Em frente ou à esquerda",
    "mantenha_direita": "Mantenha-se à direita", "mantenha_esquerda": "Mantenha-se à esquerda",
    "rotatoria": "Rotatória", "fim_proibido_ultrapassar": "Fim da proibição de ultrapassar",
    "fim_proibido_ultrapassar_caminhao": "Fim da proibição de ultrapassar (caminhão)",
    "outra": "Outra placa (fora do catálogo)",
}

CLASSE_OUTRA = "outra"
# tipos do GTSRB que também existem nas vias americanas do BDD100K com aparência parecida;
# recortes do BDD previstos como um deles com confiança alta não entram na classe "outra"
TIPOS_COMUNS_BDD = ("pare", "de_a_preferencia", "sentido_proibido")

LIMITES = {"limite_20": 20, "limite_30": 30, "limite_50": 50, "limite_60": 60, "limite_70": 70,
           "limite_80": 80, "limite_100": 100, "limite_120": 120}

MARGEM_GTSRB = 0.10  # as imagens do GTSRB têm ~10% de margem em volta da placa


def _ligar(src: Path, dst: Path):
    try:
        os.symlink(os.path.relpath(src.resolve(), dst.parent.resolve()), dst)
    except OSError:
        shutil.copy2(src, dst)


def preparar_gtsrb(origem: Path, destino: Path, frac_val: float = 0.1, semente: int = 0) -> dict:
    """Organiza o GTSRB no formato de classificação do Ultralytics.

    ``destino/{train,val,test}/<placa>/<imagem>.png``. A validação é separada
    por *track* (as ~30 fotos da mesma placa física ficam juntas), para não
    haver imagens quase idênticas em treino e validação. O teste é o conjunto
    oficial de 12.630 imagens.
    """
    import random

    origem, destino = Path(origem), Path(destino)
    if destino.exists():
        shutil.rmtree(destino)
    rng = random.Random(semente)
    contagem = {"train": 0, "val": 0, "test": 0}
    for cid, nome in enumerate(PLACAS):
        pasta = origem / "Train" / str(cid)
        arquivos = sorted(pasta.glob("*.png"))
        tracks = sorted({a.name.split("_")[1] for a in arquivos})
        rng.shuffle(tracks)
        n_val = max(1, round(frac_val * len(tracks)))
        val = set(tracks[:n_val])
        for a in arquivos:
            split = "val" if a.name.split("_")[1] in val else "train"
            alvo = destino / split / nome / a.name
            alvo.parent.mkdir(parents=True, exist_ok=True)
            _ligar(a, alvo)
            contagem[split] += 1
    with open(origem / "Test.csv", newline="") as f:
        for linha in csv.DictReader(f):
            nome = PLACAS[int(linha["ClassId"])]
            a = origem / linha["Path"]
            alvo = destino / "test" / nome / a.name
            alvo.parent.mkdir(parents=True, exist_ok=True)
            _ligar(a, alvo)
            contagem["test"] += 1
    return contagem


def recortar(bgr: np.ndarray, caixa, margem: float = MARGEM_GTSRB) -> np.ndarray | None:
    """Recorte quadrado da caixa com margem, como nas imagens do GTSRB."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = caixa
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    lado = max(x2 - x1, y2 - y1) * (1 + 2 * margem)
    a, b = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    c, d = int(round(cx + lado / 2)), int(round(cy + lado / 2))
    a, b, c, d = max(0, a), max(0, b), min(w, c), min(h, d)
    if c - a < 4 or d - b < 4:
        return None
    return bgr[b:d, a:c].copy()  # cópia: uma view manteria a imagem inteira na memória


class ClassificadorPlacas:
    """Classifica recortes de placas; abaixo de ``limiar`` devolve ``desconhecida``."""

    def __init__(self, pesos: str, limiar: float = 0.6, tamanho_min: int = 12, imgsz: int = 64, device=None):
        from ultralytics import YOLO

        self.modelo = YOLO(pesos)
        self.limiar = limiar
        self.tamanho_min = tamanho_min
        self.imgsz = imgsz
        self.device = device

    def classificar_recortes(self, recortes: list) -> list[tuple[str, float]]:
        validos = [i for i, r in enumerate(recortes) if r is not None and min(r.shape[:2]) >= self.tamanho_min]
        saida = [("desconhecida", 0.0)] * len(recortes)
        if not validos:
            return saida
        res = self.modelo.predict([recortes[i] for i in validos], imgsz=self.imgsz, device=self.device,
                                  verbose=False)
        for i, r in zip(validos, res):
            k = int(r.probs.top1)
            conf = float(r.probs.top1conf)
            nome = r.names[k]
            if nome == CLASSE_OUTRA:
                nome = "desconhecida"
            saida[i] = (nome if conf >= self.limiar else "desconhecida", conf)
        return saida

    def __call__(self, bgr: np.ndarray, caixas: list) -> list[tuple[str, float]]:
        return self.classificar_recortes([recortar(bgr, c) for c in caixas])


def avaliar_teste(pesos: str, pasta_teste: Path, imgsz: int = 64, limiar: float = 0.6, device=None) -> dict:
    """Acurácia no teste oficial do GTSRB, por classe, e efeito do limiar de rejeição."""
    import cv2
    from ultralytics import YOLO

    modelo = YOLO(pesos)
    nomes = modelo.names
    idx = {v: k for k, v in nomes.items()}
    verdade, pred, conf = [], [], []
    arquivos = sorted(Path(pasta_teste).glob("*/*.png"))
    for i in range(0, len(arquivos), 256):
        lote = arquivos[i:i + 256]
        imgs = [cv2.imread(str(a)) for a in lote]
        for a, r in zip(lote, modelo.predict(imgs, imgsz=imgsz, device=device, verbose=False)):
            verdade.append(idx[a.parent.name])
            pred.append(int(r.probs.top1))
            conf.append(float(r.probs.top1conf))
    verdade, pred, conf = map(np.asarray, (verdade, pred, conf))
    acerto = verdade == pred
    por_classe = {nomes[c]: {"n": int((verdade == c).sum()), "acuracia": float(acerto[verdade == c].mean())}
                  for c in sorted(set(verdade.tolist()))}
    aceitos = conf >= limiar
    matriz = np.zeros((len(nomes), len(nomes)), int)
    for v, p in zip(verdade, pred):
        matriz[v, p] += 1
    return {
        "imagens": int(len(verdade)),
        "acuracia": float(acerto.mean()),
        "acuracia_macro": float(np.mean([v["acuracia"] for v in por_classe.values()])),
        "limiar": limiar,
        "fracao_aceita": float(aceitos.mean()),
        "acuracia_aceitos": float(acerto[aceitos].mean()) if aceitos.any() else float("nan"),
        "por_classe": por_classe,
        "matriz_confusao": matriz.tolist(),
        "nomes": [nomes[i] for i in range(len(nomes))],
    }


def gerar_classe_outra(pasta_bdd: Path, destino: Path, pesos_triagem: str, n_treino: int = 4000,
                       n_val: int = 400, lado_min: int = 16, semente: int = 0, limiar_triagem: float = 0.9) -> dict:
    """Cria a classe ``outra`` com recortes reais de placas do BDD100K (rótulos de treino).

    O BDD100K tem placas que não existem no GTSRB (nome de rua, sentido único,
    advertência americana em losango amarelo, propaganda). Sem uma classe para
    elas, o classificador força cada recorte para o tipo conhecido mais parecido.
    Os recortes vêm das caixas anotadas no *treino* do BDD (a validação do BDD
    fica livre para avaliar). Recortes que o classificador de triagem
    (``pesos_triagem``, treinado só com o GTSRB) reconhece como pare, dê a
    preferência ou sentido proibido com confiança >= ``limiar_triagem`` ficam de
    fora, porque provavelmente são essas placas de verdade.
    """
    import random

    import cv2

    from ..dados.classes import ID

    pasta_bdd, destino = Path(pasta_bdd), Path(destino)
    rng = random.Random(semente)
    stems = sorted(p.stem for p in (pasta_bdd / "labels" / "train").glob("*.txt"))
    rng.shuffle(stems)
    triagem = ClassificadorPlacas(pesos_triagem, limiar=0.0)
    alvo_total = n_treino + n_val
    recortes, excluidos = [], 0
    for stem in stems:
        if len(recortes) >= alvo_total:
            break
        linhas = [l.split() for l in (pasta_bdd / "labels" / "train" / f"{stem}.txt").read_text().splitlines() if l]
        placas = [l for l in linhas if int(l[0]) == ID["placa_transito"]]
        if not placas:
            continue
        img = cv2.imread(str(pasta_bdd / "images" / "train" / f"{stem}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        caixas = []
        for _, xc, yc, bw, bh in placas:
            xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
            if min(bw, bh) >= lado_min:
                caixas.append((xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2))
        if not caixas:
            continue
        cortes = [recortar(img, c) for c in caixas]
        for k, (corte, (tipo, conf)) in enumerate(zip(cortes, triagem.classificar_recortes(cortes))):
            if corte is None:
                continue
            if tipo in TIPOS_COMUNS_BDD and conf >= limiar_triagem:
                excluidos += 1
                continue
            recortes.append((f"{stem}_{k}", corte))
    rng.shuffle(recortes)
    for split, lote in (("val", recortes[:n_val]), ("train", recortes[n_val:alvo_total])):
        pasta = destino / split / CLASSE_OUTRA
        if pasta.exists():
            shutil.rmtree(pasta)
        pasta.mkdir(parents=True)
        for nome, corte in lote:
            cv2.imwrite(str(pasta / f"{nome}.png"), corte)
    return {"treino": len(recortes[n_val:alvo_total]), "val": len(recortes[:n_val]),
            "excluidos_triagem": excluidos}
