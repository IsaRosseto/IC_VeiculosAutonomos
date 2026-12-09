"""Detecção de faixa aprendida: segmentação das marcações (YOLO11n-seg) + ajuste geométrico.

O detector geométrico (Canny + Hough) acerta só ~1/3 das bordas em cenas
urbanas reais do BDD100K: qualquer borda forte (carro, sombra, capô, meio-fio)
vira candidata a faixa. Aqui uma rede de segmentação aprende, com as próprias
anotações de faixa do BDD100K, *quais pixels são marcação de faixa*; o ajuste
de retas, o ponto de fuga e o desvio continuam os mesmos do módulo geométrico
(``DetectorFaixa``), só que aplicados sobre a máscara prevista em vez das
bordas do Canny. Assim a comparação entre os dois isola o efeito da etapa
aprendida.

As anotações de faixa do BDD100K são polilinhas (``poly2d``). Para treinar a
segmentação, cada polilinha de marcação paralela à via vira um polígono com
espessura que cresce em direção à base da imagem (efeito de perspectiva).
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

from .geometrica import DetectorFaixa, ParametrosFaixa

TIPOS_EXCLUIDOS = {"crosswalk"}


def polilinha_para_poligono(pontos, h: int, esp_topo: float = 3.0, esp_base: float = 18.0) -> np.ndarray | None:
    """Engrossa uma polilinha em um polígono; a espessura vai de ``esp_topo`` (y=0) a ``esp_base`` (y=h)."""
    p = np.asarray(pontos, float)
    if len(p) < 2:
        return None
    # densifica para o polígono acompanhar curvas suaves
    seg = []
    for a, b in zip(p[:-1], p[1:]):
        n = max(2, int(np.hypot(*(b - a)) // 20) + 1)
        seg.append(np.linspace(a, b, n, endpoint=False))
    p = np.vstack(seg + [p[-1:]])
    d = np.gradient(p, axis=0)
    norm = np.hypot(d[:, 0], d[:, 1])
    norm[norm == 0] = 1
    nrm = np.stack([-d[:, 1] / norm, d[:, 0] / norm], 1)
    esp = esp_topo + (esp_base - esp_topo) * np.clip(p[:, 1] / h, 0, 1)
    esq = p + nrm * (esp[:, None] / 2)
    dir_ = p - nrm * (esp[:, None] / 2)
    return np.vstack([esq, dir_[::-1]])


def _faixas_da_imagem(rotulos: list) -> list:
    out = []
    for r in rotulos:
        if not str(r.get("category", "")).startswith("lane"):
            continue
        a = r.get("attributes") or {}
        if a.get("laneDirection", "parallel") != "parallel" or str(a.get("laneType", "")).lower() in TIPOS_EXCLUIDOS:
            continue
        for poly in r.get("poly2d") or []:
            v = poly.get("vertices") if isinstance(poly, dict) else None
            if v and len(v) >= 2:
                out.append([[float(x), float(y)] for x, y in v])
    return out


def extrair_faixas(json_path: Path, nomes: set | None = None) -> dict:
    """Lê (em streaming) as polilinhas de marcação paralela de um JSON do BDD100K."""
    from ..dados.bdd100k import _ler_itens

    out = {}
    for item in _ler_itens(Path(json_path)):
        nome = Path(item.get("name", "")).name
        if nomes is not None and nome not in nomes:
            continue
        fx = _faixas_da_imagem(item.get("labels") or [])
        if fx:
            out[nome] = fx
    return out


def amostra_avaliacao(faixas_val: dict, limite: int = 2000, semente: int = 0) -> set:
    """Mesmo sorteio de ``faixas.avaliacao.avaliar_bdd`` (para não usar essas imagens no treino)."""
    nomes = sorted(faixas_val)
    rng = np.random.default_rng(semente)
    if limite and len(nomes) > limite:
        nomes = sorted(rng.choice(nomes, limite, replace=False))
    return set(nomes)


def preparar_dataset(pasta_bdd: Path, json_treino: Path, destino: Path, n_treino: int = 6000, n_val: int = 500,
                     semente: int = 0, largura: int = 1280, altura: int = 720) -> dict:
    """Monta o dataset de segmentação (1 classe: ``marcacao_faixa``) no formato do Ultralytics.

    Treino: ``n_treino`` imagens sorteadas do treino do BDD100K que têm faixa
    anotada. Validação (só para acompanhar o treino): ``n_val`` imagens da
    validação do BDD100K **fora** da amostra usada em ``ic.py faixa-bdd``.
    """
    pasta_bdd, destino = Path(pasta_bdd), Path(destino)
    rng = random.Random(semente)
    stems_treino = sorted(p.stem for p in (pasta_bdd / "labels" / "train").glob("*.txt"))
    candidatos = set(rng.sample(stems_treino, min(len(stems_treino), n_treino * 2)))
    fx_treino = extrair_faixas(json_treino, {f"{s}.jpg" for s in candidatos})
    nomes_treino = sorted(fx_treino)
    rng.shuffle(nomes_treino)
    nomes_treino = sorted(nomes_treino[:n_treino])

    fx_val_todas = json.loads((pasta_bdd / "faixas_val.json").read_text())
    proibidas = amostra_avaliacao(fx_val_todas)
    fx_val = {}
    for nome, lst in fx_val_todas.items():
        if nome in proibidas:
            continue
        pts = [f["pontos"] for f in lst
               if f.get("direcao", "parallel") == "parallel" and str(f.get("tipo", "")).lower() not in TIPOS_EXCLUIDOS]
        if pts:
            fx_val[nome] = pts
    nomes_val = sorted(fx_val)
    rng.shuffle(nomes_val)
    nomes_val = sorted(nomes_val[:n_val])

    resumo = {}
    for split, nomes, fx, origem in (("train", nomes_treino, fx_treino, "train"), ("val", nomes_val, fx_val, "val")):
        pi, pl = destino / "images" / split, destino / "labels" / split
        pi.mkdir(parents=True, exist_ok=True)
        pl.mkdir(parents=True, exist_ok=True)
        n_poly = 0
        for nome in nomes:
            img = (pasta_bdd / "images" / origem / nome).resolve()
            alvo = pi / nome
            if not alvo.exists():
                os.symlink(img, alvo)
            linhas = []
            for pts in fx[nome]:
                poly = polilinha_para_poligono(pts, altura)
                if poly is None:
                    continue
                poly[:, 0] = np.clip(poly[:, 0] / largura, 0, 1)
                poly[:, 1] = np.clip(poly[:, 1] / altura, 0, 1)
                linhas.append("0 " + " ".join(f"{v:.5f}" for v in poly.ravel()))
            n_poly += len(linhas)
            (pl / f"{Path(nome).stem}.txt").write_text("\n".join(linhas) + "\n")
        (destino / f"{split}.txt").write_text("".join(f"./images/{split}/{n}\n" for n in nomes))
        resumo[split] = {"imagens": len(nomes), "poligonos": n_poly}
    (destino / "data.yaml").write_text("train: train.txt\nval: val.txt\nnc: 1\nnames:\n  0: marcacao_faixa\n")
    return resumo


class DetectorFaixaSeg(DetectorFaixa):
    """Mesmo ajuste geométrico do ``DetectorFaixa``, aplicado à máscara prevista pela segmentação."""

    def __init__(self, pesos: str, parametros: ParametrosFaixa | None = None, conf: float = 0.25,
                 imgsz: int = 640, device=None, modelo=None):
        p = parametros or ParametrosFaixa(usar_cor=False)
        super().__init__(p)
        if modelo is None:
            from ultralytics import YOLO
            modelo = YOLO(pesos)
        self.modelo = modelo
        self.pesos = pesos
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def reiniciar(self):
        self.__init__(self.pesos, self.p, self.conf, self.imgsz, self.device, modelo=self.modelo)

    def mascara(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        r = self.modelo.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False,
                                retina_masks=True)[0]
        m = np.zeros((h, w), np.uint8)
        if r.masks is not None:
            dados = r.masks.data.cpu().numpy()
            if dados.shape[1:] != (h, w):
                dados = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST) for x in dados])
            m[(dados > 0.5).any(0)] = 255
        return m

    def bordas(self, bgr: np.ndarray) -> np.ndarray:
        from .geometrica import mascara_roi

        h, w = bgr.shape[:2]
        m = self.mascara(bgr)
        # o eixo de cada marcação (esqueleto aproximado por erosão) dá retas mais limpas que a borda da máscara
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        return cv2.bitwise_and(m, mascara_roi(h, w, self.p))
