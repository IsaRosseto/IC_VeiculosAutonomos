"""Cor do semáforo por um classificador (segundo estágio) e avaliação por cor.

O detector decide ao mesmo tempo *onde* está o semáforo e *qual a cor*. Como o
amarelo é raro no BDD100K (3.416 instâncias, contra 46.098 do vermelho e
79.374 do verde), o detector quase não aprende essa cor. Um classificador
dedicado, treinado só com recortes de semáforos e com as quatro cores
equilibradas por amostragem, separa as duas tarefas: o detector acha o
semáforo e o classificador decide a cor.

Este módulo também mede, no mesmo conjunto, três formas de decidir a cor:
o próprio detector, a heurística HSV (``semaforos.cor``) e o classificador.
"""

from __future__ import annotations

import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..dados.classes import CLASSES, ID

CORES = ["semaforo_vermelho", "semaforo_amarelo", "semaforo_verde", "semaforo_apagado"]
IDS_CORES = {ID[c]: c for c in CORES}


def recortar_semaforo(bgr: np.ndarray, caixa, margem: float = 0.15) -> np.ndarray | None:
    """Recorte quadrado em volta do semáforo (o semáforo é alto e estreito; o quadrado inclui contexto lateral)."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = caixa
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    lado = max(x2 - x1, y2 - y1) * (1 + 2 * margem)
    a, b = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    c, d = int(round(cx + lado / 2)), int(round(cy + lado / 2))
    a, b, c, d = max(0, a), max(0, b), min(w, c), min(h, d)
    if c - a < 3 or d - b < 3:
        return None
    return bgr[b:d, a:c].copy()  # cópia: uma view manteria a imagem inteira na memória


def _caixas_gt(txt: Path, w: int, h: int, lado_min: int):
    for linha in txt.read_text().splitlines():
        if not linha.strip():
            continue
        k, xc, yc, bw, bh = linha.split()
        k = int(k)
        if k not in IDS_CORES:
            continue
        bw, bh = float(bw) * w, float(bh) * h
        if max(bw, bh) < lado_min:
            continue
        xc, yc = float(xc) * w, float(yc) * h
        yield IDS_CORES[k], (xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2)


def preparar_recortes(pasta_bdd: Path, destino: Path, max_por_classe: int = 6000, max_val_por_classe: int = 1500,
                      lado_min: int = 12, semente: int = 0, largura: int = 1280, altura: int = 720) -> dict:
    """Recorta os semáforos anotados do BDD100K para treinar o classificador de cor.

    Treino: das imagens de treino; cada cor limitada a ``max_por_classe``
    recortes (o amarelo usa todos os que existem). Validação: das imagens de
    validação, limitada a ``max_val_por_classe`` por cor. Só semáforos com lado
    maior >= ``lado_min`` px.
    """
    pasta_bdd, destino = Path(pasta_bdd), Path(destino)
    rng = random.Random(semente)
    resumo = {}
    for split, origem, limite in (("train", "train", max_por_classe), ("val", "val", max_val_por_classe)):
        stems = sorted(p.stem for p in (pasta_bdd / "labels" / origem).glob("*.txt"))
        rng.shuffle(stems)
        por_cor = {c: [] for c in CORES}
        for stem in stems:
            if all(len(v) >= limite for v in por_cor.values()):
                break
            caixas = list(_caixas_gt(pasta_bdd / "labels" / origem / f"{stem}.txt", largura, altura, lado_min))
            caixas = [(c, b) for c, b in caixas if len(por_cor[c]) < limite]
            if not caixas:
                continue
            img = cv2.imread(str(pasta_bdd / "images" / origem / f"{stem}.jpg"))
            if img is None:
                continue
            for k, (cor, caixa) in enumerate(caixas):
                r = recortar_semaforo(img, caixa)
                if r is not None:
                    por_cor[cor].append((f"{stem}_{k}", r))
        for cor, lst in por_cor.items():
            pasta = destino / split / cor
            if pasta.exists():
                shutil.rmtree(pasta)
            pasta.mkdir(parents=True)
            for nome, r in lst[:limite]:
                cv2.imwrite(str(pasta / f"{nome}.png"), r)
        resumo[split] = {c: min(len(v), limite) for c, v in por_cor.items()}
    return resumo


class ClassificadorCor:
    def __init__(self, pesos: str, imgsz: int = 64, device=None):
        from ultralytics import YOLO

        self.modelo = YOLO(pesos)
        self.imgsz = imgsz
        self.device = device

    def classificar_recortes(self, recortes: list) -> list[tuple[str, float]]:
        saida = [("semaforo_apagado", 0.0)] * len(recortes)
        validos = [i for i, r in enumerate(recortes) if r is not None and r.size]
        for k in range(0, len(validos), 256):
            idx = validos[k:k + 256]
            res = self.modelo.predict([recortes[i] for i in idx], imgsz=self.imgsz, device=self.device, verbose=False)
            for i, r in zip(idx, res):
                saida[i] = (r.names[int(r.probs.top1)], float(r.probs.top1conf))
        return saida

    def __call__(self, bgr: np.ndarray, caixas: list) -> list[tuple[str, float]]:
        return self.classificar_recortes([recortar_semaforo(bgr, c) for c in caixas])


# ---------------------------------------------------------------------------
# Avaliação
# ---------------------------------------------------------------------------
def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def ap50(predicoes: list, gts: dict, classe: str) -> tuple[float, int]:
    """AP com IoU 0,5 (interpolação de todos os pontos, como no COCO/VOC 2010+).

    ``predicoes``: [(imagem, classe, conf, caixa)]; ``gts``: {imagem: [(classe, caixa)]}.
    """
    gt_c = {img: [b for c, b in lst if c == classe] for img, lst in gts.items()}
    n_gt = sum(len(v) for v in gt_c.values())
    preds = sorted([p for p in predicoes if p[1] == classe], key=lambda p: -p[2])
    usados = {img: np.zeros(len(v), bool) for img, v in gt_c.items()}
    tp = np.zeros(len(preds))
    for i, (img, _, _, caixa) in enumerate(preds):
        cand = gt_c.get(img, [])
        if not cand:
            continue
        ious = [_iou(caixa, g) for g in cand]
        j = int(np.argmax(ious))
        if ious[j] >= 0.5 and not usados[img][j]:
            usados[img][j] = True
            tp[i] = 1
    if n_gt == 0:
        return float("nan"), 0
    ctp = np.cumsum(tp)
    rec = ctp / n_gt
    prec = ctp / np.arange(1, len(preds) + 1) if len(preds) else np.array([])
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    k = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[k + 1] - mrec[k]) * mpre[k + 1])), n_gt


def nms_agnostico(caixas: list, confs: list, iou: float = 0.6) -> list[int]:
    """Índices mantidos após NMS sem considerar a classe.

    O detector pode devolver, para o mesmo semáforo, caixas de cores diferentes
    (por exemplo vermelho com 0,40 e amarelo com 0,30). Quando a cor passa a ser
    decidida por um classificador, essas caixas viram duplicatas da mesma cor;
    por isso elas são agrupadas antes da classificação, mantendo a de maior
    confiança.
    """
    ordem = sorted(range(len(caixas)), key=lambda i: -confs[i])
    mantidos = []
    for i in ordem:
        if all(_iou(caixas[i], caixas[j]) < iou for j in mantidos):
            mantidos.append(i)
    return mantidos


def avaliar_cor_ponta_a_ponta(pesos_detector: str, pasta_bdd: Path, pesos_cor: str | None = None,
                              limite: int | None = None, conf: float = 0.001, imgsz: int = 640,
                              device=None, largura: int = 1280, altura: int = 720) -> dict:
    """AP50 por cor de semáforo na validação, com a cor decidida pelo detector, por HSV e pelo classificador.

    As caixas e as confianças são sempre as do detector; muda só a cor atribuída
    a cada caixa de semáforo. Assim a diferença entre as três colunas mede só a
    decisão da cor.
    """
    from ultralytics import YOLO

    from .cor import cor_semaforo_hsv

    pasta_bdd = Path(pasta_bdd)
    det = YOLO(pesos_detector)
    cls = ClassificadorCor(pesos_cor, device=device) if pesos_cor else None
    stems = sorted(p.stem for p in (pasta_bdd / "labels" / "val").glob("*.txt"))
    if limite:
        stems = stems[:limite]
    gts, preds = {}, {"detector": [], "hsv": [], "classificador": []}
    for k in range(0, len(stems), 16):
        lote = stems[k:k + 16]
        imgs = [cv2.imread(str(pasta_bdd / "images" / "val" / f"{s}.jpg")) for s in lote]
        for s, img, r in zip(lote, imgs, det.predict(imgs, imgsz=imgsz, conf=conf, device=device, verbose=False)):
            gts[s] = [(c, b) for c, b in _caixas_gt(pasta_bdd / "labels" / "val" / f"{s}.txt", largura, altura, 0)]
            caixas, confs, classes = [], [], []
            for b in r.boxes:
                nome = r.names[int(b.cls)]
                if nome in CORES:
                    caixas.append(tuple(b.xyxy[0].tolist()))
                    confs.append(float(b.conf))
                    classes.append(nome)
            for caixa, cf, c_det in zip(caixas, confs, classes):
                preds["detector"].append((s, c_det, cf, caixa))
            # segundo estágio: semáforo sem cor (NMS sem classe) e a cor decidida por HSV ou pelo classificador
            idx = nms_agnostico(caixas, confs)
            caixas = [caixas[i] for i in idx]
            confs = [confs[i] for i in idx]
            recortes = [recortar_semaforo(img, c) for c in caixas]
            hsv = [cor_semaforo_hsv(img[max(0, int(c[1])):int(c[3]), max(0, int(c[0])):int(c[2])]) for c in caixas]
            cor_cls = cls.classificar_recortes(recortes) if cls and caixas else []
            for caixa, cf, c_hsv in zip(caixas, confs, hsv):
                preds["hsv"].append((s, c_hsv, cf, caixa))
            for caixa, cf, (c_cls, _) in zip(caixas, confs, cor_cls):
                preds["classificador"].append((s, c_cls, cf, caixa))
    tabela = {}
    for metodo, lst in preds.items():
        tabela[metodo] = {}
        for c in CORES:
            ap, n = ap50(lst, gts, c)
            tabela[metodo][c] = ap
        tabela[metodo]["media"] = float(np.nanmean([tabela[metodo][c] for c in CORES]))
    tabela["instancias"] = {c: sum(1 for v in gts.values() for cc, _ in v if cc == c) for c in CORES}
    tabela["imagens"] = len(stems)
    return tabela


def acuracia_recortes(pesos_cor: str, pasta_val: Path) -> dict:
    """Acurácia do classificador e da heurística HSV nos recortes de validação (semáforo já localizado)."""
    from .cor import cor_semaforo_hsv

    cls = ClassificadorCor(pesos_cor)
    verdade, recortes = [], []
    for c in CORES:
        for p in sorted((Path(pasta_val) / c).glob("*.png")):
            verdade.append(c)
            recortes.append(cv2.imread(str(p)))
    pred_cls = [p for p, _ in cls.classificar_recortes(recortes)]
    pred_hsv = [cor_semaforo_hsv(r) for r in recortes]
    out = {}
    for nome, pred in (("classificador", pred_cls), ("hsv", pred_hsv)):
        acc = {c: float(np.mean([p == c for p, v in zip(pred, verdade) if v == c])) for c in CORES}
        out[nome] = {"por_cor": acc, "media": float(np.mean(list(acc.values()))),
                     "global": float(np.mean([p == v for p, v in zip(pred, verdade)])),
                     "confusao": {v: dict(Counter(p for p, vv in zip(pred, verdade) if vv == v)) for v in CORES}}
    out["n"] = dict(Counter(verdade))
    return out
