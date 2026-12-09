"""Gera um mini-BDD100K artificial (mesma estrutura de pastas e JSON) para testes."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

CORES = {"red": (30, 30, 230), "yellow": (20, 200, 240), "green": (60, 200, 60), "none": (70, 70, 70)}


def gerar(raiz: Path, n_train=40, n_val=12, w=1280, h=720, semente=0) -> Path:
    rng = np.random.default_rng(semente)
    raiz = Path(raiz)
    lab = raiz / "bdd100k" / "labels"
    lab.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", n_train), ("val", n_val)):
        pasta = raiz / "bdd100k" / "images" / "100k" / split
        pasta.mkdir(parents=True, exist_ok=True)
        itens = []
        for i in range(n):
            img = np.full((h, w, 3), 90, np.uint8)
            img[: h // 2] = (180, 150, 120)
            rotulos = []
            for _ in range(rng.integers(1, 4)):
                cor = str(rng.choice(list(CORES), p=[0.4, 0.15, 0.35, 0.10]))
                x, y = int(rng.integers(50, w - 120)), int(rng.integers(20, h // 2 - 120))
                bw, bh = int(rng.integers(30, 60)), int(rng.integers(70, 120))
                cv2.rectangle(img, (x, y), (x + bw, y + bh), (25, 25, 25), -1)
                cy = {"red": y + bh // 6, "yellow": y + bh // 2, "green": y + 5 * bh // 6, "none": y + bh // 2}[cor]
                cv2.circle(img, (x + bw // 2, cy), bw // 3, CORES[cor], -1)
                rotulos.append({"category": "traffic light", "attributes": {"trafficLightColor": cor},
                                "box2d": {"x1": x, "y1": y, "x2": x + bw, "y2": y + bh}})
            if rng.random() < 0.7:
                x, y = int(rng.integers(50, w - 150)), int(rng.integers(h // 2, h - 150))
                cv2.rectangle(img, (x, y), (x + 120, y + 80), (40, 40, 200), -1)
                cv2.putText(img, "PARE", (x + 8, y + 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                rotulos.append({"category": "traffic sign", "box2d": {"x1": x, "y1": y, "x2": x + 120, "y2": y + 80}})
            # caixa que sai da imagem, para testar o recorte
            rotulos.append({"category": "car", "box2d": {"x1": -40, "y1": h - 100, "x2": 160, "y2": h + 30}})
            rotulos.append({"category": "lane/single white", "attributes": {"laneDirection": "parallel"},
                            "poly2d": [{"vertices": [[200, h], [600, h // 2 + 20]], "types": "LL", "closed": False}]})
            rotulos.append({"category": "lane/single white", "attributes": {"laneDirection": "parallel"},
                            "poly2d": [{"vertices": [[1080, h], [680, h // 2 + 20]], "types": "LL", "closed": False}]})
            nome = f"{split}_{i:04d}.jpg"
            # como no arquivo do Kaggle: parte das imagens de treino em subpastas trainA/trainB
            sub = pasta / ("trainA" if i % 3 == 1 else "trainB") if split == "train" and i % 3 else pasta
            sub.mkdir(exist_ok=True)
            cv2.imwrite(str(sub / nome), img)
            itens.append({"name": nome, "attributes": {"weather": "clear"}, "labels": rotulos})
        (lab / f"bdd100k_labels_images_{split}.json").write_text(json.dumps(itens))
    # pasta 10k que NÃO deve ser escolhida
    falsa = raiz / "bdd100k" / "images" / "10k" / "train"
    falsa.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(falsa / "x.jpg"), np.zeros((8, 8, 3), np.uint8))
    return raiz / "bdd100k"
