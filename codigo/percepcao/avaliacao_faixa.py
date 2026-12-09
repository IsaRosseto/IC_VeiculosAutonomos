"""Avaliação quantitativa do módulo de faixa.

* ``avaliar_sintetico``: cenas sintéticas com verdade exata, por cenário;
* ``avaliar_sequencia``: sequências temporais com oclusões, para medir o efeito
  da suavização e da retenção;
* ``avaliar_bdd``: imagens de validação do BDD100K, usando as anotações de faixa
  (``faixas_val.json`` gerado na conversão) como verdade.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import faixa_sintetica as fs
from .faixa import DetectorFaixa, intersecao


def _erro(det, gt, w):
    out = {"dois_lados": det.esquerda is not None and det.direita is not None,
           "tem_desvio": det.desvio is not None}
    out["erro_desvio"] = abs(det.desvio - gt["desvio"]) if det.ponto_fuga is not None else np.nan
    out["erro_desvio_base"] = abs(det.desvio_base - gt["desvio_base"]) if det.desvio_base is not None else np.nan
    erros_px = []
    for reta, chave in ((det.esquerda, "base_esq"), (det.direita, "base_dir")):
        if reta is not None and gt.get(chave) is not None:
            erros_px.append(abs(reta[0] * gt["altura"] + reta[1] - gt[chave]))
    out["erro_base_px"] = float(np.mean(erros_px)) if erros_px else np.nan
    return out


def avaliar_sintetico(detectores: dict, cenarios=None, n=200, semente=0, cam=None) -> pd.DataFrame:
    cam = cam or fs.Camera()
    cenarios = cenarios or list(fs.CENARIOS)
    linhas = []
    for cen in cenarios:
        rng = np.random.default_rng(semente)
        amostras = []
        for _ in range(n):
            cena = fs.amostrar_cena(rng, cen)
            img = fs.renderizar(cam, cena, rng)
            gt = fs.verdade(cam, cena) | {"altura": cam.altura}
            amostras.append((img, gt))
        for nome, fabrica in detectores.items():
            regs, tempos = [], []
            for img, gt in amostras:
                det = fabrica()  # quadros independentes: sem memória entre imagens
                t0 = time.perf_counter()
                r = det(img)
                tempos.append((time.perf_counter() - t0) * 1000)
                regs.append(_erro(r, gt, cam.largura))
            df = pd.DataFrame(regs)
            linhas.append({
                "cenario": cen, "detector": nome, "n": n,
                "taxa_dois_lados": df.dois_lados.mean(),
                "taxa_com_desvio": df.tem_desvio.mean(),
                "mae_desvio_vp": df.erro_desvio.mean(),
                "mae_desvio_base": df.erro_desvio_base.mean(),
                "erro_base_px_mediana": df.erro_base_px.median(),
                "acerto_vp_0.05": (df.erro_desvio < 0.05).sum() / n,
                "tempo_ms": float(np.median(tempos)),
            })
    return pd.DataFrame(linhas)


def avaliar_sequencia(detectores: dict, n_seq=10, n_quadros=120, p_oclusao=0.12, semente=0,
                      cenario="adverso", cam=None) -> pd.DataFrame:
    cam = cam or fs.Camera()
    linhas = []
    for nome, fabrica in detectores.items():
        regs = []
        rng = np.random.default_rng(semente)
        for s in range(n_seq):
            det = fabrica()
            ultimo = None
            for cena in fs.sequencia(rng, n_quadros, p_oclusao, cenario):
                img = fs.renderizar(cam, cena, rng)
                gt = fs.verdade(cam, cena)
                r = det(img)
                d = r.desvio_base
                saida = d is not None
                err = abs(d - gt["desvio_base"]) if saida else np.nan
                salto = abs(d - ultimo) if (saida and ultimo is not None) else np.nan
                if saida:
                    ultimo = d
                regs.append({"oculta": cena.oculta, "saida": saida, "erro": err, "salto": salto})
        df = pd.DataFrame(regs)
        linhas.append({
            "detector": nome, "quadros": len(df),
            "disponibilidade": df.saida.mean(),
            "disponibilidade_ocluidos": df[df.oculta].saida.mean() if df.oculta.any() else np.nan,
            "mae_desvio_base": df.erro.mean(),
            "p95_erro": df.erro.quantile(0.95),
            "salto_medio_quadro": df.salto.mean(),
        })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# BDD100K
# ---------------------------------------------------------------------------
def _reta_de_polilinha(pontos, h, y_min_frac=0.5):
    p = np.asarray(pontos, float)
    p = p[p[:, 1] >= h * y_min_frac] if (p[:, 1] >= h * y_min_frac).sum() >= 2 else p
    if len(p) < 2 or np.ptp(p[:, 1]) < 5:
        return None
    m, b = np.polyfit(p[:, 1], p[:, 0], 1)
    return float(m), float(b)


def faixas_ego(faixas: list, w=1280, h=720):
    """Escolhe, entre as faixas paralelas anotadas, a mais próxima à esquerda e à direita do centro."""
    cx = w / 2
    esq, dir_ = None, None
    for f in faixas:
        if f.get("direcao") and f["direcao"] != "parallel":
            continue
        reta = _reta_de_polilinha(f["pontos"], h)
        if reta is None:
            continue
        xb = reta[0] * h + reta[1]
        # em imagem, a borda esquerda tem x diminuindo quando y aumenta (m < 0)
        if reta[0] < 0 and xb < cx * 1.1 and (esq is None or xb > esq[0] * h + esq[1]):
            esq = reta
        elif reta[0] > 0 and xb > cx * 0.9 and (dir_ is None or xb < dir_[0] * h + dir_[1]):
            dir_ = reta
    return esq, dir_


def avaliar_bdd(pasta_dataset: Path, detectores: dict, limite=1000, semente=0) -> pd.DataFrame:
    import cv2

    pasta_dataset = Path(pasta_dataset)
    faixas = json.loads((pasta_dataset / "faixas_val.json").read_text())
    nomes = sorted(faixas)
    rng = np.random.default_rng(semente)
    if limite and len(nomes) > limite:
        nomes = list(rng.choice(nomes, limite, replace=False))
    amostras = []
    for nome in nomes:
        esq, dir_ = faixas_ego(faixas[nome])
        if esq is None or dir_ is None:
            continue
        vp = intersecao(esq, dir_)
        if vp is None:
            continue
        amostras.append((pasta_dataset / "images" / "val" / nome, esq, dir_, vp))
    linhas = []
    for nome_det, fabrica in detectores.items():
        regs = []
        for caminho, esq, dir_, vp in amostras:
            img = cv2.imread(str(caminho))
            if img is None:
                continue
            h, w = img.shape[:2]
            cx = w / 2
            gt = {"desvio": (vp[0] - cx) / cx, "altura": h,
                  "base_esq": esq[0] * h + esq[1], "base_dir": dir_[0] * h + dir_[1]}
            gt["desvio_base"] = ((gt["base_esq"] + gt["base_dir"]) / 2 - cx) / cx
            regs.append(_erro(fabrica()(img), gt, w))
        df = pd.DataFrame(regs)
        if df.empty:
            continue
        linhas.append({
            "detector": nome_det, "imagens": len(df),
            "taxa_dois_lados": df.dois_lados.mean(),
            "mae_desvio_vp": df.erro_desvio.mean(),
            "mae_desvio_base": df.erro_desvio_base.mean(),
            "erro_base_px_mediana": df.erro_base_px.median(),
        })
    return pd.DataFrame(linhas)


DETECTORES_PADRAO = {
    "classico (artigo)": DetectorFaixa.classico,
    "proposto": DetectorFaixa,
}
