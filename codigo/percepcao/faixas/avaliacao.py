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

from . import sintetica as fs
from .geometrica import DetectorFaixa, intersecao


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
TIPOS_IGNORADOS = {"crosswalk"}


def _reta_de_polilinha(pontos, h, y_min_frac=0.5):
    p = np.asarray(pontos, float)
    if len(p) < 2:
        return None
    baixo = p[p[:, 1] >= h * y_min_frac]
    if len(baixo) >= 2:
        p = baixo
    if np.ptp(p[:, 1]) < 10:
        return None
    m, b = np.polyfit(p[:, 1], p[:, 0], 1)
    return float(m), float(b), float(p[:, 1].max())


def faixas_ego(faixas: list, w=1280, h=720, y_ref_frac=0.8, incl_max=2.5, y_min_frac=0.6):
    """Bordas esquerda e direita da faixa do veículo a partir das anotações do BDD100K.

    Considera só marcações paralelas ao sentido da via (exclui faixa de pedestre),
    íngremes na imagem (|dx/dy| < ``incl_max``, o que descarta meio-fio e faixas
    de vias transversais) e que chegam à parte de baixo da imagem (ponto mais
    baixo abaixo de ``y_min_frac``·h). Entre as candidatas, a esquerda é a de
    maior x na linha de referência à esquerda do centro, e a direita a de menor x
    à direita. A linha de referência fica em 0,8·h, acima do capô.
    """
    cx = w / 2
    y_ref = y_ref_frac * h
    esq = dir_ = None
    for f in faixas:
        if f.get("direcao") and f["direcao"] != "parallel":
            continue
        if str(f.get("tipo", "")).lower() in TIPOS_IGNORADOS:
            continue
        r = _reta_de_polilinha(f["pontos"], h)
        if r is None:
            continue
        m, b, y_max = r
        if abs(m) > incl_max or y_max < y_min_frac * h:
            continue
        x_ref = m * y_ref + b
        if m < 0 and x_ref < cx and (esq is None or x_ref > esq[0] * y_ref + esq[1]):
            esq = (m, b)
        elif m > 0 and x_ref > cx and (dir_ is None or x_ref < dir_[0] * y_ref + dir_[1]):
            dir_ = (m, b)
    return esq, dir_


def _erro_bdd(det, esq, dir_, w, h, y_ref):
    cx = w / 2
    out = {"dois_lados": det.esquerda is not None and det.direita is not None}
    vp = intersecao(esq, dir_)
    out["erro_desvio"] = (abs(det.desvio - (vp[0] - cx) / cx)
                          if det.ponto_fuga is not None and vp is not None else np.nan)
    gt_e, gt_d = esq[0] * y_ref + esq[1], dir_[0] * y_ref + dir_[1]
    erros = [abs(r[0] * y_ref + r[1] - g) for r, g in ((det.esquerda, gt_e), (det.direita, gt_d)) if r is not None]
    out["erro_base_px"] = float(np.mean(erros)) if erros else np.nan
    if out["dois_lados"]:
        centro = (det.esquerda[0] * y_ref + det.esquerda[1] + det.direita[0] * y_ref + det.direita[1]) / 2
        out["erro_centro"] = abs((centro - cx) / cx - ((gt_e + gt_d) / 2 - cx) / cx)
    else:
        out["erro_centro"] = np.nan
    return out


def avaliar_bdd(pasta_dataset: Path, detectores: dict, limite=1000, semente=0, y_ref_frac=0.8,
                exemplos: Path | None = None) -> pd.DataFrame:
    """Compara cada detector com as bordas anotadas, na linha y = 0,8·h (acima do capô)."""
    import cv2

    pasta_dataset = Path(pasta_dataset)
    faixas = json.loads((pasta_dataset / "faixas_val.json").read_text())
    nomes = sorted(faixas)
    rng = np.random.default_rng(semente)
    if limite and len(nomes) > limite:
        nomes = sorted(rng.choice(nomes, limite, replace=False))
    amostras = []
    for nome in nomes:
        esq, dir_ = faixas_ego(faixas[nome], y_ref_frac=y_ref_frac)
        if esq is not None and dir_ is not None:
            amostras.append((nome, esq, dir_))
    linhas = []
    for nome_det, fabrica in detectores.items():
        regs = []
        for nome, esq, dir_ in amostras:
            img = cv2.imread(str(pasta_dataset / "images" / "val" / nome))
            if img is None:
                continue
            h, w = img.shape[:2]
            regs.append(_erro_bdd(fabrica()(img), esq, dir_, w, h, y_ref_frac * h))
        df = pd.DataFrame(regs)
        if df.empty:
            continue
        linhas.append({
            "detector": nome_det, "imagens_avaliadas": len(df), "imagens_amostradas": len(nomes),
            "taxa_dois_lados": df.dois_lados.mean(),
            "mae_desvio_vp": df.erro_desvio.mean(),
            "mediana_desvio_vp": df.erro_desvio.median(),
            "acerto_vp_0.05": (df.erro_desvio < 0.05).sum() / len(df),
            "mae_centro": df.erro_centro.mean(),
            "erro_borda_px_mediana": df.erro_base_px.median(),
            "acerto_borda_30px": (df.erro_base_px < 30).sum() / len(df),
        })
    if exemplos is not None:
        _salvar_exemplos(pasta_dataset, amostras[:8], detectores, Path(exemplos), y_ref_frac)
    return pd.DataFrame(linhas)


def _salvar_exemplos(pasta_dataset, amostras, detectores, destino, y_ref_frac):
    import cv2

    from .geometrica import desenhar

    quadros = []
    for nome, esq, dir_ in amostras:
        img = cv2.imread(str(pasta_dataset / "images" / "val" / nome))
        h, w = img.shape[:2]
        linha = []
        for nome_det, fabrica in detectores.items():
            det = fabrica()
            vis = desenhar(img, det(img), det.p)
            for r in (esq, dir_):
                cv2.line(vis, (int(r[0] * h + r[1]), h), (int(r[0] * h * 0.45 + r[1]), int(h * 0.45)), (0, 255, 0), 2)
            cv2.line(vis, (0, int(y_ref_frac * h)), (w, int(y_ref_frac * h)), (200, 200, 200), 1)
            cv2.putText(vis, nome_det, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            linha.append(cv2.resize(vis, (w // 3, h // 3)))
        quadros.append(np.hstack(linha))
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destino), np.vstack(quadros), [cv2.IMWRITE_JPEG_QUALITY, 85])


DETECTORES_PADRAO = {
    "classico (artigo)": DetectorFaixa.classico,
    "proposto": DetectorFaixa,
}


def _proposto_sem_capo():
    from .geometrica import ParametrosFaixa

    return DetectorFaixa(ParametrosFaixa(roi_base=0.85))


# Para o BDD100K: as imagens mostram o capô do carro na parte de baixo, então a
# terceira variante corta os 15% inferiores da ROI (valor fixado a priori, não ajustado).
DETECTORES_BDD = DETECTORES_PADRAO | {"proposto (ROI sem capo)": _proposto_sem_capo}
