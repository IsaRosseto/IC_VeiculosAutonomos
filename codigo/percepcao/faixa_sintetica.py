"""Gerador de cenas sintéticas de pista com verdade de campo conhecida.

Usado para avaliar o módulo geométrico de faixa enquanto não há anotações
de faixa da pista da RoboRacer. A cena é gerada por projeção de câmera
pinhole (altura, arfagem e guinada configuráveis), então o ponto de fuga e
o deslocamento lateral reais são conhecidos exatamente.

Observação importante para a interpretação da Eq. (1): numa pista reta, o
ponto de fuga das faixas depende só da *guinada* (ângulo entre o eixo do
veículo e a pista), não do deslocamento lateral. Por isso a avaliação mede
os dois sinais: δ_vp (Eq. 1) e o desvio do centro da faixa na base da imagem.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Camera:
    largura: int = 640
    altura: int = 360
    foco: float = 420.0        # px
    altura_m: float = 1.3      # altura da câmera em relação ao solo
    arfagem_graus: float = 4.0  # inclinação para baixo


@dataclass
class Cena:
    largura_faixa: float = 3.5      # m
    deslocamento: float = 0.0       # m, positivo = veículo à direita do centro
    guinada_graus: float = 0.0      # positivo = veículo apontando para a direita
    curvatura: float = 0.0          # 1/m (0 = reta)
    tracejada_esq: bool = False
    tracejada_dir: bool = True
    cor_esq: str = "amarelo"
    cor_dir: str = "branco"
    sombras: int = 0
    carros: int = 0
    brilho: float = 1.0
    ruido: float = 6.0
    desgaste: float = 0.0           # 0..1, fração da marcação apagada
    oculta: bool = False            # quadro sem marcação visível (oclusão total)


def _projetar(cam: Camera, cena: Cena, X: np.ndarray, Z: np.ndarray):
    """Projeta pontos do solo (X lateral, Z à frente, referencial da pista) na imagem."""
    psi = math.radians(cena.guinada_graus)
    th = math.radians(cam.arfagem_graus)
    dx = X - cena.deslocamento
    xc = math.cos(psi) * dx - math.sin(psi) * Z
    zc = math.sin(psi) * dx + math.cos(psi) * Z
    yc = cam.altura_m * np.ones_like(zc)
    y2 = yc * math.cos(th) - zc * math.sin(th)
    z2 = yc * math.sin(th) + zc * math.cos(th)
    z2 = np.maximum(z2, 1e-3)
    u = cam.foco * xc / z2 + cam.largura / 2
    v = cam.foco * y2 / z2 + cam.altura / 2
    return u, v


def verdade(cam: Camera, cena: Cena) -> dict:
    """Ponto de fuga, δ da Eq. (1) e desvio de base reais da cena."""
    psi = math.radians(cena.guinada_graus)
    th = math.radians(cam.arfagem_graus)
    # direção da pista (0, 0, 1) no referencial da câmera
    xc, zc = -math.sin(psi), math.cos(psi)
    y2 = -zc * math.sin(th)
    z2 = zc * math.cos(th)
    u_vp = cam.foco * xc / z2 + cam.largura / 2
    v_vp = cam.foco * y2 / z2 + cam.altura / 2
    cx = cam.largura / 2
    # bordas da faixa na última linha da imagem: interseção das retas projetadas com v = altura
    bases = []
    for X in (-cena.largura_faixa / 2, cena.largura_faixa / 2):
        Z = np.array([3.0, 15.0])
        u, v = _projetar(cam, cena, X + 0 * Z, Z)
        m = (u[1] - u[0]) / (v[1] - v[0])
        bases.append(u[0] + m * (cam.altura - v[0]))
    return {
        "ponto_fuga": (float(u_vp), float(v_vp)),
        "desvio": float((u_vp - cx) / cx),
        "base_esq": float(bases[0]),
        "base_dir": float(bases[1]),
        "desvio_base": float(((bases[0] + bases[1]) / 2 - cx) / cx),
    }


_CORES = {"branco": (235, 235, 235), "amarelo": (40, 190, 230)}


def renderizar(cam: Camera, cena: Cena, rng: np.random.Generator) -> np.ndarray:
    h, w = cam.altura, cam.largura
    img = np.zeros((h, w, 3), np.float32)
    # céu e asfalto
    horizonte = int(np.clip(verdade(cam, cena)["ponto_fuga"][1], 0, h - 1))
    img[:horizonte] = (200, 170, 140)
    base = rng.uniform(70, 110)
    img[horizonte:] = (base, base, base)
    textura = rng.normal(0, 9, (h, w, 1)).astype(np.float32)
    img[horizonte:] += textura[horizonte:]
    # acostamento/grama fora da pista
    for lado in (-1, 1):
        Z = np.linspace(2, 120, 60)
        X0 = lado * (cena.largura_faixa * 1.5) + cena.curvatura * Z**2
        X1 = lado * 40.0 + cena.curvatura * Z**2
        u0, v0 = _projetar(cam, cena, X0, Z)
        u1, v1 = _projetar(cam, cena, X1, Z)
        poly = np.concatenate([np.stack([u0, v0], 1), np.stack([u1, v1], 1)[::-1]]).astype(np.int32)
        cv2.fillPoly(img, [poly], (60, 110, 70))

    # marcações
    if not cena.oculta:
        for X, tracejada, cor in ((-cena.largura_faixa / 2, cena.tracejada_esq, cena.cor_esq),
                                  (cena.largura_faixa / 2, cena.tracejada_dir, cena.cor_dir)):
            larg = 0.15
            passo, traco = (12.0, 3.0) if tracejada else (1.0, 1.0)
            z0 = rng.uniform(0, passo) if tracejada else 1.0
            for z in np.arange(1.0 + z0 % passo, 120, passo):
                if tracejada:
                    zs = np.linspace(z, z + traco, 4)
                else:
                    zs = np.array([z, z + 1.0])
                if cena.desgaste and rng.random() < cena.desgaste:
                    continue
                xs = X + cena.curvatura * zs**2
                ue, ve = _projetar(cam, cena, xs - larg / 2, zs)
                ud, vd = _projetar(cam, cena, xs + larg / 2, zs)
                poly = np.concatenate([np.stack([ue, ve], 1), np.stack([ud, vd], 1)[::-1]]).astype(np.int32)
                tom = np.array(_CORES[cor], np.float32) * rng.uniform(0.85, 1.0)
                cv2.fillPoly(img, [poly], tom.tolist(), lineType=cv2.LINE_AA)

    # carros (retângulos escuros com bordas fortes)
    for _ in range(cena.carros):
        z = rng.uniform(8, 40)
        x = rng.choice([-1, 1]) * cena.largura_faixa * rng.uniform(0.9, 1.3)
        u, v = _projetar(cam, cena, np.array([x - 0.9, x + 0.9]), np.array([z, z]))
        alt = (u[1] - u[0]) * 0.8
        c = rng.uniform(20, 200, 3).tolist()
        cv2.rectangle(img, (int(u[0]), int(v[0] - alt)), (int(u[1]), int(v[0])), c, -1)
        cv2.rectangle(img, (int(u[0]), int(v[0] - alt * 0.35)), (int(u[1]), int(v[0])), (20, 20, 20), -1)

    # sombras (polígonos escuros com bordas duras, típicas de árvores e postes)
    for _ in range(cena.sombras):
        cxs, cys = rng.uniform(0, w), rng.uniform(horizonte + 10, h)
        pts = np.stack([cxs + rng.normal(0, w * 0.12, 7), cys + rng.normal(0, h * 0.08, 7)], 1)
        hull = cv2.convexHull(pts.astype(np.int32))
        sombra = np.zeros((h, w), np.uint8)
        cv2.fillPoly(sombra, [hull], 1)
        img[sombra.astype(bool)] *= rng.uniform(0.35, 0.6)

    img *= cena.brilho
    img += rng.normal(0, cena.ruido, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


CENARIOS = {
    "normal": dict(),
    "tracejada_dupla": dict(tracejada_esq=True, tracejada_dir=True, cor_esq="branco"),
    "sombras": dict(sombras=4),
    "carros": dict(carros=3),
    "baixa_luz": dict(brilho=0.45, ruido=10.0),
    "desgaste": dict(desgaste=0.4),
    "curva_leve": dict(curvatura=0.0015),
    "adverso": dict(sombras=3, carros=2, brilho=0.6, ruido=12.0, desgaste=0.3),
}


def amostrar_cena(rng: np.random.Generator, cenario: str) -> Cena:
    cena = Cena(deslocamento=float(rng.uniform(-0.8, 0.8)), guinada_graus=float(rng.uniform(-6, 6)),
                largura_faixa=float(rng.uniform(3.2, 3.8)))
    for k, v in CENARIOS[cenario].items():
        setattr(cena, k, v)
    if cenario == "curva_leve":
        cena.curvatura = float(rng.choice([-1, 1]) * rng.uniform(0.0008, 0.002))
    return cena


def sequencia(rng: np.random.Generator, n: int = 120, p_oclusao: float = 0.12, cenario="normal"):
    """Sequência temporal com guinada/deslocamento suaves e quadros com oclusão total."""
    t = np.arange(n)
    fase = rng.uniform(0, 2 * np.pi, 2)
    for i in t:
        cena = Cena(deslocamento=0.6 * math.sin(2 * math.pi * i / 90 + fase[0]),
                    guinada_graus=4.0 * math.sin(2 * math.pi * i / 70 + fase[1]))
        for k, v in CENARIOS[cenario].items():
            setattr(cena, k, v)
        cena.oculta = bool(rng.random() < p_oclusao)
        yield cena
