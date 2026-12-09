"""Módulo geométrico de detecção de faixa (Canny + Transformada de Hough).

Pipeline por quadro:

1. ROI trapezoidal na metade inferior da imagem;
2. (opcional) máscara de cor em HLS para marcações brancas e amarelas,
   que reduz bordas de sombras, carros e meio-fio;
3. suavização Gaussiana + Canny com limiares automáticos (mediana);
4. Hough probabilística;
5. filtragem por inclinação e lado, e ajuste robusto x = m·y + b por lado
   (ponderado pelo comprimento do segmento);
6. ponto de fuga = interseção das retas esquerda e direita;
7. desvio lateral da Eq. (1): δ = (x_vp − x_centro) / x_centro;
8. suavização temporal (média móvel exponencial) e retenção da última
   estimativa válida por alguns quadros quando a faixa some.

A versão ``classica`` (sem cor, sem filtragem temporal, limiares fixos)
reproduz o método descrito no artigo e serve de linha de base.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class ParametrosFaixa:
    roi_topo: float = 0.50          # fração da altura onde começa a ROI
    roi_topo_largura: float = 0.60  # largura do topo do trapézio (fração da largura)
    roi_base_margem: float = 0.0    # margem lateral da base do trapézio
    roi_base: float = 1.0           # fração da altura onde termina a ROI (< 1 corta o capô do veículo)
    usar_cor: bool = True
    canny_auto: bool = True
    canny_baixo: int = 50
    canny_alto: int = 150
    blur: int = 5
    hough_limiar: int = 15
    hough_comp_min: int = 10
    hough_gap_max: int = 60
    inclinacao_min: float = 0.35    # |dy/dx| mínimo (descarta linhas quase horizontais)
    alfa_ema: float = 0.35          # peso do quadro atual na média móvel (1 = sem suavização)
    quadros_retencao: int = 5       # por quantos quadros manter a última reta válida
    largura_faixa_px: float | None = None  # largura típica da faixa na base, para inferir o lado ausente
    largura_faixa_frac: float = 0.8   # chute inicial (fração da largura da imagem) enquanto não há medida


@dataclass
class ResultadoFaixa:
    esquerda: tuple | None = None        # (m, b) com x = m*y + b
    direita: tuple | None = None
    ponto_fuga: tuple | None = None      # (x, y)
    desvio: float | None = None          # δ da Eq. (1), em [-1, 1] aprox.
    desvio_base: float | None = None     # desvio do centro da faixa na base, normalizado
    confianca: float = 0.0               # 0, 0.5 (um lado) ou 1 (dois lados)
    segmentos: int = 0
    estimado: bool = False               # True se veio da retenção temporal
    extras: dict = field(default_factory=dict)


def _limiares_auto(img: np.ndarray, sigma=0.33) -> tuple[int, int]:
    v = float(np.median(img))
    return int(max(0, (1.0 - sigma) * v)), int(min(255, (1.0 + sigma) * v)) or 1


def mascara_roi(h: int, w: int, p: ParametrosFaixa) -> np.ndarray:
    topo = int(h * p.roi_topo)
    meia = p.roi_topo_largura * w / 2
    margem = p.roi_base_margem * w
    base = int(h * p.roi_base)
    poly = np.array([[(margem, base), (w / 2 - meia, topo), (w / 2 + meia, topo), (w - margem, base)]], np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, poly, 255)
    return m


def mascara_cor(bgr: np.ndarray, roi: np.ndarray | None = None) -> np.ndarray:
    """Pixels claros (branco) ou amarelos em HLS.

    O limiar do branco é adaptativo e relativo ao asfalto: mediana da luminância
    dentro da ROI mais uma margem robusta (desvio absoluto mediano). Assim a
    marcação é separada do pavimento de dia e em cenas escuras, e o céu, que
    fica fora da ROI, não influencia o limiar.
    """
    hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
    l = hls[:, :, 1]
    amostra = l[roi > 0] if roi is not None and roi.any() else l
    med = float(np.median(amostra))
    mad = float(np.median(np.abs(amostra.astype(np.float32) - med))) * 1.4826
    lim_branco = int(np.clip(med + max(30.0, 4.0 * mad), 70, 230))
    branco = cv2.inRange(hls, (0, lim_branco, 0), (180, 255, 255))
    amarelo = cv2.inRange(hls, (12, 50, 60), (38, 255, 255))
    m = cv2.bitwise_or(branco, amarelo)
    return cv2.dilate(m, np.ones((3, 3), np.uint8))


def _ajustar(segmentos: list, h: int) -> tuple | None:
    """Ajusta x = m*y + b com mínimos quadrados ponderados e uma rodada de rejeição de outliers."""
    if not segmentos:
        return None
    ys, xs, ws = [], [], []
    for x1, y1, x2, y2 in segmentos:
        comp = float(np.hypot(x2 - x1, y2 - y1))
        ys += [y1, y2]
        xs += [x1, x2]
        ws += [comp, comp]
    ys, xs, ws = map(np.asarray, (ys, xs, ws))
    if np.ptp(ys) < 1:
        return None
    m, b = np.polyfit(ys, xs, 1, w=np.sqrt(ws))
    res = np.abs(xs - (m * ys + b))
    lim = max(10.0, 2.5 * np.median(res))
    ok = res <= lim
    if ok.sum() >= 2 and np.ptp(ys[ok]) >= 1:
        m, b = np.polyfit(ys[ok], xs[ok], 1, w=np.sqrt(ws[ok]))
    return float(m), float(b)


def intersecao(esq: tuple, dir_: tuple) -> tuple | None:
    (m1, b1), (m2, b2) = esq, dir_
    if abs(m1 - m2) < 1e-6:
        return None
    y = (b2 - b1) / (m1 - m2)
    return float(m1 * y + b1), float(y)


class DetectorFaixa:
    def __init__(self, parametros: ParametrosFaixa | None = None):
        self.p = parametros or ParametrosFaixa()
        self._esq = None
        self._dir = None
        self._perdidos_esq = 0
        self._perdidos_dir = 0
        self._largura_base = self.p.largura_faixa_px

    @classmethod
    def classico(cls) -> "DetectorFaixa":
        """Configuração equivalente à do artigo: metade inferior, Canny fixo, sem cor e sem memória."""
        return cls(ParametrosFaixa(roi_topo=0.5, roi_topo_largura=1.0, usar_cor=False, canny_auto=False,
                                   inclinacao_min=0.3, alfa_ema=1.0, quadros_retencao=0,
                                   largura_faixa_frac=0.0))

    def reiniciar(self):
        self.__init__(self.p)

    # ------------------------------------------------------------------
    def bordas(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        roi = mascara_roi(h, w, self.p)
        cinza = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.p.usar_cor:
            cinza = cv2.bitwise_and(cinza, cinza, mask=mascara_cor(bgr, roi))
        k = self.p.blur | 1
        suave = cv2.GaussianBlur(cinza, (k, k), 0)
        if self.p.canny_auto:
            roi_pix = suave[int(h * self.p.roi_topo):]
            nz = roi_pix[roi_pix > 0] if self.p.usar_cor else roi_pix
            baixo, alto = _limiares_auto(nz if nz.size else roi_pix)
            baixo, alto = max(baixo, 20), max(alto, 60)
        else:
            baixo, alto = self.p.canny_baixo, self.p.canny_alto
        e = cv2.Canny(suave, baixo, alto)
        return cv2.bitwise_and(e, roi)

    def _suavizar(self, anterior, atual):
        if atual is None or anterior is None or self.p.alfa_ema >= 1.0:
            return atual
        a = self.p.alfa_ema
        return (a * atual[0] + (1 - a) * anterior[0], a * atual[1] + (1 - a) * anterior[1])

    def __call__(self, bgr: np.ndarray) -> ResultadoFaixa:
        h, w = bgr.shape[:2]
        e = self.bordas(bgr)
        linhas = cv2.HoughLinesP(e, 1, np.pi / 180, self.p.hough_limiar,
                                 minLineLength=self.p.hough_comp_min, maxLineGap=self.p.hough_gap_max)
        esq_seg, dir_seg = [], []
        cx = w / 2
        for l in (linhas.reshape(-1, 4) if linhas is not None else []):
            x1, y1, x2, y2 = map(float, l)
            if x2 == x1:
                continue
            incl = (y2 - y1) / (x2 - x1)
            if abs(incl) < self.p.inclinacao_min:
                continue
            xm = (x1 + x2) / 2
            # em coordenadas de imagem (y para baixo) a borda esquerda tem inclinação negativa
            if incl < 0 and xm < cx * 1.1:
                esq_seg.append((x1, y1, x2, y2))
            elif incl > 0 and xm > cx * 0.9:
                dir_seg.append((x1, y1, x2, y2))

        esq = _ajustar(esq_seg, h)
        dir_ = _ajustar(dir_seg, h)
        esq = self._validar(esq, "esq", w, h)
        dir_ = self._validar(dir_, "dir", w, h)

        estimado = False
        if esq is None and self._esq is not None and self._perdidos_esq < self.p.quadros_retencao:
            esq, estimado = self._esq, True
            self._perdidos_esq += 1
        elif esq is not None:
            esq = self._suavizar(self._esq, esq)
            self._perdidos_esq = 0
        if dir_ is None and self._dir is not None and self._perdidos_dir < self.p.quadros_retencao:
            dir_, estimado = self._dir, True
            self._perdidos_dir += 1
        elif dir_ is not None:
            dir_ = self._suavizar(self._dir, dir_)
            self._perdidos_dir = 0
        if self.p.quadros_retencao > 0 or self.p.alfa_ema < 1.0:
            self._esq, self._dir = esq, dir_

        r = ResultadoFaixa(esquerda=esq, direita=dir_, segmentos=len(esq_seg) + len(dir_seg), estimado=estimado)
        xb_esq = esq[0] * h + esq[1] if esq else None
        xb_dir = dir_[0] * h + dir_[1] if dir_ else None
        if esq and dir_:
            r.ponto_fuga = intersecao(esq, dir_)
            r.confianca = 1.0
            largura = xb_dir - xb_esq
            if largura > 0.15 * w:
                self._largura_base = largura if self._largura_base is None else 0.9 * self._largura_base + 0.1 * largura
            r.desvio_base = ((xb_esq + xb_dir) / 2 - cx) / cx
        elif esq or dir_:
            r.confianca = 0.5
            largura = self._largura_base or self.p.largura_faixa_frac * w
            if largura:
                centro = xb_esq + largura / 2 if esq else xb_dir - largura / 2
                r.desvio_base = (centro - cx) / cx
        if r.ponto_fuga is not None:
            xvp, yvp = r.ponto_fuga
            if -w <= xvp <= 2 * w and yvp < h:
                r.desvio = (xvp - cx) / cx
            else:
                r.ponto_fuga = None
        if r.desvio is None and r.desvio_base is not None:
            r.desvio = r.desvio_base
        return r

    def _validar(self, reta, lado, w, h):
        """Descarta retas absurdas: base fora de [-w/2, 1.5w] ou do lado errado."""
        if reta is None:
            return None
        m, b = reta
        xb = m * h + b
        if not (-0.5 * w <= xb <= 1.5 * w):
            return None
        if lado == "esq" and xb > 0.65 * w:
            return None
        if lado == "dir" and xb < 0.35 * w:
            return None
        return reta


def desenhar(bgr: np.ndarray, r: ResultadoFaixa, p: ParametrosFaixa | None = None) -> np.ndarray:
    out = bgr.copy()
    h, w = out.shape[:2]
    p = p or ParametrosFaixa()
    y_topo = int(h * p.roi_topo)
    for reta, cor in ((r.esquerda, (255, 120, 0)), (r.direita, (0, 120, 255))):
        if reta:
            m, b = reta
            cv2.line(out, (int(m * h + b), h), (int(m * y_topo + b), y_topo), cor, 4, cv2.LINE_AA)
    if r.ponto_fuga:
        cv2.circle(out, tuple(int(v) for v in r.ponto_fuga), 6, (0, 255, 255), -1)
    cv2.line(out, (w // 2, h), (w // 2, h - 40), (200, 200, 200), 2)
    txt = "sem faixa" if r.desvio is None else f"desvio {r.desvio:+.3f}" + (" (est.)" if r.estimado else "")
    cv2.putText(out, txt, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out
