"""Integração dos dois módulos: faixa (direção) + YOLO (parada em semáforo vermelho).

A decisão de parada não usa um único quadro: um semáforo vermelho só gera o
comando ``parar`` depois de aparecer em ``k`` dos últimos ``n`` quadros
(votação temporal), e a liberação exige o verde em ``k_lib`` quadros ou a
ausência de semáforo relevante por ``quadros_sem_semaforo``. Isso evita que um
falso positivo isolado pare o veículo e que um falso negativo isolado o libere.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .faixa import DetectorFaixa, ResultadoFaixa, desenhar

SEMAFOROS = {"semaforo_vermelho": "vermelho", "semaforo_amarelo": "amarelo",
             "semaforo_verde": "verde", "semaforo_apagado": "apagado"}


@dataclass
class Deteccao:
    classe: str
    confianca: float
    caixa: tuple  # x1, y1, x2, y2 em pixels


@dataclass
class ConfigDecisao:
    conf_semaforo: float = 0.45
    altura_min_frac: float = 0.012     # altura mínima da caixa (fração da altura do quadro)
    faixa_central: tuple = (0.15, 0.85)  # região horizontal considerada "à frente"
    y_max_frac: float = 0.65           # semáforo precisa estar acima desta linha
    janela: int = 5
    k_parar: int = 3
    k_liberar: int = 2
    quadros_sem_semaforo: int = 15
    kp: float = 0.8                    # ganho proporcional da direção
    kd: float = 0.2                    # ganho derivativo da direção
    peso_vp: float = 0.5               # mistura δ do ponto de fuga (guinada) e desvio de base (lateral)
    direcao_max: float = 1.0


@dataclass
class Saida:
    comando: str = "seguir"            # seguir | reduzir | parar
    direcao: float = 0.0               # [-1, 1], negativo = virar à esquerda
    desvio: float | None = None
    semaforo: str | None = None        # estado do semáforo relevante no quadro
    faixa: ResultadoFaixa | None = None
    deteccoes: list = field(default_factory=list)
    tempo_ms: dict = field(default_factory=dict)


class Decisor:
    """Máquina de estados da parada e controlador PD da direção."""

    def __init__(self, cfg: ConfigDecisao | None = None):
        self.cfg = cfg or ConfigDecisao()
        self.hist = deque(maxlen=self.cfg.janela)
        self.parado = False
        self.sem_semaforo = 0
        self._erro_ant = None

    def semaforo_relevante(self, deteccoes: list[Deteccao], w: int, h: int) -> str | None:
        c = self.cfg
        melhores = []
        for d in deteccoes:
            if d.classe not in SEMAFOROS or d.confianca < c.conf_semaforo:
                continue
            x1, y1, x2, y2 = d.caixa
            xc, alt = (x1 + x2) / 2, y2 - y1
            if alt < c.altura_min_frac * h or not (c.faixa_central[0] * w <= xc <= c.faixa_central[1] * w):
                continue
            if y2 > c.y_max_frac * h:
                continue
            melhores.append((alt * d.confianca, SEMAFOROS[d.classe]))
        return max(melhores)[1] if melhores else None

    def atualizar(self, estado: str | None) -> str:
        c = self.cfg
        self.hist.append(estado)
        self.sem_semaforo = 0 if estado else self.sem_semaforo + 1
        n_verm = sum(e == "vermelho" for e in self.hist)
        n_verde = sum(e == "verde" for e in self.hist)
        if not self.parado and n_verm >= c.k_parar:
            self.parado = True
        elif self.parado and (n_verde >= c.k_liberar or self.sem_semaforo >= c.quadros_sem_semaforo):
            self.parado = False
            self.hist.clear()
        if self.parado:
            return "parar"
        if estado == "amarelo" or n_verm > 0:
            return "reduzir"
        return "seguir"

    def direcao(self, faixa: ResultadoFaixa | None) -> tuple[float, float | None]:
        if faixa is None or faixa.desvio is None:
            self._erro_ant = None
            return 0.0, None
        vp = faixa.desvio if faixa.ponto_fuga is not None else None
        base = faixa.desvio_base
        if vp is not None and base is not None:
            erro = self.cfg.peso_vp * vp + (1 - self.cfg.peso_vp) * base
        else:
            erro = vp if vp is not None else base
        deriv = 0.0 if self._erro_ant is None else erro - self._erro_ant
        self._erro_ant = erro
        u = self.cfg.kp * erro + self.cfg.kd * deriv
        return float(np.clip(u, -self.cfg.direcao_max, self.cfg.direcao_max)), float(erro)


class SistemaPercepcao:
    def __init__(self, pesos: str | None = None, detector_faixa: DetectorFaixa | None = None,
                 cfg: ConfigDecisao | None = None, imgsz=640, device=None):
        self.faixa = detector_faixa or DetectorFaixa()
        self.decisor = Decisor(cfg)
        self.imgsz = imgsz
        self.device = device
        self.modelo = None
        if pesos:
            from ultralytics import YOLO
            self.modelo = YOLO(pesos)

    def detectar(self, bgr) -> list[Deteccao]:
        if self.modelo is None:
            return []
        r = self.modelo.predict(bgr, imgsz=self.imgsz, conf=0.25, device=self.device, verbose=False)[0]
        nomes = r.names
        out = []
        for b in r.boxes:
            out.append(Deteccao(nomes[int(b.cls)], float(b.conf), tuple(float(v) for v in b.xyxy[0].tolist())))
        return out

    def __call__(self, bgr) -> Saida:
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        fx = self.faixa(bgr)
        t1 = time.perf_counter()
        dets = self.detectar(bgr)
        t2 = time.perf_counter()
        estado = self.decisor.semaforo_relevante(dets, w, h)
        comando = self.decisor.atualizar(estado)
        direcao, erro = self.decisor.direcao(fx)
        return Saida(comando=comando, direcao=direcao, desvio=erro, semaforo=estado, faixa=fx, deteccoes=dets,
                     tempo_ms={"faixa": (t1 - t0) * 1000, "yolo": (t2 - t1) * 1000})


CORES_CLASSE = {"vermelho": (40, 40, 230), "amarelo": (30, 200, 240), "verde": (60, 200, 60),
                "apagado": (150, 150, 150)}


def desenhar_saida(bgr, s: Saida):
    import cv2

    out = desenhar(bgr, s.faixa) if s.faixa else bgr.copy()
    for d in s.deteccoes:
        cor = CORES_CLASSE.get(SEMAFOROS.get(d.classe, ""), (255, 200, 0))
        x1, y1, x2, y2 = map(int, d.caixa)
        cv2.rectangle(out, (x1, y1), (x2, y2), cor, 2)
        cv2.putText(out, f"{d.classe} {d.confianca:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, cor, 1, cv2.LINE_AA)
    cor = {"parar": (0, 0, 255), "reduzir": (0, 200, 255), "seguir": (0, 200, 0)}[s.comando]
    cv2.putText(out, f"{s.comando.upper()}  direcao {s.direcao:+.2f}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, cor, 2, cv2.LINE_AA)
    return out
