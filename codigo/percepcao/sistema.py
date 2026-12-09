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
    tipo: str | None = None   # tipo da placa (segundo estágio), quando classe == "placa_transito"
    conf_tipo: float = 0.0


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
    # placas (segundo estágio)
    conf_placa: float = 0.40           # confiança mínima do detector para a caixa da placa
    altura_min_placa_frac: float = 0.02
    regiao_placa: tuple = (0.30, 1.0)  # placas relevantes ficam à frente ou à direita (mão de direção brasileira)
    k_pare: int = 2                    # quadros com "pare" na janela para iniciar a parada
    quadros_parada: int = 30           # duração da parada obrigatória (~1 s a 30 FPS)
    quadros_ignorar_pare: int = 90     # depois de parar, ignora "pare" até a placa sumir por ~3 s


@dataclass
class Saida:
    comando: str = "seguir"            # seguir | reduzir | parar
    direcao: float = 0.0               # [-1, 1], negativo = virar à esquerda
    desvio: float | None = None
    semaforo: str | None = None        # estado do semáforo relevante no quadro
    placa: str | None = None           # tipo da placa relevante no quadro
    limite_velocidade: int | None = None  # último limite de velocidade lido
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
        self.hist_pare = deque(maxlen=self.cfg.janela)
        self.parada_restante = 0
        self.ignorar_pare = 0
        self.limite_velocidade = None

    def placa_relevante(self, deteccoes: list[Deteccao], w: int, h: int) -> str | None:
        """Tipo da maior placa reconhecida à frente/à direita, ou None."""
        c = self.cfg
        melhores = []
        for d in deteccoes:
            if d.classe != "placa_transito" or not d.tipo or d.tipo == "desconhecida":
                continue
            if d.confianca < c.conf_placa:
                continue
            x1, y1, x2, y2 = d.caixa
            if y2 - y1 < c.altura_min_placa_frac * h or not (c.regiao_placa[0] * w <= (x1 + x2) / 2 <= c.regiao_placa[1] * w):
                continue
            melhores.append(((y2 - y1) * d.conf_tipo, d.tipo))
        return max(melhores)[1] if melhores else None

    def atualizar_placa(self, tipo: str | None) -> bool:
        """Atualiza a parada obrigatória da placa "pare" e o limite de velocidade; True = parar agora."""
        from .placas import LIMITES

        c = self.cfg
        if tipo in LIMITES:
            self.limite_velocidade = LIMITES[tipo]
        if self.parada_restante > 0:
            self.parada_restante -= 1
            if self.parada_restante == 0:
                self.ignorar_pare = c.quadros_ignorar_pare
                self.hist_pare.clear()
            return True
        if self.ignorar_pare > 0:
            # depois de cumprir a parada, a mesma placa continua à vista por alguns quadros:
            # só volta a valer quando nenhuma placa "pare" aparecer por quadros_ignorar_pare quadros
            self.ignorar_pare = c.quadros_ignorar_pare if tipo == "pare" else self.ignorar_pare - 1
            return False
        self.hist_pare.append(tipo == "pare")
        if sum(self.hist_pare) >= c.k_pare:
            self.parada_restante = c.quadros_parada - 1
            return True
        return False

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
            estado = SEMAFOROS[d.classe]
            peso = 0.3 if estado == "apagado" else 1.0  # um semáforo aceso tem prioridade
            melhores.append((alt * d.confianca * peso, estado))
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


# Classes do COCO -> esquema do projeto (para usar pesos pré-treinados sem fine-tuning)
COCO_PARA_PT = {"person": "pedestre", "bicycle": "bicicleta", "car": "carro", "motorcycle": "moto",
                "bus": "onibus", "train": "trem", "truck": "caminhao", "stop sign": "placa_transito"}


def cor_semaforo_hsv(recorte) -> str:
    """Classifica a cor de um semáforo pelo recorte da caixa (HSV).

    Conta pixels saturados e claros em cada faixa de matiz (vermelho, amarelo,
    verde). Se quase nenhum pixel aceso aparece, o semáforo é ``apagado``. É
    usado com modelos que têm só uma classe genérica de semáforo (como os
    pesos do COCO); os modelos treinados no BDD100K já preveem a cor.
    """
    import cv2

    if recorte is None or recorte.size == 0:
        return "semaforo_apagado"
    hsv = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    aceso = (s >= 90) & (v >= 140)
    contagem = {
        "semaforo_vermelho": int((aceso & ((h <= 10) | (h >= 160))).sum()),
        "semaforo_amarelo": int((aceso & (h > 10) & (h <= 35)).sum()),
        "semaforo_verde": int((aceso & (h >= 40) & (h <= 100)).sum()),
    }
    melhor = max(contagem, key=contagem.get)
    if contagem[melhor] < max(4, 0.01 * h.size):
        return "semaforo_apagado"
    return melhor


class SistemaPercepcao:
    def __init__(self, pesos: str | None = None, detector_faixa: DetectorFaixa | None = None,
                 cfg: ConfigDecisao | None = None, imgsz=640, device=None, pesos_placas: str | None = None,
                 limiar_placas: float = 0.6):
        self.faixa = detector_faixa or DetectorFaixa()
        self.decisor = Decisor(cfg)
        self.imgsz = imgsz
        self.device = device
        self.modelo = None
        if pesos:
            from ultralytics import YOLO
            self.modelo = YOLO(pesos)
        self.placas = None
        if pesos_placas:
            from .placas import ClassificadorPlacas
            self.placas = ClassificadorPlacas(pesos_placas, limiar=limiar_placas, device=device)

    def detectar(self, bgr) -> list[Deteccao]:
        if self.modelo is None:
            return []
        r = self.modelo.predict(bgr, imgsz=self.imgsz, conf=0.25, device=self.device, verbose=False)[0]
        nomes = r.names
        out = []
        for b in r.boxes:
            nome = nomes[int(b.cls)]
            caixa = tuple(float(v) for v in b.xyxy[0].tolist())
            if nome == "traffic light":
                x1, y1, x2, y2 = (int(round(v)) for v in caixa)
                nome = cor_semaforo_hsv(bgr[max(0, y1):y2, max(0, x1):x2])
            else:
                nome = COCO_PARA_PT.get(nome, nome)
            out.append(Deteccao(nome, float(b.conf), caixa))
        if self.placas is not None:
            placas = [d for d in out if d.classe == "placa_transito"]
            for d, (tipo, conf) in zip(placas, self.placas(bgr, [d.caixa for d in placas])):
                d.tipo, d.conf_tipo = tipo, conf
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
        placa = self.decisor.placa_relevante(dets, w, h)
        if self.decisor.atualizar_placa(placa):
            comando = "parar"
        direcao, erro = self.decisor.direcao(fx)
        return Saida(comando=comando, direcao=direcao, desvio=erro, semaforo=estado, placa=placa,
                     limite_velocidade=self.decisor.limite_velocidade, faixa=fx, deteccoes=dets,
                     tempo_ms={"faixa": (t1 - t0) * 1000, "yolo": (t2 - t1) * 1000})


CORES_CLASSE = {"vermelho": (40, 40, 230), "amarelo": (30, 200, 240), "verde": (60, 200, 60),
                "apagado": (150, 150, 150)}
COR_PLACA = (255, 120, 200)
COR_OUTROS = (230, 170, 40)


def _rotulo(img, texto, x, y, cor, escala=0.5):
    import cv2

    (tw, th), base = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)
    y = max(th + base + 2, y)
    cv2.rectangle(img, (x, y - th - base - 2), (x + tw + 4, y), cor, -1)
    cv2.putText(img, texto, (x + 2, y - base), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 1, cv2.LINE_AA)


def desenhar_saida(bgr, s: Saida, titulo: str | None = None):
    """Desenha faixa, caixas e uma faixa superior com o comando, a direção e o semáforo."""
    import cv2

    out = desenhar(bgr, s.faixa) if s.faixa else bgr.copy()
    for d in sorted(s.deteccoes, key=lambda d: d.classe in SEMAFOROS):
        if d.classe in SEMAFOROS:
            cor = CORES_CLASSE[SEMAFOROS[d.classe]]
        elif d.classe == "placa_transito":
            cor = COR_PLACA
        else:
            cor = COR_OUTROS
        x1, y1, x2, y2 = map(int, d.caixa)
        esp = 2 if d.classe in SEMAFOROS or d.classe == "placa_transito" else 1
        cv2.rectangle(out, (x1, y1), (x2, y2), cor, esp)
        texto = f"{d.classe} {d.confianca:.2f}"
        if d.classe == "placa_transito" and d.tipo and d.tipo != "desconhecida":
            texto = f"placa: {d.tipo} {d.conf_tipo:.2f}"
        _rotulo(out, texto, x1, y1 - 1, cor, 0.45)
    h, w = out.shape[:2]
    faixa = out[:44].copy()
    out[:44] = (faixa * 0.08).astype(out.dtype)
    cor = {"parar": (60, 60, 255), "reduzir": (0, 210, 255), "seguir": (80, 220, 80)}[s.comando]
    txt = f"{s.comando.upper()}   direcao {s.direcao:+.2f}   semaforo: {s.semaforo or '-'}"
    if s.placa:
        txt += f"   placa: {s.placa}"
    if s.limite_velocidade:
        txt += f"   limite {s.limite_velocidade} km/h"
    cv2.putText(out, txt, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor, 2, cv2.LINE_AA)
    if titulo:
        (tw, _), _ = cv2.getTextSize(titulo, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(out, titulo, (w - tw - 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return out
