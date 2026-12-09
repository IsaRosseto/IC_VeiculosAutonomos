"""Cor do semáforo a partir do recorte da caixa."""

from __future__ import annotations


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
