"""Avaliação quantitativa da regra de decisão do semáforo, por simulação.

A regra de parada (``sistema.Decisor``) recebe, a cada quadro, o estado do
semáforo relevante que o detector informou. Para medir o efeito da votação
temporal independentemente das imagens, a sequência de estados detectados é
simulada a partir de uma sequência verdadeira (verde → vermelho → verde) e de
taxas de erro do detector:

* ``p_det``: probabilidade de o semáforo relevante ser detectado com a cor certa
  em um quadro (o restante é perdido, sem detecção);
* ``p_fp``: probabilidade, por quadro, de um falso "vermelho" enquanto o
  semáforo está verde.

Métricas, por configuração da janela (``k`` de ``n`` quadros):

* atraso para parar: quadros entre o início do vermelho e o comando ``parar``;
* paradas indevidas: inícios de ``parar`` durante o verde, por 1.000 quadros;
* paradas perdidas: ciclos de vermelho em que o comando ``parar`` nunca veio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .sistema import ConfigDecisao, Decisor


def _ciclo(rng, d: Decisor, n_verde: int, n_verm: int, p_det: float, p_fp: float):
    atraso, indevidas, perdida, quadros_verde = None, 0, True, 0
    anterior = "seguir"
    for fase, n in (("verde", n_verde), ("vermelho", n_verm)):
        for i in range(n):
            if fase == "vermelho":
                obs = "vermelho" if rng.random() < p_det else None
            else:
                quadros_verde += 1
                r = rng.random()
                obs = "vermelho" if r < p_fp else ("verde" if r < p_fp + p_det else None)
            cmd = d.atualizar(obs)
            inicio_parada = cmd == "parar" and anterior != "parar"
            if fase == "verde" and inicio_parada:
                indevidas += 1
            if fase == "vermelho" and cmd == "parar" and atraso is None:
                atraso, perdida = i, False
            anterior = cmd
    return atraso, indevidas, perdida, quadros_verde


def simular(configs: dict, p_dets=(0.5, 0.7, 0.9), p_fp=0.05, ciclos=2000, n_verde=150, n_verm=90,
            fps=30, semente=0) -> pd.DataFrame:
    linhas = []
    for nome, (k, n) in configs.items():
        for p_det in p_dets:
            rng = np.random.default_rng(semente)
            atrasos, indevidas, perdidas, qv = [], 0, 0, 0
            for _ in range(ciclos):
                d = Decisor(ConfigDecisao(janela=n, k_parar=k, k_liberar=min(2, k)))
                a, ind, perd, q = _ciclo(rng, d, n_verde, n_verm, p_det, p_fp)
                indevidas += ind
                perdidas += perd
                qv += q
                if a is not None:
                    atrasos.append(a)
            linhas.append({
                "regra": nome, "k": k, "n": n, "p_det": p_det, "p_fp": p_fp,
                "atraso_medio_quadros": float(np.mean(atrasos)) if atrasos else np.nan,
                "atraso_medio_ms": float(np.mean(atrasos)) * 1000 / fps if atrasos else np.nan,
                "paradas_indevidas_por_1000_quadros": 1000 * indevidas / qv,
                "paradas_perdidas_%": 100 * perdidas / ciclos,
            })
    return pd.DataFrame(linhas)


CONFIGS_PADRAO = {
    "quadro único (1 de 1)": (1, 1),
    "2 de 5": (2, 5),
    "3 de 5 (adotada)": (3, 5),
    "4 de 5": (4, 5),
}
