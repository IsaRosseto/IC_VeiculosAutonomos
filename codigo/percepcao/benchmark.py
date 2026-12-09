"""Custo computacional das arquiteturas: parâmetros, GFLOPs e latência de inferência.

Não depende do dataset: mede o modelo em si, com imagens aleatórias, e
serve para discutir a viabilidade de cada arquitetura no hardware embarcado
da RoboRacer.
"""

from __future__ import annotations

import time

import numpy as np


def medir(pesos: str, imgsz: int = 640, device: str = "cpu", repeticoes: int = 30, aquecimento: int = 5,
          threads: int | None = None) -> dict:
    import torch
    from ultralytics import YOLO

    if threads:
        torch.set_num_threads(threads)
    modelo = YOLO(pesos)
    n_params = sum(p.numel() for p in modelo.model.parameters())
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(modelo.model, imgsz))
    except Exception:  # noqa: BLE001
        gflops = float("nan")

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    for _ in range(aquecimento):
        modelo.predict(img, imgsz=imgsz, device=device, verbose=False)
    total, inf = [], []
    for _ in range(repeticoes):
        t0 = time.perf_counter()
        r = modelo.predict(img, imgsz=imgsz, device=device, verbose=False)[0]
        total.append((time.perf_counter() - t0) * 1000)
        inf.append(r.speed["inference"])
    total, inf = np.array(total), np.array(inf)
    return {
        "pesos": pesos,
        "imgsz": imgsz,
        "device": device,
        "threads": torch.get_num_threads(),
        "parametros_m": round(n_params / 1e6, 2),
        "gflops": round(gflops, 1),
        "inferencia_ms_mediana": round(float(np.median(inf)), 1),
        "total_ms_mediana": round(float(np.median(total)), 1),
        "total_ms_p90": round(float(np.percentile(total, 90)), 1),
        "fps": round(1000.0 / float(np.median(total)), 2),
        "sem_nms": bool(getattr(modelo.model, "end2end", False)),
    }
