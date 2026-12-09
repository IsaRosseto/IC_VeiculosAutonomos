"""Treino das quatro arquiteturas com protocolo idêntico.

Diferenças em relação ao código da fase preliminar:

* sem ``input()``: roda em nohup/tmux/Colab sem travar (problema 8);
* retoma automaticamente de ``last.pt`` e nunca mistura runs antigos (problema 9);
* sem patch global de ``torch.load`` (problema 10) e sem ``wandb.init`` manual (problema 11);
* várias sementes por arquitetura, para medir a variância entre execuções;
* ``cache`` e ``workers`` configuráveis (problema 5);
* otimizador fixado em SGD para todos (o padrão ``auto`` escolheria otimizadores
  diferentes por arquitetura, e o YOLO26 usaria MuSGD).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

MODELOS = {
    "v8m": "yolov8m.pt",
    "v10m": "yolov10m.pt",
    "v11m": "yolo11m.pt",
    "26m": "yolo26m.pt",
    # versões nano, úteis para testes rápidos e para a RoboRacer
    "v8n": "yolov8n.pt",
    "v10n": "yolov10n.pt",
    "v11n": "yolo11n.pt",
    "26n": "yolo26n.pt",
}

NOMES = {
    "v8m": "YOLOv8m", "v10m": "YOLOv10m", "v11m": "YOLOv11m", "26m": "YOLO26m",
    "v8n": "YOLOv8n", "v10n": "YOLOv10n", "v11n": "YOLOv11n", "26n": "YOLO26n",
}


@dataclass
class Protocolo:
    """Hiperparâmetros comuns a todas as arquiteturas (Seção 2 do artigo)."""

    epochs: int = 100
    batch: int = 16
    imgsz: int = 640
    optimizer: str = "SGD"
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    cos_lr: bool = False
    patience: int = 0          # sem early stopping: todos treinam as mesmas épocas
    mosaic: float = 1.0
    close_mosaic: int = 10
    fliplr: float = 0.5
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    amp: bool = True
    deterministic: bool = True
    extras: dict = field(default_factory=dict)

    def kwargs(self) -> dict:
        d = asdict(self)
        extras = d.pop("extras")
        d.update(extras)
        return d


def nome_run(modelo: str, semente: int, sufixo: str = "") -> str:
    return f"{modelo}_s{semente}{('_' + sufixo) if sufixo else ''}"


def _ambiente() -> dict:
    info = {"python": platform.python_version(), "so": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["vram_gb"] = round(p.total_memory / 1024**3, 1)
    except ImportError:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return info


def treinar(modelo: str, data: str | Path, semente: int = 0, projeto: str | Path = "runs/ic",
            protocolo: Protocolo | None = None, device=None, workers: int | None = None,
            cache: str | bool = False, fraction: float = 1.0, sufixo: str = "",
            pesos_dir: str | Path | None = None, recomecar: bool = False) -> dict:
    """Treina um modelo e devolve um resumo com as métricas finais e o tempo."""
    from ultralytics import YOLO

    protocolo = protocolo or Protocolo()
    projeto = Path(projeto).resolve()
    nome = nome_run(modelo, semente, sufixo)
    pasta = projeto / nome
    last = pasta / "weights" / "last.pt"
    concluido = pasta / "concluido.json"

    if concluido.exists() and not recomecar:
        return json.loads(concluido.read_text()) | {"status": "ja_concluido"}
    if recomecar and pasta.exists():
        shutil.rmtree(pasta)

    pesos = MODELOS.get(modelo, modelo)
    if pesos_dir and (Path(pesos_dir) / pesos).exists():
        pesos = str(Path(pesos_dir) / pesos)

    workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    inicio = time.time()
    if last.exists():
        yolo = YOLO(str(last))
        yolo.train(resume=True)
        status = "retomado"
    else:
        if pasta.exists():  # run incompleto sem last.pt: começa do zero
            shutil.rmtree(pasta)
        yolo = YOLO(pesos)
        yolo.train(data=str(data), project=str(projeto), name=nome, exist_ok=False, seed=semente,
                   device=device, workers=workers, cache=cache, fraction=fraction, plots=True,
                   verbose=True, **protocolo.kwargs())
        status = "treinado"
    duracao = time.time() - inicio

    resumo = {
        "modelo": modelo,
        "arquitetura": NOMES.get(modelo, modelo),
        "semente": semente,
        "status": status,
        "pasta": str(pasta),
        "melhor": str(pasta / "weights" / "best.pt"),
        "duracao_s": round(duracao, 1),
        "protocolo": protocolo.kwargs(),
        "data": str(data),
        "fraction": fraction,
        "ambiente": _ambiente(),
    }
    resumo.update(_metricas_finais(pasta / "results.csv"))
    concluido.write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    return resumo


def _metricas_finais(results_csv: Path) -> dict:
    """Lê o results.csv e devolve as métricas da melhor época (fitness do Ultralytics)."""
    if not results_csv.exists():
        return {}
    import pandas as pd

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]
    col = {k: next((c for c in df.columns if c.endswith(k)), None)
           for k in ("precision(B)", "recall(B)", "mAP50(B)", "mAP50-95(B)")}
    if None in col.values():
        return {}
    fitness = 0.1 * df[col["mAP50(B)"]] + 0.9 * df[col["mAP50-95(B)"]]
    i = int(fitness.idxmax())
    out = {
        "melhor_epoca": int(df.loc[i, "epoch"]),
        "epocas": int(len(df)),
        "precision": float(df.loc[i, col["precision(B)"]]),
        "recall": float(df.loc[i, col["recall(B)"]]),
        "map50": float(df.loc[i, col["mAP50(B)"]]),
        "map50_95": float(df.loc[i, col["mAP50-95(B)"]]),
    }
    if "time" in df.columns:
        out["tempo_treino_s"] = float(df["time"].max())
    return out
