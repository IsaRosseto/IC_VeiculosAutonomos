#!/usr/bin/env python3
"""Roda o experimento completo na GPU até um horário-limite.

Etapas (cada uma é pulada se já estiver feita, então o script pode ser
interrompido e chamado de novo):

1. confere se a GPU está visível para o PyTorch;
2. baixa o BDD100K do Kaggle e converte para o formato do projeto;
3. treina YOLOv10n, YOLOv8n, YOLOv11n e YOLO26n no conjunto de treino completo
   (70 mil imagens, lista balanceada), dividindo o tempo disponível igualmente
   entre as quatro — mesmo orçamento de computação para todas;
4. valida os quatro modelos nas 10.000 imagens de validação e gera as
   tabelas e os testes estatísticos;
5. copia os resultados e os pesos para ``resultados/deteccao/treino_completo/``.

Uso (de dentro de ``codigo/``):

    python rodar_rtx.py --ate 12:00            # horário-limite de hoje ou amanhã
    python rodar_rtx.py --ate 12:00 --simular  # só mostra o plano
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
MODELOS = ["v10n", "v8n", "v11n", "26n"]
DADOS = AQUI / "data" / "bdd100k_pt"
PROJETO = AQUI / "runs" / "completo"
SAIDA_AVAL = AQUI / "resultados_completo"
DESTINO = AQUI.parent / "resultados" / "deteccao" / "treino_completo"


def ic(*args, simular=False):
    cmd = [sys.executable, str(AQUI / "ic.py"), *map(str, args)]
    print("\n>>", " ".join(cmd), flush=True)
    if not simular:
        subprocess.run(cmd, check=True, cwd=AQUI)


def horas_ate(limite: str) -> float:
    agora = dt.datetime.now()
    h, m = map(int, limite.split(":"))
    alvo = agora.replace(hour=h, minute=m, second=0, microsecond=0)
    if alvo <= agora:
        alvo += dt.timedelta(days=1)
    return (alvo - agora).total_seconds() / 3600


def checar_gpu(device):
    import torch

    if device == "cpu":
        return
    if not torch.cuda.is_available():
        sys.exit("A GPU não está visível para o PyTorch. Instale a versão com CUDA:\n"
                 "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} ({p.total_memory / 1024**3:.1f} GB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ate", default="12:00", help="horário-limite (HH:MM) para tudo terminar")
    ap.add_argument("--margem-final", type=float, default=1.0,
                    help="horas reservadas no fim para avaliação e cópia dos resultados")
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--bdd", default=str(AQUI / "bdd100k"), help="pasta do BDD100K extraído (ou destino do download)")
    ap.add_argument("--simular", action="store_true")
    a = ap.parse_args()

    s = a.simular
    checar_gpu("cpu" if s else a.device)

    # 2. dados
    if not (DADOS / "data_balanceado.yaml").exists():
        ja_baixado = Path(a.bdd).exists() and any(Path(a.bdd).rglob("bdd100k_labels_images_train.json"))
        if not ja_baixado:
            ic("baixar", "--destino", a.bdd, simular=s)
        ic("converter", "--origem", a.bdd, "--destino", DADOS, simular=s)
    else:
        print("Dataset já convertido:", DADOS)

    # 3. treino com o mesmo orçamento de tempo para os quatro modelos
    pendentes = [m for m in MODELOS if not (PROJETO / f"{m}_s0" / "concluido.json").exists()]
    disponivel = horas_ate(a.ate) - a.margem_final
    if pendentes:
        por_modelo = disponivel / len(pendentes)
        # se o script foi retomado, o orçamento é o mesmo dos modelos já concluídos (quando houver)
        feitos = [json.loads((PROJETO / f"{m}_s0" / "concluido.json").read_text()) for m in MODELOS if m not in pendentes]
        if feitos:
            por_modelo = min(por_modelo, feitos[0]["protocolo"].get("time", por_modelo))
        print(f"\nTempo até {a.ate}: {disponivel + a.margem_final:.1f} h | treino: {por_modelo:.2f} h por modelo "
              f"para {len(pendentes)} modelo(s): {', '.join(pendentes)}")
        if por_modelo < 0.5:
            sys.exit("Menos de 30 min por modelo: aumente o prazo ou reduza a margem.")
        for m in pendentes:
            ic("treinar", "--data", DADOS / "data_balanceado.yaml", "--modelos", m, "--sementes", 0,
               "--horas", f"{por_modelo:.3f}", "--batch", a.batch, "--imgsz", 640, "--device", a.device,
               "--workers", a.workers, "--projeto", PROJETO, simular=s)
    else:
        print("Os quatro modelos já foram treinados.")

    # 4. avaliação na validação completa
    ic("avaliar", "--data", DADOS / "data.yaml", "--runs", PROJETO, "--saida", SAIDA_AVAL,
       "--batch", a.batch, "--device", a.device, simular=s)
    ic("relatorio", "--saida", SAIDA_AVAL, simular=s)
    if s:
        return

    # 5. resultados + pesos para a pasta versionada
    DESTINO.mkdir(parents=True, exist_ok=True)
    for f in SAIDA_AVAL.glob("*"):
        if f.is_file():
            shutil.copy2(f, DESTINO / f.name)
    for m in MODELOS:
        run = PROJETO / f"{m}_s0"
        d = DESTINO / f"{m}_s0"
        (d / "pesos").mkdir(parents=True, exist_ok=True)
        for nome in ("args.yaml", "results.csv", "results.png", "concluido.json"):
            if (run / nome).exists():
                shutil.copy2(run / nome, d / nome)
        if (run / "weights" / "best.pt").exists():
            shutil.copy2(run / "weights" / "best.pt", d / "pesos" / "best.pt")
        if (SAIDA_AVAL / f"{m}_s0" / "avaliacao.json").exists():
            shutil.copy2(SAIDA_AVAL / f"{m}_s0" / "avaliacao.json", d / "avaliacao.json")
    print(f"\nPronto. Resultados em {DESTINO}\nPara enviar ao GitHub (de dentro da pasta do repositório):\n"
          "  git add -f resultados/deteccao/treino_completo\n"
          "  git commit -m \"Treino completo das quatro arquiteturas\"\n"
          "  git push")


if __name__ == "__main__":
    main()
