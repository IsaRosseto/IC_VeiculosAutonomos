"""Comparação das arquiteturas no mesmo número de épocas.

Com o critério de parada por tempo de treino, as redes completam números de
épocas diferentes. O ``results.csv`` de cada treino guarda o mAP na validação
completa ao fim de cada época, o que permite comparar todas na mesma época
(a última que todas completaram).

Ressalva: a taxa de aprendizado decai linearmente até o total de épocas de cada
treino, e o mosaico é desligado nas duas últimas. Na época de corte, a rede que
terminou ali já está com a taxa no mínimo e sem mosaico, enquanto as que
seguiram ainda estão no meio do treino. A comparação favorece, portanto, a rede
que parou mais cedo.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def ler_curva(pasta_treino: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(pasta_treino) / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    return df.rename(columns={"metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map50_95",
                              "metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
                              "lr/pg0": "lr"})


def comparar_na_epoca(pastas: dict, epoca: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Devolve (tabela na época de corte, curvas empilhadas, época usada)."""
    curvas = {nome: ler_curva(p) for nome, p in pastas.items()}
    epoca = epoca or min(int(c.epoch.max()) for c in curvas.values())
    linhas, todas = [], []
    for nome, c in curvas.items():
        e = c[c.epoch == epoca].iloc[0]
        f = c.iloc[-1]
        linhas.append({"modelo": nome, "epocas_totais": int(f.epoch), "epoca_comparada": epoca,
                       "map50_na_epoca": e.map50, "map50_95_na_epoca": e.map50_95,
                       "lr_na_epoca": e.lr, "map50_final": f.map50, "map50_95_final": f.map50_95})
        todas.append(c.assign(modelo=nome)[["modelo", "epoch", "map50", "map50_95", "lr"]])
    return pd.DataFrame(linhas), pd.concat(todas, ignore_index=True), epoca


def figura_curvas(curvas: pd.DataFrame, epoca: int, destino: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Serif"
    cores = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=300)
    for cor, (nome, c) in zip(cores, curvas.groupby("modelo", sort=False)):
        ax.plot(c.epoch, c.map50, color=cor, lw=1.4, marker="o", ms=2.2, label=nome)
    ax.axvline(epoca, color="#888888", lw=0.8, ls="--")
    ax.text(epoca + 0.3, 0.29, f"época {epoca}", fontsize=7.5, color="#555555")
    ax.set_xlabel("Época", fontsize=9)
    ax.set_ylabel("mAP50 na validação", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_ylim(0.27, 0.43)
    ax.grid(color="#e5e5e5", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(destino, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
