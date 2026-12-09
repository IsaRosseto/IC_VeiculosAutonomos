"""Avaliação dos modelos treinados: métricas globais, por classe e testes estatísticos.

Gera as Tabelas I a IV do artigo a partir dos pesos (``best.pt``), em vez de
copiar números à mão, e aplica Friedman + Wilcoxon (com correção de Holm)
para dizer se as diferenças entre arquiteturas são significativas.
"""

from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from ..dados.classes import CLASSES, CLASSES_FOCO, ROTULOS

# Paleta categórica (validada para daltonismo nos pares adjacentes)
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


# ---------------------------------------------------------------------------
# Validação de um modelo
# ---------------------------------------------------------------------------
def validar(pesos: str | Path, data: str | Path, imgsz=640, batch=16, device=None,
            split="val", projeto=None, nome=None) -> dict:
    """Roda ``model.val`` e devolve métricas globais e por classe em um dicionário."""
    from ultralytics import YOLO

    modelo = YOLO(str(pesos))
    m = modelo.val(data=str(data), imgsz=imgsz, batch=batch, device=device, split=split,
                   conf=0.001, iou=0.7, plots=True, verbose=False,
                   project=str(projeto) if projeto else None, name=nome, exist_ok=True)
    nomes = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
    por_classe = {}
    idx = list(m.box.ap_class_index)
    nt = getattr(m, "nt_per_class", None)
    for k, c in enumerate(idx):
        nome_c = nomes[int(c)]
        por_classe[nome_c] = {
            "ap50": float(m.box.ap50[k]),
            "ap50_95": float(m.box.ap[k]),
            "precision": float(m.box.p[k]),
            "recall": float(m.box.r[k]),
            "instancias": int(nt[int(c)]) if nt is not None else None,
        }
    n_params = sum(p.numel() for p in modelo.model.parameters())
    return {
        "pesos": str(pesos),
        "map50": float(m.box.map50),
        "map50_95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "parametros_m": round(n_params / 1e6, 2),
        "velocidade_ms": {k: float(v) for k, v in m.speed.items()},
        "por_classe": por_classe,
    }


# ---------------------------------------------------------------------------
# Tabelas
# ---------------------------------------------------------------------------
_RUN = re.compile(r"^(?P<modelo>[^_]+)_s(?P<semente>\d+)")


def carregar_resultados(pasta: Path) -> list[dict]:
    """Lê todos os ``avaliacao.json`` (um por run) de uma pasta de resultados."""
    out = []
    for arq in sorted(Path(pasta).rglob("avaliacao.json")):
        r = json.loads(arq.read_text())
        if "modelo" not in r:
            mt = _RUN.match(arq.parent.name)
            if mt:
                r["modelo"], r["semente"] = mt["modelo"], int(mt["semente"])
        out.append(r)
    return out


def _fmt(media, dp=None, casas=3):
    s = f"{media:.{casas}f}".replace(".", ",")
    if dp is not None and not np.isnan(dp):
        s += f" ± {dp:.{casas}f}".replace(".", ",")
    return s


def tabela_global(res: list[dict], ordem: list[str]) -> pd.DataFrame:
    linhas = {"mAP50": "map50", "mAP50-95": "map50_95", "Precision": "precision", "Recall": "recall"}
    df = pd.DataFrame(res)
    tab = {}
    for mod in ordem:
        sub = df[df.modelo == mod]
        col = {}
        for rot, k in linhas.items():
            v = sub[k].astype(float)
            col[rot] = (v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan)
        if "tempo_treino_s" in sub:
            t = sub["tempo_treino_s"].dropna().astype(float)
            if len(t):
                col["Tempo de treino (h)"] = (t.mean() / 3600, t.std(ddof=1) / 3600 if len(t) > 1 else np.nan)
        if "parametros_m" in sub:
            col["Parâmetros (M)"] = (sub["parametros_m"].astype(float).mean(), np.nan)
        tab[mod] = col
    return pd.DataFrame(tab)


def tabela_por_classe(res: list[dict], ordem: list[str], metrica: str, classes=CLASSES_FOCO) -> pd.DataFrame:
    """Média (entre sementes) de uma métrica por classe + linhas de média macro e global."""
    tab = {}
    for mod in ordem:
        runs = [r for r in res if r["modelo"] == mod]
        col = {}
        for c in classes:
            v = [r["por_classe"][c][metrica] for r in runs if c in r["por_classe"]]
            col[ROTULOS[c]] = (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else np.nan) if v else (np.nan, np.nan)
        macro = [np.mean([r["por_classe"][c][metrica] for c in classes if c in r["por_classe"]]) for r in runs]
        col["Média simples (macro)"] = (np.mean(macro), np.std(macro, ddof=1) if len(macro) > 1 else np.nan)
        glob = {"precision": "precision", "recall": "recall", "ap50": "map50", "ap50_95": "map50_95"}[metrica]
        g = [r[glob] for r in runs]
        col["Global (todas as classes)"] = (np.mean(g), np.std(g, ddof=1) if len(g) > 1 else np.nan)
        tab[mod] = col
    return pd.DataFrame(tab)


def para_markdown(df: pd.DataFrame, nomes: dict | None = None, destacar_max=True) -> str:
    nomes = nomes or {}
    cols = list(df.columns)
    cab = "| | " + " | ".join(nomes.get(c, c) for c in cols) + " |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|"
    linhas = [cab, sep]
    for idx, row in df.iterrows():
        medias = [v[0] if isinstance(v, tuple) else np.nan for v in row]
        melhor = None
        if destacar_max and not all(np.isnan(medias)):
            menor_melhor = "Tempo" in str(idx) or "Parâm" in str(idx)
            melhor = int(np.nanargmin(medias)) if menor_melhor else int(np.nanargmax(medias))
        cels = []
        for j, v in enumerate(row):
            if not isinstance(v, tuple) or np.isnan(v[0]):
                cels.append("—")
                continue
            casas = 1 if ("Tempo" in str(idx) or "Parâm" in str(idx)) else 3
            s = _fmt(v[0], v[1], casas)
            cels.append(f"**{s}**" if j == melhor else s)
        linhas.append(f"| {idx} | " + " | ".join(cels) + " |")
    return "\n".join(linhas)


# ---------------------------------------------------------------------------
# Estatística
# ---------------------------------------------------------------------------
def holm(pvalores: list[float]) -> list[float]:
    """Correção de Holm-Bonferroni (devolve p ajustados na ordem original)."""
    p = np.asarray(pvalores, dtype=float)
    ordem = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acumulado = 0.0
    for rank, i in enumerate(ordem):
        acumulado = max(acumulado, min(1.0, (m - rank) * p[i]))
        ajust[i] = acumulado
    return ajust.tolist()


def matriz_blocos(res: list[dict], ordem: list[str], metrica="ap50", classes=CLASSES) -> pd.DataFrame:
    """Matriz blocos x modelos: cada bloco é (classe, semente); valor = métrica da classe."""
    linhas = {}
    sementes = sorted({r.get("semente", 0) for r in res})
    for c in classes:
        for s in sementes:
            linha = {}
            for mod in ordem:
                r = next((r for r in res if r["modelo"] == mod and r.get("semente", 0) == s), None)
                if r and c in r["por_classe"]:
                    linha[mod] = r["por_classe"][c][metrica]
            if len(linha) == len(ordem):
                linhas[(c, s)] = linha
    return pd.DataFrame.from_dict(linhas, orient="index")[ordem] if linhas else pd.DataFrame(columns=ordem)


def comparacao_estatistica(res: list[dict], ordem: list[str], metrica="ap50", alfa=0.05) -> dict:
    """Friedman entre todos os modelos e Wilcoxon pareado (Holm) entre cada par."""
    from scipy import stats

    blocos = matriz_blocos(res, ordem, metrica)
    out = {"metrica": metrica, "n_blocos": int(len(blocos)), "alfa": alfa}
    if len(blocos) < 3 or len(ordem) < 2:
        out["aviso"] = "blocos insuficientes para os testes"
        return out
    postos = blocos.rank(axis=1, ascending=False).mean()
    out["posto_medio"] = {k: float(v) for k, v in postos.items()}
    if len(ordem) >= 3:
        f = stats.friedmanchisquare(*[blocos[m].values for m in ordem])
        out["friedman"] = {"estatistica": float(f.statistic), "p": float(f.pvalue)}
    pares, ps = [], []
    for a, b in combinations(ordem, 2):
        d = blocos[a] - blocos[b]
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(blocos[a], blocos[b], zero_method="zsplit").pvalue)
        pares.append({"a": a, "b": b, "diferenca_mediana": float(d.median()), "p": p})
        ps.append(p)
    for par, pa in zip(pares, holm(ps)):
        par["p_holm"] = pa
        par["significativo"] = pa < alfa
    out["wilcoxon"] = pares
    return out


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
def figura_metricas(df_global: pd.DataFrame, nomes: dict, destino: Path, titulo=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metricas = [m for m in ("mAP50", "mAP50-95", "Precision", "Recall") if m in df_global.index]
    modelos = list(df_global.columns)
    x = np.arange(len(metricas))
    larg = 0.8 / len(modelos)
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
    for i, mod in enumerate(modelos):
        med = [df_global.loc[m, mod][0] for m in metricas]
        dp = [df_global.loc[m, mod][1] for m in metricas]
        dp = None if all(np.isnan(dp)) else np.nan_to_num(dp)
        ax.bar(x + (i - (len(modelos) - 1) / 2) * larg, med, larg * 0.92, yerr=dp, capsize=2,
               color=CORES[i % len(CORES)], label=nomes.get(mod, mod), error_kw={"lw": 0.8})
    ax.set_xticks(x, metricas)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Valor")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=len(modelos), frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    if titulo:
        ax.set_title(titulo, fontsize=9, pad=22)
    fig.tight_layout()
    fig.savefig(destino)
    plt.close(fig)


def gerar_relatorio(pasta_resultados: Path, ordem: list[str], nomes: dict) -> str:
    """Monta o relatório Markdown com as quatro tabelas, a estatística e a figura."""
    pasta_resultados = Path(pasta_resultados)
    res = carregar_resultados(pasta_resultados)
    ordem = [m for m in ordem if any(r["modelo"] == m for r in res)]
    if not res or not ordem:
        raise FileNotFoundError(f"nenhum avaliacao.json em {pasta_resultados}")
    sementes = sorted({r.get("semente", 0) for r in res})

    tg = tabela_global(res, ordem)
    t_ap = tabela_por_classe(res, ordem, "ap50")
    t_p = tabela_por_classe(res, ordem, "precision")
    t_r = tabela_por_classe(res, ordem, "recall")
    est = comparacao_estatistica(res, ordem, "ap50")
    figura_metricas(tg, nomes, pasta_resultados / "fig_metricas_globais.png")

    for nome, df in (("tabela1_global", tg), ("tabela2_ap50", t_ap), ("tabela3_precision", t_p),
                     ("tabela4_recall", t_r)):
        df.map(lambda v: v[0] if isinstance(v, tuple) else v).to_csv(pasta_resultados / f"{nome}.csv")
    (pasta_resultados / "estatistica.json").write_text(json.dumps(est, indent=2, ensure_ascii=False))

    n = f"{len(sementes)} semente(s) por arquitetura ({', '.join(map(str, sementes))})"
    md = [f"# Resultados — {n}", "",
          "Valores no conjunto de validação. Com mais de uma semente: média ± desvio-padrão. "
          "Em negrito, o melhor valor de cada linha.", "",
          "## Tabela I — Métricas globais", "", para_markdown(tg, nomes), "",
          "![Métricas globais](fig_metricas_globais.png)", "",
          "## Tabela II — AP50 por classe", "", para_markdown(t_ap, nomes), "",
          "## Tabela III — Precision por classe", "", para_markdown(t_p, nomes), "",
          "## Tabela IV — Recall por classe", "", para_markdown(t_r, nomes), "",
          "## Testes estatísticos (AP50 por classe e semente)", ""]
    if "aviso" in est:
        md.append(f"_{est['aviso']}_")
    else:
        md.append(f"Blocos (classe × semente): {est['n_blocos']}. Posto médio (1 = melhor): "
                  + ", ".join(f"{nomes.get(k, k)} {v:.2f}" for k, v in sorted(est['posto_medio'].items(), key=lambda kv: kv[1])))
        if "friedman" in est:
            fr = est["friedman"]
            md.append(f"\nFriedman: χ² = {fr['estatistica']:.2f}, p = {fr['p']:.4f}.\n")
        md += ["| Par | Diferença mediana | p (Holm) | Significativo (α = 0,05) |", "|---|---:|---:|:---:|"]
        for w in est["wilcoxon"]:
            md.append(f"| {nomes.get(w['a'], w['a'])} × {nomes.get(w['b'], w['b'])} | "
                      f"{w['diferenca_mediana']:+.3f} | {w['p_holm']:.4f} | {'sim' if w['significativo'] else 'não'} |")
    texto = "\n".join(md) + "\n"
    (pasta_resultados / "RESULTADOS.md").write_text(texto, encoding="utf-8")
    return texto
