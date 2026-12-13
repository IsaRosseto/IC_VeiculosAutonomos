#!/usr/bin/env python3
"""Linha de comando do pipeline final da IC.

Exemplos (rodar de dentro de ``codigo/``):

    python ic.py converter --origem ./bdd100k --destino ./data/bdd100k_pt
    python ic.py sanidade  --data ./data/bdd100k_pt/data.yaml
    python ic.py treinar   --data ./data/bdd100k_pt/data_balanceado.yaml --modelos v8m v10m v11m 26m --sementes 0 1 2
    python ic.py avaliar   --data ./data/bdd100k_pt/data.yaml --runs runs/ic --saida resultados_finais
    python ic.py relatorio --saida resultados_finais
    python ic.py faixa-sintetico --saida ../resultados/faixas/geometrica_sintetico
    python ic.py faixa-bdd --dataset ./data/bdd100k_pt --saida ../resultados/faixas/geometrica_bdd
    python ic.py benchmark --modelos v8m v10m v11m 26m --saida ../resultados/deteccao/custo_computacional
    python ic.py rodar --pesos runs/ic/v11m_s0/weights/best.pt --fonte video.mp4 --saida saida.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from percepcao.deteccao.treino import MODELOS, NOMES  # noqa: E402

ORDEM = ["v8m", "v10m", "v11m", "26m", "v8n", "v10n", "v11n", "26n"]


def cmd_converter(a):
    from percepcao.dados.bdd100k import converter_bdd100k

    r = converter_bdd100k(a.origem, a.destino, modo_imagens=a.modo_imagens, balancear=not a.sem_balanceamento,
                          alvo_balanceamento=a.alvo, max_repeticoes=a.max_rep)
    for split, est in r["splits"].items():
        print(f"\n[{split}] {est['imagens']} imagens com rótulo ({est['imagens_na_pasta']} na pasta, "
              f"{est['imagens_sem_arquivo']} rótulos sem imagem) — imagens via {est['modo_imagens']}")
        for c, n in est["instancias"].items():
            print(f"   {c:<20} {n:>8}")
    if "balanceamento" in r:
        b = r["balanceamento"]
        print(f"\nBalanceamento: fatores {b['fatores']}, {b['imagens_repetidas']} imagens repetidas, "
              f"{b['total_entradas']} entradas na lista de treino")
    treino = r["splits"]["train"]
    if treino["imagens_na_pasta"] < 60000:
        print(f"\n⚠ Só {treino['imagens_na_pasta']} imagens de treino na pasta (o BDD100K tem 70.000). "
              "Confira a extração antes de treinar.")
    print(f"\nPronto: {Path(a.destino) / 'data.yaml'}")


def _protocolo(a):
    from percepcao.deteccao.treino import Protocolo

    p = Protocolo(epochs=a.epochs, batch=a.batch, imgsz=a.imgsz)
    if getattr(a, "horas", None):
        # orçamento de tempo: o Ultralytics reestima o número de épocas após a 1ª época para caber nesse tempo
        p.extras["time"] = a.horas
    if getattr(a, "warmup_epochs", None) is not None:
        p.warmup_epochs = a.warmup_epochs
    if getattr(a, "close_mosaic", None) is not None:
        p.close_mosaic = a.close_mosaic
    elif getattr(a, "horas", None):
        p.close_mosaic = 2  # com orçamento de tempo o nº de épocas só é conhecido depois da 1ª época
    elif a.epochs < 40:
        p.close_mosaic = max(1, a.epochs // 4)  # treinos curtos: desliga o mosaico só no último quarto
    return p


def cmd_baixar(a):
    from percepcao.dados.bdd100k import baixar_kaggle

    print(f"Dataset em {baixar_kaggle(a.destino, a.usuario, a.chave, manter_zip=a.manter_zip)}")


def cmd_subconjunto(a):
    from percepcao.dados.bdd100k import gerar_subconjunto

    r = gerar_subconjunto(a.dataset, a.n_treino, a.n_val, a.semente, balancear=not a.sem_balanceamento)
    print(json.dumps(r, indent=2, ensure_ascii=False))


def cmd_treinar(a):
    from percepcao.deteccao.treino import treinar

    resumos = []
    for semente in a.sementes:
        for m in a.modelos:
            print(f"\n=== {NOMES.get(m, m)} | semente {semente} ===")
            r = treinar(m, a.data, semente, a.projeto, _protocolo(a), device=a.device, workers=a.workers,
                        cache=a.cache, fraction=a.fraction, pesos_dir=a.pesos_dir, recomecar=a.recomecar)
            resumos.append(r)
            print(json.dumps({k: r.get(k) for k in ("status", "map50", "map50_95", "precision", "recall",
                                                    "duracao_s")}, ensure_ascii=False))
    Path(a.projeto).mkdir(parents=True, exist_ok=True)
    (Path(a.projeto) / "resumo_treinos.json").write_text(json.dumps(resumos, indent=2, ensure_ascii=False))


def cmd_sanidade(a):
    """Treino curto com 5% dos dados: se o recall não sair de perto de zero, há erro de dados/configuração."""
    from percepcao.deteccao.treino import Protocolo, treinar

    p = Protocolo(epochs=a.epochs, batch=a.batch, imgsz=a.imgsz)
    r = treinar(a.modelo, a.data, 0, a.projeto, p, device=a.device, workers=a.workers, fraction=a.fraction,
                sufixo="sanidade", pesos_dir=a.pesos_dir, recomecar=True)
    ok = r.get("recall", 0) > 0.05 and r.get("map50", 0) > 0.05
    print(f"\nSanidade: mAP50={r.get('map50', 0):.3f} recall={r.get('recall', 0):.3f} -> "
          f"{'OK' if ok else 'FALHOU (verifique labels, data.yaml e imagens)'}")
    sys.exit(0 if ok else 1)


def cmd_avaliar(a):
    from percepcao.deteccao.avaliacao import validar

    runs = Path(a.runs)
    saida = Path(a.saida)
    for concl in sorted(runs.glob("*/concluido.json")):
        info = json.loads(concl.read_text())
        if "sanidade" in concl.parent.name:
            continue
        destino = saida / concl.parent.name / "avaliacao.json"
        if destino.exists() and not a.refazer:
            print(f"(já avaliado) {concl.parent.name}")
            continue
        print(f"Avaliando {concl.parent.name} ...")
        r = validar(info["melhor"], a.data, imgsz=a.imgsz, batch=a.batch, device=a.device,
                    projeto=(saida / concl.parent.name).resolve(), nome="val")
        r.update({k: info.get(k) for k in ("modelo", "semente", "arquitetura")})
        r["tempo_treino_s"] = info.get("tempo_treino_s") or info.get("duracao_s")
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(r, indent=2, ensure_ascii=False))


def cmd_relatorio(a):
    from percepcao.deteccao.avaliacao import gerar_relatorio

    print(gerar_relatorio(Path(a.saida), ORDEM, NOMES))


def cmd_comparar_epocas(a):
    import pandas as pd

    from percepcao.deteccao.curvas import comparar_na_epoca, figura_curvas

    base = Path(a.treinos)
    pastas = {NOMES[m]: base / f"{m}_s0" for m in ORDEM if (base / f"{m}_s0" / "results.csv").exists()}
    tabela, curvas, epoca = comparar_na_epoca(pastas, a.epoca)
    tabela.to_csv(base / "comparacao_mesma_epoca.csv", index=False)
    curvas.to_csv(base / "curvas_por_epoca.csv", index=False)
    figura_curvas(curvas, epoca, base / "fig_curvas_epoca.png")
    pd.set_option("display.width", 200)
    print(tabela.round(4).to_string(index=False))


def cmd_faixa_sintetico(a):
    import pandas as pd

    from percepcao.faixas.avaliacao import DETECTORES_PADRAO, avaliar_sequencia, avaliar_sintetico

    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    quadro = avaliar_sintetico(DETECTORES_PADRAO, n=a.n, semente=a.semente)
    quadro.to_csv(saida / "faixa_por_cenario.csv", index=False)
    print(quadro.round(3).to_string(index=False))
    seq = avaliar_sequencia(DETECTORES_PADRAO, n_seq=a.sequencias, semente=a.semente)
    seq.to_csv(saida / "faixa_sequencias.csv", index=False)
    print(seq.round(3).to_string(index=False))


def cmd_faixa_bdd(a):
    from percepcao.faixas.avaliacao import DETECTORES_BDD, avaliar_bdd

    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    df = avaliar_bdd(Path(a.dataset), DETECTORES_BDD, limite=a.limite, exemplos=saida / "exemplos.jpg")
    df.to_csv(saida / "faixa_bdd.csv", index=False)
    print(df.round(3).to_string(index=False))


def cmd_benchmark(a):
    import pandas as pd

    from percepcao.deteccao.benchmark import medir

    linhas = []
    for m in a.modelos:
        pesos = MODELOS.get(m, m)
        if a.pesos_dir and (Path(a.pesos_dir) / pesos).exists():
            pesos = str(Path(a.pesos_dir) / pesos)
        for imgsz in a.imgsz:
            r = medir(pesos, imgsz, a.device, a.repeticoes, threads=a.threads)
            r["modelo"] = NOMES.get(m, m)
            linhas.append(r)
            print(r)
    df = pd.DataFrame(linhas)
    if a.saida:
        Path(a.saida).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(a.saida) / f"benchmark_{a.device}.csv", index=False)
    print(df.to_string(index=False))


def cmd_rodar(a):
    import csv

    import cv2

    from percepcao.sistema import SistemaPercepcao, desenhar_saida

    sis = SistemaPercepcao(a.pesos, imgsz=a.imgsz, device=a.device, pesos_placas=a.pesos_placas,
                           limiar_placas=a.limiar_placas, pesos_cor=a.pesos_cor)
    titulo = a.titulo or (Path(a.pesos).name if a.pesos else "so faixa")
    fonte = Path(a.fonte)
    saida = Path(a.saida)
    pasta_imagens = saida.suffix.lower() not in (".mp4", ".avi")
    if fonte.is_dir():
        arquivos = sorted(p for p in fonte.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        quadros = ((p.stem, cv2.imread(str(p))) for p in arquivos)
        fps = 5
    else:
        cap = cv2.VideoCapture(str(fonte))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        def _ler():
            i = 0
            while True:
                ok, q = cap.read()
                if not ok:
                    return
                yield f"quadro_{i:05d}", q
                i += 1
        quadros = _ler()
    if pasta_imagens:
        saida.mkdir(parents=True, exist_ok=True)
        log_path = saida / "log.csv"
    else:
        log_path = saida.with_suffix(".csv")
    escritor = None
    with open(log_path, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["quadro", "comando", "direcao", "desvio", "semaforo", "placa", "limite_velocidade",
                      "deteccoes", "faixa_ms", "yolo_ms"])
        for nome, q in quadros:
            if q is None:
                continue
            if a.independentes:
                # imagens sem relação entre si: zera a memória e repete o quadro como se o
                # veículo estivesse parado olhando a cena pela janela de votação inteira
                sis.decisor = type(sis.decisor)(sis.decisor.cfg)
                sis.faixa.reiniciar()
                for _ in range(sis.decisor.cfg.janela - 1):
                    sis(q)
            s = sis(q)
            log.writerow([nome, s.comando, f"{s.direcao:.4f}", "" if s.desvio is None else f"{s.desvio:.4f}",
                          s.semaforo or "", s.placa or "", s.limite_velocidade or "", len(s.deteccoes),
                          f"{s.tempo_ms['faixa']:.1f}",
                          f"{s.tempo_ms['yolo']:.1f}"])
            vis = desenhar_saida(q, s, titulo)
            if pasta_imagens:
                cv2.imwrite(str(saida / f"{nome}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
                continue
            if escritor is None:
                h, w = vis.shape[:2]
                escritor = cv2.VideoWriter(str(saida), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            escritor.write(vis)
    if escritor:
        escritor.release()
    print(f"Saída: {saida}  |  log: {log_path}")


def cmd_placas_preparar(a):
    from percepcao.placas.classificador import preparar_gtsrb

    print(preparar_gtsrb(a.origem, a.destino, a.frac_val, a.semente))


def cmd_placas_treinar(a):
    from ultralytics import YOLO

    pesos = a.modelo
    if a.pesos_dir and (Path(a.pesos_dir) / pesos).exists():
        pesos = str(Path(a.pesos_dir) / pesos)
    # fliplr=0: espelhar trocaria "vire à esquerda" por "vire à direita", "curva à esquerda" por "à direita" etc.
    YOLO(pesos).train(data=str(Path(a.data).resolve()), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                      device=a.device, workers=a.workers, project=str(Path(a.projeto).resolve()), name=a.nome,
                      exist_ok=True, fliplr=0.0, seed=0, deterministic=True, patience=0)


def cmd_placas_avaliar(a):
    from percepcao.placas.classificador import ROTULOS_PLACAS, avaliar_teste

    r = avaliar_teste(a.pesos, Path(a.data) / "test", imgsz=a.imgsz, limiar=a.limiar, device=a.device)
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "avaliacao_gtsrb.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(f"Acurácia (teste oficial, {r['imagens']} imagens): {r['acuracia']:.4f} | macro {r['acuracia_macro']:.4f}")
    print(f"Limiar {r['limiar']}: {r['fracao_aceita']:.3f} aceitas, acurácia nas aceitas {r['acuracia_aceitos']:.4f}")
    piores = sorted(r["por_classe"].items(), key=lambda kv: kv[1]["acuracia"])[:5]
    for nome, v in piores:
        print(f"   {ROTULOS_PLACAS.get(nome, nome):<45} {v['acuracia']:.3f} (n={v['n']})")


def _treinar_classificador(data, modelo, pesos_dir, epochs, imgsz, batch, device, workers, projeto, nome, fliplr):
    from ultralytics import YOLO

    pesos = modelo
    if pesos_dir and (Path(pesos_dir) / pesos).exists():
        pesos = str(Path(pesos_dir) / pesos)
    YOLO(pesos).train(data=str(Path(data).resolve()), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                      workers=workers, project=str(Path(projeto).resolve()), name=nome, exist_ok=True,
                      fliplr=fliplr, seed=0, deterministic=True, patience=0)


def cmd_semaforos_preparar(a):
    from percepcao.semaforos.classificador import preparar_recortes

    print(preparar_recortes(a.dataset, a.destino, a.max_por_classe, a.max_val_por_classe, a.lado_min))


def cmd_semaforos_treinar(a):
    _treinar_classificador(a.data, a.modelo, a.pesos_dir, a.epochs, a.imgsz, a.batch, a.device, a.workers,
                           a.projeto, a.nome, fliplr=0.5)


def cmd_semaforos_avaliar(a):
    from percepcao.semaforos.classificador import acuracia_recortes, avaliar_cor_ponta_a_ponta

    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    rec = acuracia_recortes(a.pesos_cor, Path(a.recortes) / "val")
    (saida / "acuracia_recortes.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    print(json.dumps({k: rec[k]["por_cor"] for k in ("classificador", "hsv")}, indent=2))
    tab = avaliar_cor_ponta_a_ponta(a.pesos_detector, Path(a.dataset), a.pesos_cor, limite=a.limite, device=a.device)
    (saida / "ap50_por_cor.json").write_text(json.dumps(tab, indent=2, ensure_ascii=False))
    print(json.dumps(tab, indent=2))


def cmd_faixas_seg_preparar(a):
    from percepcao.faixas.segmentacao import preparar_dataset

    print(preparar_dataset(a.dataset, a.json_treino, a.destino, a.n_treino, a.n_val))


def cmd_faixas_seg_treinar(a):
    from ultralytics import YOLO

    pesos = a.modelo
    if a.pesos_dir and (Path(a.pesos_dir) / pesos).exists():
        pesos = str(Path(a.pesos_dir) / pesos)
    YOLO(pesos).train(data=str((Path(a.data) / "data.yaml").resolve()), epochs=a.epochs, imgsz=a.imgsz,
                      batch=a.batch, device=a.device, workers=a.workers, optimizer="SGD", lr0=0.01,
                      momentum=0.937, close_mosaic=max(1, a.epochs // 4), seed=0, deterministic=True, patience=0,
                      project=str(Path(a.projeto).resolve()), name=a.nome, exist_ok=True)


def cmd_faixas_seg_avaliar(a):
    from percepcao.faixas.avaliacao import DETECTORES_BDD, avaliar_bdd
    from percepcao.faixas.segmentacao import DetectorFaixaSeg

    from ultralytics import YOLO

    modelo = YOLO(a.pesos)
    detectores = dict(DETECTORES_BDD)
    detectores["segmentacao (YOLO11n-seg)"] = lambda: DetectorFaixaSeg(a.pesos, modelo=modelo, device=a.device)
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    df = avaliar_bdd(Path(a.dataset), detectores, limite=a.limite, exemplos=saida / "exemplos.jpg")
    df.to_csv(saida / "faixa_bdd_comparacao.csv", index=False)
    print(df.round(3).to_string(index=False))


def cmd_decisao_simular(a):
    import pandas as pd

    from percepcao.avaliacao_decisao import CONFIGS_PADRAO, simular

    df = simular(CONFIGS_PADRAO, p_fp=a.p_fp, ciclos=a.ciclos, fps=a.fps)
    saida = Path(a.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(saida, index=False)
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("baixar", help="baixa o BDD100K do Kaggle (precisa do token da API)")
    s.add_argument("--destino", default="bdd100k")
    s.add_argument("--usuario", default=None)
    s.add_argument("--chave", default=None)
    s.add_argument("--manter-zip", action="store_true")
    s.set_defaults(f=cmd_baixar)

    s = sub.add_parser("subconjunto", help="sorteia N imagens de treino para experimentos com pouca computação")
    s.add_argument("--dataset", default="data/bdd100k_pt")
    s.add_argument("--n-treino", type=int, required=True)
    s.add_argument("--n-val", type=int, default=None)
    s.add_argument("--semente", type=int, default=0)
    s.add_argument("--sem-balanceamento", action="store_true")
    s.set_defaults(f=cmd_subconjunto)

    s = sub.add_parser("converter", help="BDD100K JSON -> YOLO com classes em português")
    s.add_argument("--origem", required=True)
    s.add_argument("--destino", default="data/bdd100k_pt")
    s.add_argument("--modo-imagens", default="auto", choices=["auto", "symlink", "hardlink", "copia"])
    s.add_argument("--sem-balanceamento", action="store_true")
    s.add_argument("--alvo", type=float, default=0.5, help="fração do nº de vermelhos que as raras devem atingir")
    s.add_argument("--max-rep", type=int, default=4)
    s.set_defaults(f=cmd_converter)

    def comum_treino(s, epochs=100):
        s.add_argument("--data", required=True)
        s.add_argument("--projeto", default="runs/ic")
        s.add_argument("--epochs", type=int, default=epochs)
        s.add_argument("--batch", type=int, default=16)
        s.add_argument("--imgsz", type=int, default=640)
        s.add_argument("--device", default=None)
        s.add_argument("--workers", type=int, default=None)
        s.add_argument("--pesos-dir", default=None, help="pasta com os .pt pré-treinados (opcional)")
        s.add_argument("--horas", type=float, default=None,
                       help="orçamento de tempo por modelo, em horas (substitui --epochs; mesmo orçamento para todos)")
        s.add_argument("--warmup-epochs", type=float, default=None,
                       help="épocas de aquecimento da taxa de aprendizado (padrão 3; use menos ao continuar um treino)")
        s.add_argument("--close-mosaic", type=int, default=None,
                       help="épocas finais sem mosaico (padrão 10; em treinos < 40 épocas, epochs//4)")

    s = sub.add_parser("treinar", help="treina as arquiteturas com protocolo idêntico")
    comum_treino(s)
    s.add_argument("--modelos", nargs="+", default=["v8m", "v10m", "v11m", "26m"], choices=list(MODELOS))
    s.add_argument("--sementes", nargs="+", type=int, default=[0])
    s.add_argument("--cache", default=False, help="False, ram ou disk")
    s.add_argument("--fraction", type=float, default=1.0)
    s.add_argument("--recomecar", action="store_true", help="apaga runs anteriores com o mesmo nome")
    s.set_defaults(f=cmd_treinar)

    s = sub.add_parser("sanidade", help="treino curto para detectar erro de dados antes do treino longo")
    comum_treino(s, epochs=3)
    s.add_argument("--modelo", default="v11n", choices=list(MODELOS))
    s.add_argument("--fraction", type=float, default=0.05)
    s.set_defaults(f=cmd_sanidade)

    s = sub.add_parser("avaliar", help="valida todos os best.pt e salva métricas por classe")
    s.add_argument("--data", required=True)
    s.add_argument("--runs", default="runs/ic")
    s.add_argument("--saida", default="resultados_finais")
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--device", default=None)
    s.add_argument("--refazer", action="store_true")
    s.set_defaults(f=cmd_avaliar)

    s = sub.add_parser("relatorio", help="gera Tabelas I-IV, figura e testes estatísticos")
    s.add_argument("--saida", default="resultados_finais")
    s.set_defaults(f=cmd_relatorio)

    s = sub.add_parser("comparar-epocas", help="compara as arquiteturas no mesmo número de épocas")
    s.add_argument("--treinos", default="../resultados/deteccao/treino_completo")
    s.add_argument("--epoca", type=int, default=None, help="padrão: a última que todas completaram")
    s.set_defaults(f=cmd_comparar_epocas)

    s = sub.add_parser("faixa-sintetico", help="avaliação do módulo de faixa em cenas sintéticas")
    s.add_argument("--saida", default="../resultados/faixas/geometrica_sintetico")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--sequencias", type=int, default=10)
    s.add_argument("--semente", type=int, default=0)
    s.set_defaults(f=cmd_faixa_sintetico)

    s = sub.add_parser("faixa-bdd", help="avaliação do módulo de faixa nas anotações do BDD100K")
    s.add_argument("--dataset", default="data/bdd100k_pt")
    s.add_argument("--saida", default="../resultados/faixas/geometrica_bdd")
    s.add_argument("--limite", type=int, default=2000)
    s.set_defaults(f=cmd_faixa_bdd)

    s = sub.add_parser("benchmark", help="parâmetros, GFLOPs e latência de cada arquitetura")
    s.add_argument("--modelos", nargs="+", default=["v8m", "v10m", "v11m", "26m"], choices=list(MODELOS))
    s.add_argument("--imgsz", nargs="+", type=int, default=[640])
    s.add_argument("--device", default="cpu")
    s.add_argument("--repeticoes", type=int, default=30)
    s.add_argument("--threads", type=int, default=None)
    s.add_argument("--pesos-dir", default=None)
    s.add_argument("--saida", default=None)
    s.set_defaults(f=cmd_benchmark)

    s = sub.add_parser("placas-preparar", help="organiza o GTSRB para o classificador de placas")
    s.add_argument("--origem", required=True, help="pasta extraída do GTSRB (com Train/, Test/ e Test.csv)")
    s.add_argument("--destino", default="data/placas_gtsrb")
    s.add_argument("--frac-val", type=float, default=0.1)
    s.add_argument("--semente", type=int, default=0)
    s.set_defaults(f=cmd_placas_preparar)

    s = sub.add_parser("placas-treinar", help="treina o classificador de tipo de placa (YOLO11n-cls)")
    s.add_argument("--data", default="data/placas_gtsrb")
    s.add_argument("--modelo", default="yolo11n-cls.pt")
    s.add_argument("--pesos-dir", default=None)
    s.add_argument("--epochs", type=int, default=15)
    s.add_argument("--imgsz", type=int, default=64)
    s.add_argument("--batch", type=int, default=128)
    s.add_argument("--device", default=None)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--projeto", default="runs/placas")
    s.add_argument("--nome", default="yolo11n_cls_gtsrb")
    s.set_defaults(f=cmd_placas_treinar)

    s = sub.add_parser("placas-avaliar", help="acurácia do classificador no teste oficial do GTSRB")
    s.add_argument("--pesos", required=True)
    s.add_argument("--data", default="data/placas_gtsrb")
    s.add_argument("--imgsz", type=int, default=64)
    s.add_argument("--limiar", type=float, default=0.6)
    s.add_argument("--device", default=None)
    s.add_argument("--saida", default="../resultados/placas")
    s.set_defaults(f=cmd_placas_avaliar)

    s = sub.add_parser("semaforos-preparar", help="recorta os semáforos do BDD100K por cor (classificador de cor)")
    s.add_argument("--dataset", default="data/bdd100k_pt")
    s.add_argument("--destino", default="data/semaforos_cor")
    s.add_argument("--max-por-classe", type=int, default=6000)
    s.add_argument("--max-val-por-classe", type=int, default=1500)
    s.add_argument("--lado-min", type=int, default=12)
    s.set_defaults(f=cmd_semaforos_preparar)

    s = sub.add_parser("semaforos-treinar", help="treina o classificador de cor do semáforo (YOLO11n-cls)")
    s.add_argument("--data", default="data/semaforos_cor")
    s.add_argument("--modelo", default="yolo11n-cls.pt")
    s.add_argument("--pesos-dir", default=None)
    s.add_argument("--epochs", type=int, default=15)
    s.add_argument("--imgsz", type=int, default=64)
    s.add_argument("--batch", type=int, default=128)
    s.add_argument("--device", default=None)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--projeto", default="runs/semaforos")
    s.add_argument("--nome", default="yolo11n_cls_cor")
    s.set_defaults(f=cmd_semaforos_treinar)

    s = sub.add_parser("semaforos-avaliar", help="AP50 por cor: detector x HSV x classificador")
    s.add_argument("--pesos-detector", required=True)
    s.add_argument("--pesos-cor", required=True)
    s.add_argument("--dataset", default="data/bdd100k_pt")
    s.add_argument("--recortes", default="data/semaforos_cor")
    s.add_argument("--limite", type=int, default=None, help="usar só as N primeiras imagens de validação")
    s.add_argument("--device", default=None)
    s.add_argument("--saida", default="../resultados/semaforos")
    s.set_defaults(f=cmd_semaforos_avaliar)

    s = sub.add_parser("faixas-seg-preparar", help="dataset de segmentação de faixa a partir das polilinhas do BDD100K")
    s.add_argument("--dataset", default="data/bdd100k_pt")
    s.add_argument("--json-treino", required=True, help="bdd100k_labels_images_train.json")
    s.add_argument("--destino", default="data/faixas_seg")
    s.add_argument("--n-treino", type=int, default=6000)
    s.add_argument("--n-val", type=int, default=500)
    s.set_defaults(f=cmd_faixas_seg_preparar)

    s = sub.add_parser("faixas-seg-treinar", help="treina a segmentação das marcações de faixa (YOLO11n-seg)")
    s.add_argument("--data", default="data/faixas_seg")
    s.add_argument("--modelo", default="yolo11n-seg.pt")
    s.add_argument("--pesos-dir", default=None)
    s.add_argument("--epochs", type=int, default=6)
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--device", default=None)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--projeto", default="runs/faixas")
    s.add_argument("--nome", default="yolo11n_seg_faixas")
    s.set_defaults(f=cmd_faixas_seg_treinar)

    s = sub.add_parser("faixas-seg-avaliar", help="compara geométrico x segmentação nas anotações de faixa do BDD100K")
    s.add_argument("--pesos", required=True)
    s.add_argument("--dataset", default="data/bdd100k_pt")
    s.add_argument("--limite", type=int, default=2000)
    s.add_argument("--device", default=None)
    s.add_argument("--saida", default="../resultados/faixas/segmentacao_bdd")
    s.set_defaults(f=cmd_faixas_seg_avaliar)

    s = sub.add_parser("decisao-simular", help="avalia a votação temporal do semáforo por simulação")
    s.add_argument("--ciclos", type=int, default=2000)
    s.add_argument("--p-fp", type=float, default=0.05)
    s.add_argument("--fps", type=int, default=30)
    s.add_argument("--saida", default="../resultados/sistema_integrado/decisao_simulada.csv")
    s.set_defaults(f=cmd_decisao_simular)

    s = sub.add_parser("rodar", help="faixa + YOLO + decisão em um vídeo ou pasta de imagens")
    s.add_argument("--pesos", default=None)
    s.add_argument("--fonte", required=True)
    s.add_argument("--saida", default="saida.mp4", help="arquivo .mp4 ou uma pasta para salvar imagens")
    s.add_argument("--imgsz", type=int, default=640)
    s.add_argument("--device", default=None)
    s.add_argument("--titulo", default=None, help="texto no canto superior direito")
    s.add_argument("--pesos-placas", default=None, help="classificador de tipo de placa (ic.py placas-treinar)")
    s.add_argument("--limiar-placas", type=float, default=0.6)
    s.add_argument("--pesos-cor", default=None, help="classificador de cor do semáforo (ic.py semaforos-treinar)")
    s.add_argument("--independentes", action="store_true",
                   help="imagens sem relação entre si: zera a memória temporal a cada imagem")
    s.set_defaults(f=cmd_rodar)

    a = p.parse_args(argv)
    if getattr(a, "cache", None) in ("False", "false", "0"):
        a.cache = False
    a.f(a)


if __name__ == "__main__":
    main()
