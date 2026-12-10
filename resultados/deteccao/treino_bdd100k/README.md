# `deteccao/treino_bdd100k/` — treino das 4 arquiteturas no BDD100K

[← resultados](../../README.md)

As quatro arquiteturas, na escala *n*, treinadas no BDD100K com o esquema de 13 classes em português, sob o mesmo protocolo, e avaliadas na validação completa. Os pesos treinados estão nesta pasta. O experimento principal, com o conjunto completo, está em [`../treino_completo/`](../treino_completo/README.md).

> [!NOTE]
> Os valores não são diretamente comparáveis aos do artigo, que usa a escala *m* e o conjunto completo de treino.

## Protocolo

| Item | Valor |
|---|---|
| Modelos | YOLOv8n, YOLOv10n, YOLOv11n, YOLO26n (pesos iniciais do COCO) |
| Treino | 8.000 imagens sorteadas do treino do BDD100K (semente 0; `ic.py subconjunto`), com as 231 imagens que têm semáforo amarelo repetidas 4× (8.693 entradas) |
| Validação durante o treino | 1.000 imagens sorteadas da validação |
| **Avaliação final** | **10.000 imagens da validação do BDD100K (completa)** |
| Épocas | 6 (mosaico desligado na última época; `close_mosaic = epochs // 4`) |
| Resolução, batch | 640×640, 16 |
| Otimizador | SGD, lr0 = 0,01, momento 0,937, weight decay 5e-4 |
| Aumento de dados | mosaico, espelhamento horizontal, HSV (padrão do protocolo) |
| Semente | 0 (uma execução por arquitetura) |

Comandos (de dentro de `codigo/`):

```bash
python ic.py subconjunto --n-treino 8000 --n-val 1000 --semente 0
python ic.py treinar --data data/bdd100k_pt/data_sub8000.yaml --modelos v8n v10n v11n 26n \
    --epochs 6 --imgsz 640 --projeto runs/sub8000
python ic.py avaliar --data data/bdd100k_pt/data.yaml --runs runs/sub8000 --saida resultados_sub8000
python ic.py relatorio --saida resultados_sub8000
```

## Resultados (validação completa, 10.000 imagens)

Relatório gerado automaticamente: [`RESULTADOS.md`](RESULTADOS.md) (Tabelas I–IV e testes estatísticos). Resumo:

| Métrica | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| mAP50 | 0,282 | **0,295** | 0,268 | 0,280 |
| mAP50-95 | 0,138 | **0,148** | 0,131 | 0,142 |
| Precision | 0,490 | **0,491** | 0,460 | 0,469 |
| Recall | 0,294 | **0,309** | 0,294 | 0,295 |
| AP50 placa de trânsito | 0,397 | **0,404** | 0,390 | 0,390 |
| AP50 semáforo vermelho | 0,281 | **0,303** | 0,259 | 0,243 |
| AP50 semáforo verde | 0,390 | **0,397** | 0,369 | 0,341 |
| AP50 semáforo amarelo | 0,068 | **0,076** | 0,059 | 0,046 |
| AP50 semáforo apagado | 0,226 | **0,230** | 0,215 | 0,200 |
| Parâmetros (M) | 3,1 | 2,7 | 2,6 | **2,5** |

![Métricas globais](fig_metricas_globais.png)

**Testes estatísticos** (AP50 das 13 classes como blocos): Friedman χ² = 18,30, p = 0,0004, ou seja, há diferença entre as arquiteturas. Posto médio (1 = melhor): YOLOv10n 1,42; YOLO26n 2,50; YOLOv8n 2,58; YOLOv11n 3,50. No Wilcoxon pareado com correção de Holm, o YOLOv10n é significativamente melhor que o YOLOv8n (p = 0,027) e que o YOLOv11n (p = 0,003); o YOLOv8n é melhor que o YOLOv11n (p = 0,027). As diferenças envolvendo o YOLO26n não são significativas.

## Leitura

- O **YOLOv10n** foi o melhor em todas as métricas globais e em AP50 de todas as classes de interesse, e a diferença para v8n e v11n é estatisticamente significativa.
- O **YOLOv11n** ficou em último, enquanto no artigo (escala *m*) o YOLOv11m foi o melhor: a ordem entre arquiteturas depende da escala do modelo e do tempo de treino, então a escolha da arquitetura deve considerar a escala que será usada.
- O **semáforo amarelo** é o gargalo: AP50 entre 0,05 e 0,08 em todos os modelos, mesmo com as imagens repetidas 4×. Com 231 imagens com amarelo no treino, o detector quase não aprende a classe; nas imagens de exemplo chega a classificar um amarelo aceso como vermelho. A solução adotada, um classificador de cor em segundo estágio, está em [`../../semaforos/`](../../semaforos/README.md).
- O **semáforo apagado** (AP50 ≈ 0,22) fica abaixo de vermelho e verde, apesar de ter muitas amostras. Isso confirma que a dificuldade dele é a ambiguidade visual, não a quantidade ([estatísticas do dataset](../../dataset/README.md)).
- As curvas de treino ([`*/results.png`](v10n_s0/results.png)) ainda estavam subindo na época 6.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `RESULTADOS.md`, `tabela*.csv`, `estatistica.json`, `fig_metricas_globais.png` | Relatório, tabelas e testes estatísticos |
| `<modelo>_s0/pesos/best.pt` | **Pesos treinados** (5–6 MB), prontos para `ic.py rodar` ou `ic.py avaliar` |
| `<modelo>_s0/avaliacao.json` | Métricas globais e por classe na validação completa |
| `<modelo>_s0/results.csv`, `results.png` | Curvas de treino por época (validação de 1.000 imagens) |
| `<modelo>_s0/args.yaml`, `concluido.json` | Parâmetros exatos do treino e ambiente |
| `<modelo>_s0/val/` | Matriz de confusão normalizada, curva PR e um lote de predições da validação |

Imagens do YOLOv10n treinado em cenas reais: [`sistema_integrado/yolov10n_bdd/`](../../sistema_integrado/yolov10n_bdd/).
