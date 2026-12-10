# Resultados — 1 semente(s) por arquitetura (0)

Valores no conjunto de validação. Com mais de uma semente: média ± desvio-padrão. Em negrito, o melhor valor de cada linha.

## Tabela I — Métricas globais

| | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| mAP50 | **0,422** | 0,413 | 0,411 | 0,420 |
| mAP50-95 | **0,216** | 0,212 | 0,211 | 0,214 |
| Precision | 0,628 | 0,608 | 0,617 | **0,630** |
| Recall | 0,393 | 0,392 | 0,387 | **0,394** |
| Tempo de treino (h) | 3,4 | **3,4** | 3,4 | 3,4 |
| Parâmetros (M) | 3,1 | 2,7 | 2,6 | **2,5** |

![Métricas globais](fig_metricas_globais.png)

## Tabela II — AP50 por classe

| | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | **0,558** | 0,544 | 0,547 | 0,558 |
| Semáforo vermelho | 0,459 | 0,449 | 0,442 | **0,460** |
| Semáforo verde | 0,560 | 0,541 | 0,542 | **0,564** |
| Semáforo amarelo | 0,200 | 0,203 | 0,191 | **0,226** |
| Semáforo apagado | 0,402 | 0,387 | 0,383 | **0,402** |
| Média simples (macro) | 0,436 | 0,425 | 0,421 | **0,442** |
| Global (todas as classes) | **0,422** | 0,413 | 0,411 | 0,420 |

## Tabela III — Precision por classe

| | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | 0,650 | 0,632 | 0,635 | **0,656** |
| Semáforo vermelho | 0,579 | 0,557 | 0,569 | **0,583** |
| Semáforo verde | 0,588 | 0,565 | 0,579 | **0,606** |
| Semáforo amarelo | 0,340 | 0,307 | 0,330 | **0,359** |
| Semáforo apagado | **0,578** | 0,556 | 0,572 | 0,577 |
| Média simples (macro) | 0,547 | 0,523 | 0,537 | **0,556** |
| Global (todas as classes) | 0,628 | 0,608 | 0,617 | **0,630** |

## Tabela IV — Recall por classe

| | YOLOv8n | YOLOv10n | YOLOv11n | YOLO26n |
|---|---:|---:|---:|---:|
| Placa de trânsito | **0,522** | 0,515 | 0,517 | 0,520 |
| Semáforo vermelho | 0,467 | **0,470** | 0,458 | 0,458 |
| Semáforo verde | **0,598** | 0,588 | 0,584 | 0,595 |
| Semáforo amarelo | 0,207 | 0,225 | 0,188 | **0,247** |
| Semáforo apagado | 0,371 | 0,364 | 0,353 | **0,372** |
| Média simples (macro) | 0,433 | 0,432 | 0,420 | **0,438** |
| Global (todas as classes) | 0,393 | 0,392 | 0,387 | **0,394** |

## Testes estatísticos (AP50 por classe e semente)

Blocos (classe × semente): 13. Posto médio (1 = melhor): YOLOv8n 1.65, YOLO26n 1.96, YOLOv10n 3.04, YOLOv11n 3.35

Friedman: χ² = 17.00, p = 0.0007.

| Par | Diferença mediana | p (Holm) | Significativo (α = 0,05) |
|---|---:|---:|:---:|
| YOLOv8n × YOLOv10n | +0.010 | 0.0342 | sim |
| YOLOv8n × YOLOv11n | +0.011 | 0.0029 | sim |
| YOLOv8n × YOLO26n | +0.001 | 0.6445 | não |
| YOLOv10n × YOLOv11n | +0.000 | 0.6445 | não |
| YOLOv10n × YOLO26n | -0.005 | 0.0718 | não |
| YOLOv11n × YOLO26n | -0.005 | 0.0605 | não |
